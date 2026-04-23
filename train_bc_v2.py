"""
Iteration 3: BC v2 - expert-only data, longer training, augmentation.
"""
from __future__ import annotations
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_bc import BCPolicy

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
TRAINING_DATA_PATH = os.path.join(OUTPUT_DIR, "data", "training_data.npz")
BC_V2_PATH = os.path.join(CHECKPOINT_DIR, "bc_policy_v2.pt")
BC_V2_METRICS = os.path.join(CHECKPOINT_DIR, "bc_v2_metrics.json")

EPOCHS = 100
BATCH_SIZE = 256
LR = 3e-4
SEED = 42
VAL_SPLIT = 0.05


def main():
    from config import MAX_VX, MAX_VY, MAX_OMEGA

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading data...")
    data = np.load(TRAINING_DATA_PATH)
    imgs = data["imgs_prev"]
    actions = data["actions"]
    rewards = data["rewards"]
    episode_ids = data["episode_ids"]

    # Filter to high-quality expert episodes:
    # - episodes where total cumulative reward > 200 (expert episodes only)
    print("Filtering to high-quality expert episodes...")
    n_eps = int(episode_ids.max()) + 1
    ep_rewards = np.zeros(n_eps)
    for i in range(len(rewards)):
        ep_rewards[episode_ids[i]] += rewards[i]

    good_eps = np.where(ep_rewards > 200)[0]
    print(f"  Total episodes: {n_eps}, expert (reward > 200): {len(good_eps)}")

    expert_mask = np.isin(episode_ids, good_eps)
    imgs = imgs[expert_mask]
    actions = actions[expert_mask]
    print(f"  Filtered transitions: {len(imgs)}")

    # Also filter for forward driving
    forward_mask = actions[:, 0] > 0.1
    imgs = imgs[forward_mask]
    actions = actions[forward_mask]
    print(f"  After forward filter: {len(imgs)}")

    # Normalize actions
    actions_norm = np.stack([
        actions[:, 0] / MAX_VX,
        actions[:, 1] / MAX_VY,
        actions[:, 2] / MAX_OMEGA,
    ], axis=1).clip(-1, 1).astype(np.float32)

    n = len(imgs)
    n_val = int(n * VAL_SPLIT)
    n_train = n - n_val

    # GPU
    imgs_gpu = torch.from_numpy(imgs).to(device)
    acts_gpu = torch.from_numpy(actions_norm).to(device)
    print(f"  Train: {n_train}, Val: {n_val}, GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    model = BCPolicy().to(device)
    print(f"BC v2 params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = []
    best_val = float("inf")
    t0 = time.time()

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_train, device=device)
        train_losses = []
        n_batches = (n_train + BATCH_SIZE - 1) // BATCH_SIZE

        for bi in range(n_batches):
            s, e = bi * BATCH_SIZE, min((bi + 1) * BATCH_SIZE, n_train)
            idx = perm[s:e]
            x = imgs_gpu[idx].permute(0, 3, 1, 2).float() / 255.0

            # Color augmentation: random brightness/contrast
            if epoch > 5:
                brightness = 0.85 + 0.3 * torch.rand(1, device=device)
                x = (x * brightness).clamp(0, 1)

            y = acts_gpu[idx]
            pred = model(x)
            loss = F.mse_loss(pred, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())
        scheduler.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            n_val_batches = (n_val + BATCH_SIZE - 1) // BATCH_SIZE
            for bi in range(n_val_batches):
                s = n_train + bi * BATCH_SIZE
                e = min(s + BATCH_SIZE, n)
                x = imgs_gpu[s:e].permute(0, 3, 1, 2).float() / 255.0
                y = acts_gpu[s:e]
                val_losses.append(F.mse_loss(model(x), y).item())

        avg_train = float(np.mean(train_losses))
        avg_val = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train": avg_train, "val": avg_val})

        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(), BC_V2_PATH)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            elapsed = time.time() - t0
            print(f"  Ep {epoch+1}/{EPOCHS} ({elapsed:.0f}s) Train: {avg_train:.5f}  Val: {avg_val:.5f}")

    elapsed = time.time() - t0
    print(f"\nBC v2 done in {elapsed:.0f}s. Best val: {best_val:.5f}")

    with open(BC_V2_METRICS, "w") as f:
        json.dump({
            "elapsed_s": elapsed, "epochs": EPOCHS, "history": history,
            "best_val_mse": best_val,
            "total_params": sum(p.numel() for p in model.parameters()),
            "n_train": n_train, "n_val": n_val,
            "filtered_to_expert_only": True,
        }, f, indent=2)


if __name__ == "__main__":
    main()
