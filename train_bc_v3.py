"""
Iteration 5: BC v3 - Push for higher speed.

Same architecture, but augment expert data by speeding up actions.
This biases the policy toward faster driving, hopefully more laps per episode.
"""
from __future__ import annotations
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from train_bc import BCPolicy

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
TRAINING_DATA_PATH = os.path.join(OUTPUT_DIR, "data", "training_data.npz")
BC_V3_PATH = os.path.join(CHECKPOINT_DIR, "bc_policy_v3.pt")
BC_V3_METRICS = os.path.join(CHECKPOINT_DIR, "bc_v3_metrics.json")

EPOCHS = 80
BATCH_SIZE = 256
LR = 3e-4
SEED = 42
VAL_SPLIT = 0.05


def main():
    from config import MAX_VX, MAX_VY, MAX_OMEGA
    torch.manual_seed(SEED); np.random.seed(SEED)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading data...")
    data = np.load(TRAINING_DATA_PATH)
    imgs = data["imgs_prev"]
    actions = data["actions"]
    rewards = data["rewards"]
    episode_ids = data["episode_ids"]

    n_eps = int(episode_ids.max()) + 1
    ep_rewards = np.zeros(n_eps)
    for i in range(len(rewards)):
        ep_rewards[episode_ids[i]] += rewards[i]
    good_eps = np.where(ep_rewards > 200)[0]
    expert_mask = np.isin(episode_ids, good_eps)
    imgs = imgs[expert_mask]
    actions = actions[expert_mask]
    print(f"  Expert transitions: {len(imgs)}")

    # Filter forward-only AND speed-bias: scale up vx by 1.4x, capped at MAX_VX
    forward_mask = actions[:, 0] > 0.1
    imgs = imgs[forward_mask]
    actions = actions[forward_mask]

    actions[:, 0] = (actions[:, 0] * 1.4).clip(0, MAX_VX)
    print(f"  Speed-augmented expert transitions: {len(imgs)}")
    print(f"  Mean vx after speed boost: {actions[:, 0].mean():.3f} (max {MAX_VX})")

    actions_norm = np.stack([
        actions[:, 0] / MAX_VX,
        actions[:, 1] / MAX_VY,
        actions[:, 2] / MAX_OMEGA,
    ], axis=1).clip(-1, 1).astype(np.float32)

    n = len(imgs)
    n_val = int(n * VAL_SPLIT)
    n_train = n - n_val

    imgs_gpu = torch.from_numpy(imgs).to(device)
    acts_gpu = torch.from_numpy(actions_norm).to(device)
    print(f"  Train: {n_train}, Val: {n_val}")

    model = BCPolicy().to(device)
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
            if epoch > 5:
                bright = 0.85 + 0.3 * torch.rand(1, device=device)
                x = (x * bright).clamp(0, 1)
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
            torch.save(model.state_dict(), BC_V3_PATH)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Ep {epoch+1}/{EPOCHS} ({time.time()-t0:.0f}s) Train: {avg_train:.5f}  Val: {avg_val:.5f}")

    print(f"\nBC v3 done in {time.time()-t0:.0f}s. Best val: {best_val:.5f}")
    with open(BC_V3_METRICS, "w") as f:
        json.dump({
            "elapsed_s": time.time()-t0, "epochs": EPOCHS, "history": history,
            "best_val_mse": best_val,
            "total_params": sum(p.numel() for p in model.parameters()),
            "n_train": n_train, "n_val": n_val,
            "speed_boost": 1.4,
        }, f, indent=2)


if __name__ == "__main__":
    main()
