"""
Train World Model v4 - fast version.

Pre-loads all data to GPU memory once (fits in H100's 80GB).
Uses fp16 + torch.compile.
No DataLoader workers (faster since data is already on GPU).
"""
from __future__ import annotations
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

from models import WorldModelV4, kl_divergence

TRAINING_DATA_PATH = os.path.join(os.path.dirname(__file__), "outputs", "data", "training_data.npz")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")

EPOCHS = 200
BATCH_SIZE = 512  # H100 has plenty of memory
LR = 3e-4
GRAD_CLIP = 1.0
VAL_SPLIT = 0.1
KL_BETA_START = 1e-4
KL_BETA_END = 1e-3
KL_WARMUP_EPOCHS = 50

W_RECON = 1.0
W_NEXT = 1.0
W_REWARD = 0.1     # reduced from 0.5 - don't let reward spike dominate
W_POSITION = 0.1   # reduced from 0.3 - keep aux signal but don't kill visual detail

SEED = 42


def compute_loss(model, obs, obs_next, action, reward, position, beta):
    out = model(obs, action)
    l_recon = F.mse_loss(out["obs_recon"], obs)
    l_next = F.mse_loss(out["obs_pred"], obs_next)
    l_reward = F.mse_loss(out["reward_pred"], reward)
    l_position = F.mse_loss(out["pos_pred"], position)
    kl_enc = kl_divergence(out["mu"], out["logvar"])
    kl_trans = kl_divergence(out["mu_next"], out["logvar_next"])
    total = (W_RECON * l_recon + W_NEXT * l_next + W_REWARD * l_reward
             + W_POSITION * l_position + beta * (kl_enc + kl_trans))
    return total, {
        "total": total.item(),
        "recon": l_recon.item(),
        "next_frame": l_next.item(),
        "reward": l_reward.item(),
        "position": l_position.item(),
        "kl": (kl_enc + kl_trans).item(),
        "beta": beta,
    }


def get_beta(epoch):
    if epoch >= KL_WARMUP_EPOCHS:
        return KL_BETA_END
    return KL_BETA_START + (epoch / KL_WARMUP_EPOCHS) * (KL_BETA_END - KL_BETA_START)


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda")
    print(f"Device: {device}  |  VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    # Load data
    print(f"Loading dataset from {TRAINING_DATA_PATH}...")
    data = np.load(TRAINING_DATA_PATH)
    imgs_prev = data["imgs_prev"]
    imgs_next = data["imgs_next"]
    actions = data["actions"].astype(np.float32)
    rewards = data["rewards"].astype(np.float32)
    positions = data["positions"].astype(np.float32)[:, :3]  # (x, z, heading)

    n = len(imgs_prev)
    n_val = int(n * VAL_SPLIT)
    n_train = n - n_val
    print(f"  Train: {n_train}, Val: {n_val}")

    # Pre-load to GPU as uint8 (save memory, convert on the fly)
    # 240k * 128*128*3 = 11.8 GB per image tensor. Two of them = 23.6 GB. Fits in 80 GB.
    print("Moving data to GPU...")
    imgs_prev_gpu = torch.from_numpy(imgs_prev).to(device)  # uint8
    imgs_next_gpu = torch.from_numpy(imgs_next).to(device)
    actions_gpu = torch.from_numpy(actions).to(device)
    rewards_gpu = torch.from_numpy(rewards).to(device).unsqueeze(-1)
    positions_gpu = torch.from_numpy(positions).to(device)
    print(f"  VRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Model
    model = WorldModelV4().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"World model parameters: {total_params:,}")

    try:
        model = torch.compile(model, mode="reduce-overhead")
        print("torch.compile enabled")
    except Exception as e:
        print(f"torch.compile skipped: {e}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    # bf16 doesn't need GradScaler (same exponent range as fp32)
    scaler = None

    best_val_loss = float("inf")
    history = []
    t0 = time.time()

    # Pre-compute shuffle indices per epoch
    for epoch in range(EPOCHS):
        model.train()
        beta = get_beta(epoch)

        # Shuffle training indices
        perm = torch.randperm(n_train, device=device)

        epoch_losses = []
        n_batches = (n_train + BATCH_SIZE - 1) // BATCH_SIZE

        for bi in range(n_batches):
            start = bi * BATCH_SIZE
            end = min(start + BATCH_SIZE, n_train)
            idx = perm[start:end]

            # Gather and convert on the fly
            obs = imgs_prev_gpu[idx].permute(0, 3, 1, 2).float() / 255.0
            obs_next = imgs_next_gpu[idx].permute(0, 3, 1, 2).float() / 255.0
            action = actions_gpu[idx]
            reward = rewards_gpu[idx]
            position = positions_gpu[idx]

            optimizer.zero_grad(set_to_none=True)
            # Full fp32 for stability with position-aware auxiliary loss
            loss, loss_dict = compute_loss(model, obs, obs_next, action, reward, position, beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            epoch_losses.append(loss_dict)

        scheduler.step()

        # Val
        model.eval()
        val_losses = []
        n_val_batches = (n_val + BATCH_SIZE - 1) // BATCH_SIZE
        with torch.no_grad():
            for bi in range(n_val_batches):
                start = n_train + bi * BATCH_SIZE
                end = min(start + BATCH_SIZE, n)
                obs = imgs_prev_gpu[start:end].permute(0, 3, 1, 2).float() / 255.0
                obs_next = imgs_next_gpu[start:end].permute(0, 3, 1, 2).float() / 255.0
                action = actions_gpu[start:end]
                reward = rewards_gpu[start:end]
                position = positions_gpu[start:end]
                _, ld = compute_loss(model, obs, obs_next, action, reward, position, beta)
                val_losses.append(ld)

        avg_train = {k: float(np.mean([d[k] for d in epoch_losses])) for k in epoch_losses[0]}
        avg_val = {k: float(np.mean([d[k] for d in val_losses])) for k in val_losses[0]}

        if avg_val["total"] < best_val_loss:
            best_val_loss = avg_val["total"]
            # Extract underlying state_dict (handle torch.compile wrapping)
            state = model.state_dict()
            clean_state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
            torch.save(clean_state, os.path.join(CHECKPOINT_DIR, "world_model_best.pt"))

        history.append({"epoch": epoch, "train": avg_train, "val": avg_val})

        if (epoch + 1) % 5 == 0 or epoch == 0:
            elapsed = time.time() - t0
            print(
                f"Ep {epoch+1}/{EPOCHS} ({elapsed:.0f}s) | "
                f"T:{avg_train['total']:.4f} (r={avg_train['recon']:.4f} "
                f"n={avg_train['next_frame']:.4f} rew={avg_train['reward']:.4f} "
                f"pos={avg_train['position']:.4f} kl={avg_train['kl']:.2f}) | "
                f"V:{avg_val['total']:.4f} | β={beta:.4f}",
                flush=True,
            )

    # Save final
    state = model.state_dict()
    clean_state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    torch.save(clean_state, os.path.join(CHECKPOINT_DIR, "world_model_final.pt"))

    with open(os.path.join(CHECKPOINT_DIR, "training_history.json"), "w") as f:
        json.dump(history, f)

    total_time = time.time() - t0
    print(f"\nTraining complete in {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
