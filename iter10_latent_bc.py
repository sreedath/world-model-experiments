"""
Iter 10: Latent Behavior Cloning.

This DOES use the world model (encoder).

Architecture: image -> world_model.encoder -> z [256] -> MLP -> action

Trained on expert demonstrations: maps z to expert action.
Bypass the reward issue entirely while still using the world model representation.
"""
from __future__ import annotations
import json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import WorldModelV4

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
TRAINING_DATA_PATH = os.path.join(OUTPUT_DIR, "data", "training_data.npz")
WORLD_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "world_model_best.pt")
ITER10_PATH = os.path.join(CHECKPOINT_DIR, "iter10_latent_bc.pt")
ITER10_METRICS = os.path.join(CHECKPOINT_DIR, "iter10_metrics.json")

EPOCHS = 60
BATCH_SIZE = 256
LR = 3e-4


class LatentBCPolicy(nn.Module):
    """MLP that takes world model z (256-dim) -> action (3)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, z):
        return torch.tanh(self.net(z))


def main():
    from config import MAX_VX, MAX_VY, MAX_OMEGA
    torch.manual_seed(42); np.random.seed(42)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    device = torch.device("cuda")

    print("Loading world model encoder (frozen)...")
    wm = WorldModelV4().to(device)
    wm.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=device, weights_only=True))
    wm.eval()
    encoder = wm.encoder
    for p in encoder.parameters(): p.requires_grad = False

    print("Loading data...")
    data = np.load(TRAINING_DATA_PATH)
    imgs = data["imgs_prev"]; actions = data["actions"]; rewards = data["rewards"]
    episode_ids = data["episode_ids"]

    n_eps = int(episode_ids.max()) + 1
    ep_rew = np.zeros(n_eps)
    for i in range(len(rewards)): ep_rew[episode_ids[i]] += rewards[i]
    good_eps = np.where(ep_rew > 200)[0]
    mask = np.isin(episode_ids, good_eps)
    imgs = imgs[mask]; actions = actions[mask]
    fwd = actions[:, 0] > 0.1
    imgs = imgs[fwd]; actions = actions[fwd]
    print(f"  Filtered: {len(imgs)}")

    # Speed boost
    actions[:, 0] = MAX_VX
    actions[:, 2] = (actions[:, 2] * 1.5).clip(-MAX_OMEGA, MAX_OMEGA)
    actions_norm = np.stack([actions[:, 0]/MAX_VX, actions[:, 1]/MAX_VY,
                              actions[:, 2]/MAX_OMEGA], axis=1).clip(-1, 1).astype(np.float32)

    # Encode all images to z (one-time, batched)
    print("Encoding images to z...")
    z_all = []
    bs = 256
    with torch.no_grad():
        for s in range(0, len(imgs), bs):
            batch = torch.from_numpy(imgs[s:s+bs].copy()).permute(0, 3, 1, 2).float().to(device) / 255.0
            _, mu, _ = encoder(batch)
            z_all.append(mu.cpu())
    z_all = torch.cat(z_all, dim=0)
    print(f"  z shape: {z_all.shape}")

    n = len(z_all); n_val = int(n * 0.05); n_train = n - n_val
    z_gpu = z_all.to(device)
    a_gpu = torch.from_numpy(actions_norm).to(device)

    model = LatentBCPolicy().to(device)
    print(f"Latent BC params: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    history = []; best = float("inf"); t0 = time.time()

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_train, device=device)
        tl = []
        for bi in range((n_train + BATCH_SIZE - 1) // BATCH_SIZE):
            s, e = bi*BATCH_SIZE, min((bi+1)*BATCH_SIZE, n_train)
            idx = perm[s:e]
            loss = F.mse_loss(model(z_gpu[idx]), a_gpu[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl.append(loss.item())
        sched.step()

        model.eval()
        vl = []
        with torch.no_grad():
            for bi in range((n_val + BATCH_SIZE - 1) // BATCH_SIZE):
                s = n_train + bi*BATCH_SIZE; e = min(s+BATCH_SIZE, n)
                vl.append(F.mse_loss(model(z_gpu[s:e]), a_gpu[s:e]).item())
        atrain, aval = float(np.mean(tl)), float(np.mean(vl))
        history.append({"epoch": epoch, "train": atrain, "val": aval})
        if aval < best:
            best = aval
            torch.save(model.state_dict(), ITER10_PATH)
        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"  Ep {epoch+1}/{EPOCHS} ({time.time()-t0:.0f}s) T:{atrain:.5f} V:{aval:.5f}")

    print(f"Latent BC done. Best val: {best:.5f}")
    with open(ITER10_METRICS, "w") as f:
        json.dump({"elapsed_s": time.time()-t0, "epochs": EPOCHS, "history": history,
                   "best_val_mse": best,
                   "total_params": sum(p.numel() for p in model.parameters()),
                   "n_train": n_train, "n_val": n_val,
                   "approach": "Latent BC: image -> WM encoder -> z -> MLP -> action"}, f, indent=2)


if __name__ == "__main__":
    main()
