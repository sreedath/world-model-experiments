"""
Iter 13: Position-only BC.

The policy operates ONLY on the world model's predicted position (x, z, heading).
This tests whether position is sufficient information.

Pipeline: image -> WM encoder -> z -> WM position_head -> (x, z, heading) -> MLP -> action

The policy is a tiny MLP since input is only 3-dim.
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
ITER13_PATH = os.path.join(CHECKPOINT_DIR, "iter13_pos_bc.pt")
ITER13_METRICS = os.path.join(CHECKPOINT_DIR, "iter13_metrics.json")

EPOCHS = 100
BATCH_SIZE = 256
LR = 3e-4


class PosOnlyPolicy(nn.Module):
    """Tiny MLP: position (3) -> action (3)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 3),
        )
    def forward(self, pos):
        return torch.tanh(self.net(pos))


def main():
    from config import MAX_VX, MAX_VY, MAX_OMEGA
    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda")

    wm = WorldModelV4().to(device)
    wm.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=device, weights_only=True))
    wm.eval()
    for p in wm.parameters(): p.requires_grad = False

    data = np.load(TRAINING_DATA_PATH)
    imgs = data["imgs_prev"]; actions = data["actions"]
    rewards = data["rewards"]; episode_ids = data["episode_ids"]

    n_eps = int(episode_ids.max()) + 1
    ep_rew = np.zeros(n_eps)
    for i in range(len(rewards)): ep_rew[episode_ids[i]] += rewards[i]
    good_eps = np.where(ep_rew > 200)[0]
    mask = np.isin(episode_ids, good_eps)
    imgs = imgs[mask]; actions = actions[mask]
    fwd = actions[:, 0] > 0.1
    imgs = imgs[fwd]; actions = actions[fwd]

    actions[:, 0] = MAX_VX
    actions[:, 2] = (actions[:, 2] * 1.5).clip(-MAX_OMEGA, MAX_OMEGA)
    actions_norm = np.stack([actions[:, 0]/MAX_VX, actions[:, 1]/MAX_VY,
                              actions[:, 2]/MAX_OMEGA], axis=1).clip(-1, 1).astype(np.float32)

    # Encode and get position
    print("Computing positions from world model...")
    pos_all = []
    bs = 256
    with torch.no_grad():
        for s in range(0, len(imgs), bs):
            batch = torch.from_numpy(imgs[s:s+bs].copy()).permute(0, 3, 1, 2).float().to(device) / 255.0
            _, mu, _ = wm.encoder(batch)
            pos = wm.predict_position(mu)
            pos_all.append(pos.cpu())
    pos_all = torch.cat(pos_all, dim=0)
    print(f"  pos shape: {pos_all.shape}")

    n = len(pos_all); n_val = int(n * 0.05); n_train = n - n_val
    pos_gpu = pos_all.to(device)
    a_gpu = torch.from_numpy(actions_norm).to(device)

    model = PosOnlyPolicy().to(device)
    print(f"PosOnly BC params: {sum(p.numel() for p in model.parameters()):,}")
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
            loss = F.mse_loss(model(pos_gpu[idx]), a_gpu[idx])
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
                vl.append(F.mse_loss(model(pos_gpu[s:e]), a_gpu[s:e]).item())
        atrain, aval = float(np.mean(tl)), float(np.mean(vl))
        history.append({"epoch": epoch, "train": atrain, "val": aval})
        if aval < best:
            best = aval
            torch.save(model.state_dict(), ITER13_PATH)
        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"  Ep {epoch+1}/{EPOCHS} ({time.time()-t0:.0f}s) T:{atrain:.5f} V:{aval:.5f}")

    print(f"Done. Best val: {best:.5f}")
    with open(ITER13_METRICS, "w") as f:
        json.dump({"elapsed_s": time.time()-t0, "epochs": EPOCHS, "history": history,
                   "best_val_mse": best,
                   "total_params": sum(p.numel() for p in model.parameters()),
                   "n_train": n_train, "n_val": n_val,
                   "approach": "Position-only BC: image -> encoder -> z -> position_head -> (x,z,heading) -> MLP -> action"},
                  f, indent=2)


if __name__ == "__main__":
    main()
