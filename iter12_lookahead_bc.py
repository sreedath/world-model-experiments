"""
Iter 12: Look-ahead Latent BC.

The policy sees not just current z but also predicted z 5 steps ahead
(using the world model's transition model with a "go forward" action).

This uses MORE of the world model: encoder + transition + position head.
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
ITER12_PATH = os.path.join(CHECKPOINT_DIR, "iter12_lookahead.pt")
ITER12_METRICS = os.path.join(CHECKPOINT_DIR, "iter12_metrics.json")

EPOCHS = 60
BATCH_SIZE = 256
LR = 3e-4


class LookaheadPolicy(nn.Module):
    """Takes current z + predicted future z (5 steps ahead) -> action."""
    def __init__(self, latent_dim=256, lookahead=5):
        super().__init__()
        self.lookahead = lookahead
        # Input: z_current (256) + z_lookahead (256) + position (3) = 515
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2 + 3, 512), nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, z, z_future, pos):
        x = torch.cat([z, z_future, pos], dim=-1)
        return torch.tanh(self.net(x))


def main():
    from config import MAX_VX, MAX_VY, MAX_OMEGA
    torch.manual_seed(42); np.random.seed(42)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    device = torch.device("cuda")

    print("Loading world model...")
    wm = WorldModelV4().to(device)
    wm.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=device, weights_only=True))
    wm.eval()
    for p in wm.parameters(): p.requires_grad = False

    print("Loading data...")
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
    print(f"  Filtered: {len(imgs)}")

    # Speed boost
    actions[:, 0] = MAX_VX
    actions[:, 2] = (actions[:, 2] * 1.5).clip(-MAX_OMEGA, MAX_OMEGA)
    actions_norm = np.stack([actions[:, 0]/MAX_VX, actions[:, 1]/MAX_VY,
                              actions[:, 2]/MAX_OMEGA], axis=1).clip(-1, 1).astype(np.float32)

    # Encode + lookahead with forward action
    print("Encoding + computing lookaheads...")
    forward_action = torch.tensor([[MAX_VX, 0, 0]], dtype=torch.float32).to(device)
    z_curr = []; z_look = []; pos_curr = []
    bs = 256
    LOOKAHEAD_STEPS = 5
    with torch.no_grad():
        for s in range(0, len(imgs), bs):
            batch = torch.from_numpy(imgs[s:s+bs].copy()).permute(0, 3, 1, 2).float().to(device) / 255.0
            _, mu, _ = wm.encoder(batch)
            z_curr.append(mu.cpu())
            pos = wm.predict_position(mu)
            pos_curr.append(pos.cpu())
            # Lookahead: simulate 5 steps with forward action
            z = mu
            fa = forward_action.expand(z.size(0), -1)
            for _ in range(LOOKAHEAD_STEPS):
                z = wm.predict_next(z, fa, deterministic=True)
            z_look.append(z.cpu())
    z_curr = torch.cat(z_curr, dim=0)
    z_look = torch.cat(z_look, dim=0)
    pos_curr = torch.cat(pos_curr, dim=0)
    print(f"  z_curr: {z_curr.shape}, z_look: {z_look.shape}, pos: {pos_curr.shape}")

    n = len(z_curr); n_val = int(n * 0.05); n_train = n - n_val
    z_curr_gpu = z_curr.to(device)
    z_look_gpu = z_look.to(device)
    pos_gpu = pos_curr.to(device)
    a_gpu = torch.from_numpy(actions_norm).to(device)

    model = LookaheadPolicy().to(device)
    print(f"Lookahead BC params: {sum(p.numel() for p in model.parameters()):,}")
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
            pred = model(z_curr_gpu[idx], z_look_gpu[idx], pos_gpu[idx])
            loss = F.mse_loss(pred, a_gpu[idx])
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
                vl.append(F.mse_loss(model(z_curr_gpu[s:e], z_look_gpu[s:e], pos_gpu[s:e]),
                                     a_gpu[s:e]).item())
        atrain, aval = float(np.mean(tl)), float(np.mean(vl))
        history.append({"epoch": epoch, "train": atrain, "val": aval})
        if aval < best:
            best = aval
            torch.save(model.state_dict(), ITER12_PATH)
        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"  Ep {epoch+1}/{EPOCHS} ({time.time()-t0:.0f}s) T:{atrain:.5f} V:{aval:.5f}")

    print(f"Done. Best val: {best:.5f}")
    with open(ITER12_METRICS, "w") as f:
        json.dump({"elapsed_s": time.time()-t0, "epochs": EPOCHS, "history": history,
                   "best_val_mse": best,
                   "total_params": sum(p.numel() for p in model.parameters()),
                   "n_train": n_train, "n_val": n_val,
                   "approach": "Lookahead BC: image -> encoder -> z + 5-step transition lookahead + position -> MLP -> action"},
                  f, indent=2)


if __name__ == "__main__":
    main()
