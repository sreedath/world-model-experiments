"""
Iter 8: BC v6 - LARGER network + STRONGER speed boost + EARLY STOPPING.

Increase capacity and apply early stopping to avoid the overfitting we saw in v5.
"""
from __future__ import annotations
import json, os, time, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
TRAINING_DATA_PATH = os.path.join(OUTPUT_DIR, "data", "training_data.npz")
BC_V6_PATH = os.path.join(CHECKPOINT_DIR, "bc_policy_v6.pt")
BC_V6_METRICS = os.path.join(CHECKPOINT_DIR, "bc_v6_metrics.json")
EPOCHS = 60  # Stop early
BATCH_SIZE = 256
LR = 3e-4


class BigBCPolicy(nn.Module):
    """Larger CNN - more capacity for nuanced driving."""
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 8, stride=4, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512), nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128), nn.ReLU(),
            nn.Linear(128, 3),
        )
    def forward(self, x):
        return torch.tanh(self.fc(self.cnn(x)))

    def predict(self, obs_hwc):
        from config import MAX_VX, MAX_VY, MAX_OMEGA
        with torch.no_grad():
            img = torch.from_numpy(obs_hwc.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            img = img.to(next(self.parameters()).device)
            n = self.forward(img)[0].cpu().numpy()
        return np.array([n[0]*MAX_VX, n[1]*MAX_VY, n[2]*MAX_OMEGA], dtype=np.float32)


def main():
    from config import MAX_VX, MAX_VY, MAX_OMEGA
    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda")

    data = np.load(TRAINING_DATA_PATH)
    imgs = data["imgs_prev"]; actions = data["actions"]
    rewards = data["rewards"]; episode_ids = data["episode_ids"]

    n_eps = int(episode_ids.max()) + 1
    ep_rewards = np.zeros(n_eps)
    for i in range(len(rewards)):
        ep_rewards[episode_ids[i]] += rewards[i]
    good_eps = np.where(ep_rewards > 200)[0]
    expert_mask = np.isin(episode_ids, good_eps)
    imgs = imgs[expert_mask]; actions = actions[expert_mask]
    fwd = actions[:, 0] > 0.1
    imgs = imgs[fwd]; actions = actions[fwd]

    # Same as v4: max speed + omega 1.5x
    actions[:, 0] = MAX_VX
    actions[:, 2] = (actions[:, 2] * 1.5).clip(-MAX_OMEGA, MAX_OMEGA)

    actions_norm = np.stack([
        actions[:, 0] / MAX_VX, actions[:, 1] / MAX_VY, actions[:, 2] / MAX_OMEGA,
    ], axis=1).clip(-1, 1).astype(np.float32)

    n = len(imgs); n_val = int(n * 0.05); n_train = n - n_val
    imgs_gpu = torch.from_numpy(imgs).to(device)
    acts_gpu = torch.from_numpy(actions_norm).to(device)

    model = BigBCPolicy().to(device)
    print(f"BC v6 params: {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    history = []; best = float("inf"); t0 = time.time()
    patience = 10; no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_train, device=device)
        tl = []
        for bi in range((n_train + BATCH_SIZE - 1) // BATCH_SIZE):
            s, e = bi * BATCH_SIZE, min((bi + 1) * BATCH_SIZE, n_train)
            idx = perm[s:e]
            x = imgs_gpu[idx].permute(0, 3, 1, 2).float() / 255.0
            if epoch > 5:
                x = (x * (0.85 + 0.3 * torch.rand(1, device=device))).clamp(0, 1)
            loss = F.mse_loss(model(x), acts_gpu[idx])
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
                s = n_train + bi * BATCH_SIZE; e = min(s + BATCH_SIZE, n)
                x = imgs_gpu[s:e].permute(0, 3, 1, 2).float() / 255.0
                vl.append(F.mse_loss(model(x), acts_gpu[s:e]).item())
        atrain, aval = float(np.mean(tl)), float(np.mean(vl))
        history.append({"epoch": epoch, "train": atrain, "val": aval})
        if aval < best:
            best = aval; no_improve = 0
            torch.save(model.state_dict(), BC_V6_PATH)
        else:
            no_improve += 1
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Ep {epoch+1}/{EPOCHS} ({time.time()-t0:.0f}s) T:{atrain:.5f} V:{aval:.5f}  best={best:.5f}")
        if no_improve >= patience:
            print(f"  Early stop at epoch {epoch+1} (no improvement for {patience} epochs)")
            break

    print(f"BC v6 done. Best val: {best:.5f}")
    with open(BC_V6_METRICS, "w") as f:
        json.dump({"elapsed_s": time.time()-t0, "epochs_completed": len(history),
                   "history": history, "best_val_mse": best,
                   "total_params": sum(p.numel() for p in model.parameters()),
                   "n_train": n_train, "n_val": n_val,
                   "architecture": "BigBCPolicy (Conv 3->32->64->128->128, FC 2048->512->128->3, dropout 0.1)",
                   "vx_set_to_max": True, "omega_boost": 1.5,
                   "weight_decay": 1e-5, "early_stopping_patience": patience}, f, indent=2)


if __name__ == "__main__":
    main()
