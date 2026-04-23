"""
Iter 7: BC v5 - even more aggressive omega boost + adaptive speed.

Slow at corners, fast on straights.
"""
from __future__ import annotations
import json, os, time, math, numpy as np, torch
import torch.nn.functional as F
from train_bc import BCPolicy

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
TRAINING_DATA_PATH = os.path.join(OUTPUT_DIR, "data", "training_data.npz")
BC_V5_PATH = os.path.join(CHECKPOINT_DIR, "bc_policy_v5.pt")
BC_V5_METRICS = os.path.join(CHECKPOINT_DIR, "bc_v5_metrics.json")
EPOCHS = 100


def main():
    from config import MAX_VX, MAX_VY, MAX_OMEGA
    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda")

    data = np.load(TRAINING_DATA_PATH)
    imgs = data["imgs_prev"]; actions = data["actions"]
    rewards = data["rewards"]; episode_ids = data["episode_ids"]
    positions = data["positions"]  # x, z, heading, vx, vy, omega

    n_eps = int(episode_ids.max()) + 1
    ep_rewards = np.zeros(n_eps)
    for i in range(len(rewards)):
        ep_rewards[episode_ids[i]] += rewards[i]
    good_eps = np.where(ep_rewards > 200)[0]
    expert_mask = np.isin(episode_ids, good_eps)
    imgs = imgs[expert_mask]; actions = actions[expert_mask]; positions = positions[expert_mask]
    fwd = actions[:, 0] > 0.1
    imgs = imgs[fwd]; actions = actions[fwd]; positions = positions[fwd]
    print(f"  Expert+forward: {len(imgs)}")

    # Adaptive speed: slow when turning hard, fast when going straight
    abs_omega = np.abs(actions[:, 2])
    speed_factor = 1.0 - 0.4 * (abs_omega / MAX_OMEGA)  # turning: 60-100% of MAX_VX
    actions[:, 0] = MAX_VX * speed_factor
    # Boost omega for sharper cornering
    actions[:, 2] = (actions[:, 2] * 1.7).clip(-MAX_OMEGA, MAX_OMEGA)

    print(f"  vx mean: {actions[:, 0].mean():.3f}, max: {actions[:, 0].max():.3f}")
    print(f"  omega abs mean: {np.abs(actions[:, 2]).mean():.3f}")

    actions_norm = np.stack([
        actions[:, 0] / MAX_VX, actions[:, 1] / MAX_VY, actions[:, 2] / MAX_OMEGA,
    ], axis=1).clip(-1, 1).astype(np.float32)

    n = len(imgs); n_val = int(n * 0.05); n_train = n - n_val
    imgs_gpu = torch.from_numpy(imgs).to(device)
    acts_gpu = torch.from_numpy(actions_norm).to(device)

    model = BCPolicy().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    history = []; best = float("inf"); t0 = time.time()
    BS = 256

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_train, device=device)
        tl = []
        for bi in range((n_train + BS - 1) // BS):
            s, e = bi * BS, min((bi + 1) * BS, n_train)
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
            for bi in range((n_val + BS - 1) // BS):
                s = n_train + bi * BS; e = min(s + BS, n)
                x = imgs_gpu[s:e].permute(0, 3, 1, 2).float() / 255.0
                vl.append(F.mse_loss(model(x), acts_gpu[s:e]).item())
        atrain, aval = float(np.mean(tl)), float(np.mean(vl))
        history.append({"epoch": epoch, "train": atrain, "val": aval})
        if aval < best:
            best = aval
            torch.save(model.state_dict(), BC_V5_PATH)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Ep {epoch+1}/{EPOCHS} ({time.time()-t0:.0f}s) T:{atrain:.5f} V:{aval:.5f}")

    print(f"BC v5 done. Best val: {best:.5f}")
    with open(BC_V5_METRICS, "w") as f:
        json.dump({"elapsed_s": time.time()-t0, "epochs": EPOCHS, "history": history,
                   "best_val_mse": best,
                   "total_params": sum(p.numel() for p in model.parameters()),
                   "n_train": n_train, "n_val": n_val,
                   "adaptive_speed": True, "omega_boost": 1.7}, f, indent=2)


if __name__ == "__main__":
    main()
