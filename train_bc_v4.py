"""
Iter 6: BC v4 - max speed (vx fixed at MAX_VX during expert imitation).
"""
from __future__ import annotations
import json, os, time, numpy as np, torch
import torch.nn.functional as F
from train_bc import BCPolicy

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
TRAINING_DATA_PATH = os.path.join(OUTPUT_DIR, "data", "training_data.npz")
BC_V4_PATH = os.path.join(CHECKPOINT_DIR, "bc_policy_v4.pt")
BC_V4_METRICS = os.path.join(CHECKPOINT_DIR, "bc_v4_metrics.json")
EPOCHS = 80
BATCH_SIZE = 256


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
    print(f"  Expert+forward: {len(imgs)}")

    # MAX SPEED: vx = MAX_VX always (during expert driving)
    actions[:, 0] = MAX_VX
    # AMPLIFY omega slightly so the car can corner at higher speed
    actions[:, 2] = (actions[:, 2] * 1.5).clip(-MAX_OMEGA, MAX_OMEGA)
    print(f"  vx mean: {actions[:, 0].mean():.3f}, omega abs mean: {np.abs(actions[:, 2]).mean():.3f}")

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
            y = acts_gpu[idx]
            loss = F.mse_loss(model(x), y)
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
            best = aval
            torch.save(model.state_dict(), BC_V4_PATH)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Ep {epoch+1}/{EPOCHS} ({time.time()-t0:.0f}s) T:{atrain:.5f} V:{aval:.5f}")

    print(f"BC v4 done. Best val: {best:.5f}")
    with open(BC_V4_METRICS, "w") as f:
        json.dump({"elapsed_s": time.time()-t0, "epochs": EPOCHS, "history": history,
                   "best_val_mse": best,
                   "total_params": sum(p.numel() for p in model.parameters()),
                   "n_train": n_train, "n_val": n_val,
                   "vx_set_to_max": True, "omega_boost": 1.5}, f, indent=2)


if __name__ == "__main__":
    main()
