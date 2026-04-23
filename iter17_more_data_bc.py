"""
Iter 17: BC trained on TRIPLE the data (600 episodes instead of 200).

Re-collect data with more diversity, train new latent z+pos BC.
"""
from __future__ import annotations
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F

from collect_data import collect_data
from models import WorldModelV4
from iter14_z_plus_pos_bc import ZPosPolicy

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
WORLD_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "world_model_best.pt")
ITER17_PATH = os.path.join(CHECKPOINT_DIR, "iter17_zpos_more.pt")
ITER17_METRICS = os.path.join(CHECKPOINT_DIR, "iter17_metrics.json")

EPOCHS = 80


def main():
    from config import MAX_VX, MAX_VY, MAX_OMEGA
    torch.manual_seed(42); np.random.seed(42)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    device = torch.device("cuda")

    # Re-collect 400 episodes (2x our default)
    print("Re-collecting 400 episodes...")
    collect_data(n_episodes=400, steps_per_episode=1200, gif_episodes_per_strategy=0, trajectory_plots_per_strategy=0)

    wm = WorldModelV4().to(device)
    wm.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=device, weights_only=True))
    wm.eval()
    for p in wm.parameters(): p.requires_grad = False

    print("Loading bigger dataset...")
    data = np.load(os.path.join(OUTPUT_DIR, "data", "training_data.npz"))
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
    print(f"  Filtered: {len(imgs)} (from {len(data['imgs_prev'])})")

    actions[:, 0] = MAX_VX
    actions[:, 2] = (actions[:, 2] * 1.5).clip(-MAX_OMEGA, MAX_OMEGA)
    actions_norm = np.stack([actions[:, 0]/MAX_VX, actions[:, 1]/MAX_VY,
                              actions[:, 2]/MAX_OMEGA], axis=1).clip(-1, 1).astype(np.float32)

    # Encode
    print("Encoding...")
    z_list, p_list = [], []
    with torch.no_grad():
        for s in range(0, len(imgs), 256):
            batch = torch.from_numpy(imgs[s:s+256].copy()).permute(0, 3, 1, 2).float().to(device) / 255.0
            _, mu, _ = wm.encoder(batch)
            pos = wm.predict_position(mu)
            z_list.append(mu.cpu()); p_list.append(pos.cpu())
    z_all = torch.cat(z_list, dim=0); p_all = torch.cat(p_list, dim=0)

    n = len(z_all); n_val = int(n * 0.05); n_train = n - n_val
    z_gpu = z_all.to(device); p_gpu = p_all.to(device)
    a_gpu = torch.from_numpy(actions_norm).to(device)

    model = ZPosPolicy().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    history = []; best = float("inf"); t0 = time.time()
    BS = 256

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_train, device=device)
        tl = []
        for bi in range((n_train + BS - 1) // BS):
            s, e = bi*BS, min((bi+1)*BS, n_train)
            idx = perm[s:e]
            loss = F.mse_loss(model(z_gpu[idx], p_gpu[idx]), a_gpu[idx])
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
                s = n_train + bi*BS; e = min(s+BS, n)
                vl.append(F.mse_loss(model(z_gpu[s:e], p_gpu[s:e]), a_gpu[s:e]).item())
        atrain, aval = float(np.mean(tl)), float(np.mean(vl))
        history.append({"epoch": epoch, "train": atrain, "val": aval})
        if aval < best:
            best = aval
            torch.save(model.state_dict(), ITER17_PATH)
        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"  Ep {epoch+1}/{EPOCHS} ({time.time()-t0:.0f}s) T:{atrain:.5f} V:{aval:.5f}")

    print(f"Done. Best val: {best:.5f}")
    with open(ITER17_METRICS, "w") as f:
        json.dump({"elapsed_s": time.time()-t0, "epochs": EPOCHS, "history": history,
                   "best_val_mse": best,
                   "total_params": sum(p.numel() for p in model.parameters()),
                   "n_train": n_train, "n_val": n_val,
                   "approach": "Z+Pos BC trained on 600 episodes (3x data) for diversity"}, f, indent=2)


if __name__ == "__main__":
    main()
