"""
Iter 16: MPC with POSITION-BASED reward (not the noisy reward head).

Same MPC as iter 15 but use the world model's position_head outputs to
compute reward analytically (forward progress + on-tape staying).

This separates planning quality from reward head quality.
"""
from __future__ import annotations
import json, math, os, time
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from models import WorldModelV4
from iter10_latent_bc import LatentBCPolicy
from environment import SquareTrackEnvV4
from controllers import expert_controller, random_controller
from visualize_bc import save_gif, plot_trajectory

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
WORLD_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "world_model_best.pt")
ITER10_BC_PATH = os.path.join(CHECKPOINT_DIR, "iter10_latent_bc.pt")
ITER16_SUMMARY = os.path.join(CHECKPOINT_DIR, "iter16_summary.json")

MAX_VX, MAX_VY, MAX_OMEGA = 1.2, 1.0, 1.8
HALF = 5.0
HORIZON = 8
N_SAMPLES = 64
SIGMA = 0.3


def _font(s):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p, s)
    return ImageFont.load_default()
F_S, F_M = _font(10), _font(12)


def tape_distance_torch(x, z):
    h = HALF
    cx = torch.clamp(x, -h, h)
    cz = torch.clamp(z, -h, h)
    d_top = torch.sqrt((x - cx)**2 + (z - h)**2)
    d_bot = torch.sqrt((x - cx)**2 + (z + h)**2)
    d_left = torch.sqrt((x + h)**2 + (z - cz)**2)
    d_right = torch.sqrt((x - h)**2 + (z - cz)**2)
    return torch.stack([d_top, d_bot, d_left, d_right]).min(dim=0).values


def progress_torch(x, z):
    """Approximate track progress (vectorized)."""
    h = HALF
    # For each point, find closest edge and compute progress along it
    # Simple version: just use x/z to compute approximate progress
    # Top edge (z near +h): progress 0-1, value = (x+h)/(2h)
    # Right (x near +h): 1-2, value = 1+(h-z)/(2h)
    # Bottom (z near -h): 2-3, value = 2+(h-x)/(2h)
    # Left (x near -h): 3-4, value = 3+(z+h)/(2h)
    h2 = 2 * h
    p_top = ((x.clamp(-h, h)) - (-h)) / h2
    p_right = 1.0 + ((h - z.clamp(-h, h))) / h2
    p_bot = 2.0 + ((h - x.clamp(-h, h))) / h2
    p_left = 3.0 + ((z.clamp(-h, h)) - (-h)) / h2
    d_top = (z - h).abs()
    d_right = (x - h).abs()
    d_bot = (z + h).abs()
    d_left = (x + h).abs()
    dists = torch.stack([d_top, d_right, d_bot, d_left])  # (4, K)
    progs = torch.stack([p_top, p_right, p_bot, p_left])  # (4, K)
    closest = dists.argmin(dim=0)
    return progs.gather(0, closest.unsqueeze(0)).squeeze(0) % 4.0


def position_based_reward(pos_seq):
    """
    pos_seq: (K, H+1, 3) tensor of (x, z, heading) per step
    Compute reward at each step, sum across H.
    """
    K, T, _ = pos_seq.shape
    x = pos_seq[..., 0]; z = pos_seq[..., 1]
    td = tape_distance_torch(x, z)
    prog = progress_torch(x, z)

    # Forward progress
    delta = prog[:, 1:] - prog[:, :-1]
    delta = torch.where(delta < -2.0, delta + 4.0, delta)
    delta = torch.where(delta > 2.0, delta - 4.0, delta)

    # Per-step reward
    cent = 0.1 * torch.exp(-(td[:, 1:]**2) / (2 * 0.3**2))
    off = torch.where(td[:, 1:] > 0.5, torch.tensor(-0.5, device=td.device), torch.zeros_like(td[:, 1:]))
    off2 = torch.where(td[:, 1:] > 2.0, torch.tensor(-1.5, device=td.device), torch.zeros_like(td[:, 1:]))
    rewards = 5.0 * delta + cent + off + off2
    return rewards.sum(dim=1)


def mpc_action_pos(wm, bc, z, device):
    with torch.no_grad():
        a0 = bc(z)  # (1, 3)
        a_seq = a0.unsqueeze(1).repeat(1, HORIZON, 1).repeat(N_SAMPLES, 1, 1)
        noise = torch.randn(N_SAMPLES, HORIZON, 3, device=device) * SIGMA
        a_seq = (a_seq + noise).clamp(-1, 1)

        z_curr = z.repeat(N_SAMPLES, 1)
        positions = [wm.predict_position(z_curr)]
        for h in range(HORIZON):
            a = a_seq[:, h, :]
            scaled = a * torch.tensor([MAX_VX, MAX_VY, MAX_OMEGA], device=device)
            z_curr = wm.predict_next(z_curr, scaled, deterministic=True)
            positions.append(wm.predict_position(z_curr))
        pos_seq = torch.stack(positions, dim=1)  # (K, H+1, 3)
        rewards = position_based_reward(pos_seq)
        best = rewards.argmax()
        return a_seq[best, 0, :].cpu().numpy()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    wm = WorldModelV4().to(device)
    wm.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=device, weights_only=True))
    wm.eval()
    for p in wm.parameters(): p.requires_grad = False

    bc = LatentBCPolicy().to(device)
    bc.load_state_dict(torch.load(ITER10_BC_PATH, map_location=device, weights_only=True))
    bc.eval()

    print(f"MPC + position-based reward: H={HORIZON}, K={N_SAMPLES}, sigma={SIGMA}")
    env = SquareTrackEnvV4()
    rollouts = []

    for ep in range(5):
        obs = env.reset(on_tape=True)
        positions = []; frames = []; cum = 0.0
        t0 = time.time()
        for step in range(2000):
            img_t = torch.from_numpy(obs.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            with torch.no_grad():
                _, mu, _ = wm.encoder(img_t)
            action = mpc_action_pos(wm, bc, mu, device)
            vx, vy, w = float(action[0]*MAX_VX), float(action[1]*MAX_VY), float(action[2]*MAX_OMEGA)
            obs, r, done, info = env.step(vx, vy, w)
            cum += r
            positions.append((info["x"], info["z"]))

            if step % 8 == 0:
                pil = Image.fromarray(obs).resize((256, 256), Image.NEAREST)
                d = ImageDraw.Draw(pil)
                d.rectangle([0, 0, 256, 26], fill=(0, 0, 0, 220))
                d.text((4, 4), f"MPC+Pos  Ep{ep}  t={step}", fill=(255, 255, 0), font=F_M)
                d.rectangle([0, 220, 256, 256], fill=(0, 0, 0, 220))
                d.text((4, 222), f"vx:{vx:+.2f} vy:{vy:+.2f} w:{w:+.2f}", fill=(150, 255, 150), font=F_S)
                d.text((4, 234), f"r:{r:+.2f} CUM:{cum:+.0f} laps:{info.get('total_laps', 0)}",
                       fill=(255, 255, 150), font=F_S)
                d.text((4, 246), f"CP:{info.get('checkpoints_collected', 0)}/20",
                       fill=(180, 220, 255), font=F_S)
                frames.append(pil)
            if done: break

        elapsed = time.time() - t0
        print(f"  Ep {ep}: cum={cum:.0f} laps={info.get('total_laps', 0)}  steps/sec={(step+1)/elapsed:.1f}")
        rollouts.append({"frames": frames, "positions": positions,
                         "cum_reward": cum, "total_laps": info.get("total_laps", 0)})
        save_gif(frames, os.path.join(VIDEO_DIR, f"iter16_real_env_ep{ep:02d}.gif"), duration=80)

    env.release()

    env = SquareTrackEnvV4()
    env.reset(on_tape=True)
    expert_pos = []
    for _ in range(800):
        vx, vy, w = expert_controller(env.car)
        _, _, d, info = env.step(vx, vy, w); expert_pos.append((info["x"], info["z"]))
        if d: break
    env.reset(on_tape=True)
    random_pos = []
    for _ in range(800):
        vx, vy, w = random_controller()
        _, _, d, info = env.step(vx, vy, w); random_pos.append((info["x"], info["z"]))
        if d: break
    env.release()

    plot_trajectory(
        {"bc": rollouts[0]["positions"], "expert": expert_pos, "random": random_pos},
        os.path.join(PLOT_DIR, "iter16_trajectory_comparison.png"),
        title="Iter 16: MPC with position-based reward",
    )

    avg = float(np.mean([r["cum_reward"] for r in rollouts]))
    laps = sum(r["total_laps"] for r in rollouts)
    summary = {
        "approach": f"MPC: BC prior + sample {N_SAMPLES} sequences of {HORIZON} actions, evaluate using POSITION-HEAD-based reward, pick best",
        "real_env_avg_cum_reward": avg, "real_env_total_laps": laps,
        "real_env_episodes": len(rollouts),
        "horizon": HORIZON, "n_samples": N_SAMPLES, "sigma": SIGMA,
    }
    with open(ITER16_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
