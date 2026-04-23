"""
Iter 15: Model Predictive Control (MPC) with the world model.

At each step:
1. Encode current image to z
2. Sample K candidate action sequences of length H
3. For each candidate, roll out in world model -> sum predicted rewards
4. Pick best action sequence, execute first action

NO LEARNING. Pure planning using world model + frozen BC policy as prior.
This is the most "world-modely" approach: explicit planning.
"""
from __future__ import annotations
import json, os, time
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
ITER15_SUMMARY = os.path.join(CHECKPOINT_DIR, "iter15_summary.json")
MAX_VX, MAX_VY, MAX_OMEGA = 1.2, 1.0, 1.8

# MPC params
HORIZON = 8       # steps to plan ahead
N_SAMPLES = 64    # candidate action sequences per step
SIGMA = 0.3       # noise around BC prior


def _font(s):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p, s)
    return ImageFont.load_default()
F_S, F_M = _font(10), _font(12)


def mpc_action(wm, bc, z, device):
    """Sample candidates from BC + noise, evaluate in world model, return best first action."""
    with torch.no_grad():
        # BC prior at current z
        a0 = bc(z)  # (1, 3) in [-1, 1]
        # Sample K candidate sequences: each is HORIZON x 3 actions
        # Initialize from BC + noise
        a_seq = a0.unsqueeze(1).repeat(1, HORIZON, 1)  # (1, H, 3)
        a_seq = a_seq.repeat(N_SAMPLES, 1, 1)  # (K, H, 3)
        noise = torch.randn(N_SAMPLES, HORIZON, 3, device=device) * SIGMA
        a_seq = (a_seq + noise).clamp(-1, 1)

        # Roll out in world model
        z_curr = z.repeat(N_SAMPLES, 1)  # (K, 256)
        total_reward = torch.zeros(N_SAMPLES, device=device)
        for h in range(HORIZON):
            a = a_seq[:, h, :]
            scaled = a * torch.tensor([MAX_VX, MAX_VY, MAX_OMEGA], device=device)
            z_curr = wm.predict_next(z_curr, scaled, deterministic=True)
            r = wm.predict_reward(z_curr, scaled)
            total_reward += r.squeeze(-1) * (0.95 ** h)  # discounted

        # Pick best
        best = total_reward.argmax()
        return a_seq[best, 0, :].cpu().numpy()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    print("Loading world model...")
    wm = WorldModelV4().to(device)
    wm.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=device, weights_only=True))
    wm.eval()
    for p in wm.parameters(): p.requires_grad = False

    print("Loading BC prior (iter 10)...")
    bc = LatentBCPolicy().to(device)
    bc.load_state_dict(torch.load(ITER10_BC_PATH, map_location=device, weights_only=True))
    bc.eval()

    print(f"MPC: H={HORIZON}, K={N_SAMPLES}, sigma={SIGMA}")
    env = SquareTrackEnvV4()
    rollouts = []

    for ep in range(5):
        obs = env.reset(on_tape=True)
        positions = []; frames = []; cum = 0.0
        t_start = time.time()
        for step in range(2000):
            img_t = torch.from_numpy(obs.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            with torch.no_grad():
                _, mu, _ = wm.encoder(img_t)
            action = mpc_action(wm, bc, mu, device)
            vx, vy, w = float(action[0]*MAX_VX), float(action[1]*MAX_VY), float(action[2]*MAX_OMEGA)
            obs, r, done, info = env.step(vx, vy, w)
            cum += r
            positions.append((info["x"], info["z"]))

            if step % 8 == 0:
                pil = Image.fromarray(obs).resize((256, 256), Image.NEAREST)
                d = ImageDraw.Draw(pil)
                d.rectangle([0, 0, 256, 26], fill=(0, 0, 0, 220))
                d.text((4, 4), f"MPC  Ep{ep}  t={step}", fill=(255, 255, 0), font=F_M)
                d.rectangle([0, 220, 256, 256], fill=(0, 0, 0, 220))
                d.text((4, 222), f"vx:{vx:+.2f} vy:{vy:+.2f} w:{w:+.2f}", fill=(150, 255, 150), font=F_S)
                d.text((4, 234), f"r:{r:+.2f} CUM:{cum:+.0f} laps:{info.get('total_laps', 0)}",
                       fill=(255, 255, 150), font=F_S)
                d.text((4, 246), f"CP:{info.get('checkpoints_collected', 0)}/20",
                       fill=(180, 220, 255), font=F_S)
                frames.append(pil)
            if done: break

        elapsed = time.time() - t_start
        print(f"  Ep {ep}: cum={cum:.0f} laps={info.get('total_laps', 0)}  steps/sec={(step+1)/elapsed:.1f}")
        rollouts.append({"frames": frames, "positions": positions,
                         "cum_reward": cum, "total_laps": info.get("total_laps", 0)})
        save_gif(frames, os.path.join(VIDEO_DIR, f"iter15_real_env_ep{ep:02d}.gif"), duration=80)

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
        os.path.join(PLOT_DIR, "iter15_trajectory_comparison.png"),
        title="Iter 15: MPC with World Model (planning, no PPO)",
    )

    avg = float(np.mean([r["cum_reward"] for r in rollouts]))
    laps = sum(r["total_laps"] for r in rollouts)
    summary = {
        "approach": f"MPC: BC prior + sample K={N_SAMPLES} sequences of H={HORIZON} actions, evaluate in world model, pick best",
        "real_env_avg_cum_reward": avg, "real_env_total_laps": laps,
        "real_env_episodes": len(rollouts),
        "horizon": HORIZON, "n_samples": N_SAMPLES, "sigma": SIGMA,
    }
    with open(ITER15_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
