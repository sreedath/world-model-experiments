"""Long-episode evaluation: see if BC can do multiple laps."""
from __future__ import annotations
import json, os, numpy as np, torch
from train_bc import BCPolicy
from environment import SquareTrackEnvV4
from visualize_bc import save_gif, plot_trajectory
from PIL import Image, ImageDraw, ImageFont

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")


def _font(size):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    F_S, F_M = _font(10), _font(12)

    policy = BCPolicy().to(device)
    policy.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, "bc_policy_v2.pt"),
                                       map_location=device, weights_only=True))
    policy.eval()

    print("Long evaluation: 5 episodes x 2000 steps (~6 laps each at expert speed)")
    env = SquareTrackEnvV4()
    rollouts = []

    for ep in range(5):
        obs = env.reset(on_tape=True)
        cum_reward = 0.0
        positions = []
        frames = []
        for step in range(2000):
            action = policy.predict(obs)
            vx, vy, omega = float(action[0]), float(action[1]), float(action[2])
            obs, r, done, info = env.step(vx, vy, omega)
            cum_reward += r
            positions.append((info["x"], info["z"]))

            if step % 8 == 0:
                pil = Image.fromarray(obs).resize((256, 256), Image.NEAREST)
                d = ImageDraw.Draw(pil)
                d.rectangle([0, 0, 256, 26], fill=(0, 0, 0, 220))
                d.text((4, 4), f"BC v2 LONG  Ep{ep}  t={step}", fill=(255, 255, 0), font=F_M)
                d.rectangle([0, 220, 256, 256], fill=(0, 0, 0, 220))
                d.text((4, 222), f"vx:{vx:+.2f} vy:{vy:+.2f} w:{omega:+.2f}",
                       fill=(150, 255, 150), font=F_S)
                d.text((4, 234), f"r:{r:+.2f} CUM:{cum_reward:+.0f} laps:{info.get('total_laps', 0)}",
                       fill=(255, 255, 150), font=F_S)
                d.text((4, 246), f"CP:{info.get('checkpoints_collected', 0)}/20",
                       fill=(180, 220, 255), font=F_S)
                frames.append(pil)
            if done: break

        rollouts.append({
            "frames": frames, "positions": positions,
            "cum_reward": cum_reward, "total_laps": info.get("total_laps", 0),
            "steps": step + 1,
        })
        print(f"  Ep {ep}: cum_r={cum_reward:.0f}  laps={info.get('total_laps', 0)}  steps={step+1}")
        save_gif(frames, os.path.join(VIDEO_DIR, f"bcv2_long_ep{ep:02d}.gif"), duration=80)

    env.release()

    # Plot all 5 trajectories on one image
    plot_trajectory(
        {f"bc_ep{i}": r["positions"] for i, r in enumerate(rollouts[:1])},
        os.path.join(PLOT_DIR, "bcv2_long_trajectory.png"),
        title="BC v2 Long Episode (2000 steps, ~6 laps possible)",
    )

    summary = {
        "n_episodes": len(rollouts),
        "max_steps": 2000,
        "avg_cum_reward": float(np.mean([r["cum_reward"] for r in rollouts])),
        "avg_laps": float(np.mean([r["total_laps"] for r in rollouts])),
        "max_laps": max(r["total_laps"] for r in rollouts),
        "total_laps": sum(r["total_laps"] for r in rollouts),
        "per_episode": [
            {"ep": i, "cum_reward": r["cum_reward"], "laps": r["total_laps"], "steps": r["steps"]}
            for i, r in enumerate(rollouts)
        ],
    }
    with open(os.path.join(CHECKPOINT_DIR, "bcv2_long_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAvg laps per 2000 steps: {summary['avg_laps']:.1f}  (max: {summary['max_laps']})")


if __name__ == "__main__":
    main()
