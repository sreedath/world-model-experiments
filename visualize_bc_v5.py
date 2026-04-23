"""Visualize BC v5."""
from __future__ import annotations
import json, os, numpy as np, torch
from train_bc import BCPolicy
from environment import SquareTrackEnvV4
from controllers import expert_controller, random_controller
from visualize_bc import plot_loss_curve, plot_trajectory, render_real_env_rollouts, save_gif

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
BC_V5_PATH = os.path.join(CHECKPOINT_DIR, "bc_policy_v5.pt")
BC_V5_METRICS = os.path.join(CHECKPOINT_DIR, "bc_v5_metrics.json")
BC_V5_SUMMARY = os.path.join(CHECKPOINT_DIR, "bc_v5_summary.json")


def main():
    device = torch.device("cuda")
    if os.path.exists(BC_V5_METRICS):
        with open(BC_V5_METRICS) as f:
            metrics = json.load(f)
        plot_loss_curve(metrics["history"], os.path.join(PLOT_DIR, "bcv5_loss_curve.png"))

    policy = BCPolicy().to(device)
    policy.load_state_dict(torch.load(BC_V5_PATH, map_location=device, weights_only=True))
    policy.eval()

    env = SquareTrackEnvV4()
    rollouts = render_real_env_rollouts(policy, env, n=5, steps=2000, device=device)
    env.release()
    for i, r in enumerate(rollouts):
        save_gif(r["frames"], os.path.join(VIDEO_DIR, f"bcv5_real_env_ep{i:02d}.gif"), duration=70)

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
        os.path.join(PLOT_DIR, "bcv5_trajectory_comparison.png"),
        title="BC v5 (Adaptive Speed) vs Expert vs Random",
    )

    avg_r = float(np.mean([r["cum_reward"] for r in rollouts]))
    laps = sum(r["total_laps"] for r in rollouts)
    summary = {
        "training_time_s": metrics.get("elapsed_s", 0) if os.path.exists(BC_V5_METRICS) else 0,
        "epochs": metrics.get("epochs", 0) if os.path.exists(BC_V5_METRICS) else 0,
        "best_val_mse": metrics.get("best_val_mse", 0) if os.path.exists(BC_V5_METRICS) else 0,
        "total_params": metrics.get("total_params", 0) if os.path.exists(BC_V5_METRICS) else 0,
        "real_env_avg_cum_reward": avg_r,
        "real_env_total_laps": laps,
        "real_env_episodes": len(rollouts),
        "adaptive_speed": True,
        "omega_boost": 1.7,
    }
    with open(BC_V5_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
