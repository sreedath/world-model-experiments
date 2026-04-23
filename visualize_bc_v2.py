"""Visualize BC v2."""
from __future__ import annotations
import json
import os
import numpy as np
import torch

from train_bc import BCPolicy
from environment import SquareTrackEnvV4
from controllers import expert_controller, random_controller
from visualize_bc import plot_loss_curve, plot_trajectory, render_real_env_rollouts, save_gif

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
BC_V2_PATH = os.path.join(CHECKPOINT_DIR, "bc_policy_v2.pt")
BC_V2_METRICS = os.path.join(CHECKPOINT_DIR, "bc_v2_metrics.json")
BC_V2_SUMMARY = os.path.join(CHECKPOINT_DIR, "bc_v2_summary.json")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    if os.path.exists(BC_V2_METRICS):
        with open(BC_V2_METRICS) as f:
            metrics = json.load(f)
        plot_loss_curve(metrics["history"], os.path.join(PLOT_DIR, "bcv2_loss_curve.png"))

    policy = BCPolicy().to(device)
    policy.load_state_dict(torch.load(BC_V2_PATH, map_location=device, weights_only=True))
    policy.eval()

    env = SquareTrackEnvV4()
    rollouts = render_real_env_rollouts(policy, env, n=8, steps=600, device=device)
    env.release()

    for i, r in enumerate(rollouts):
        save_gif(r["frames"], os.path.join(VIDEO_DIR, f"bcv2_real_env_ep{i:02d}.gif"), duration=80)

    # Comparison
    env = SquareTrackEnvV4()
    env.reset(on_tape=True)
    expert_pos = []
    for _ in range(600):
        vx, vy, omega = expert_controller(env.car)
        _, _, done, info = env.step(vx, vy, omega)
        expert_pos.append((info["x"], info["z"]))
        if done: break
    env.reset(on_tape=True)
    random_pos = []
    for _ in range(600):
        vx, vy, omega = random_controller()
        _, _, done, info = env.step(vx, vy, omega)
        random_pos.append((info["x"], info["z"]))
        if done: break
    env.release()

    plot_trajectory(
        {"bc": rollouts[0]["positions"], "expert": expert_pos, "random": random_pos},
        os.path.join(PLOT_DIR, "bcv2_trajectory_comparison.png"),
        title="BC v2 Policy vs Expert vs Random (Expert-only training data)",
    )

    avg_reward = float(np.mean([r["cum_reward"] for r in rollouts]))
    total_laps = sum(r["total_laps"] for r in rollouts)

    summary = {
        "training_time_s": metrics.get("elapsed_s", 0) if os.path.exists(BC_V2_METRICS) else 0,
        "epochs": metrics.get("epochs", 0) if os.path.exists(BC_V2_METRICS) else 0,
        "best_val_mse": metrics.get("best_val_mse", 0) if os.path.exists(BC_V2_METRICS) else 0,
        "total_params": metrics.get("total_params", 0) if os.path.exists(BC_V2_METRICS) else 0,
        "real_env_avg_cum_reward": avg_reward,
        "real_env_total_laps": total_laps,
        "real_env_episodes": len(rollouts),
        "filter": "expert_only_episodes",
    }
    with open(BC_V2_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== BC v2 Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
