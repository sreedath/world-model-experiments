"""Visualize BC v3 (speed-augmented)."""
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
BC_V3_PATH = os.path.join(CHECKPOINT_DIR, "bc_policy_v3.pt")
BC_V3_METRICS = os.path.join(CHECKPOINT_DIR, "bc_v3_metrics.json")
BC_V3_SUMMARY = os.path.join(CHECKPOINT_DIR, "bc_v3_summary.json")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if os.path.exists(BC_V3_METRICS):
        with open(BC_V3_METRICS) as f:
            metrics = json.load(f)
        plot_loss_curve(metrics["history"], os.path.join(PLOT_DIR, "bcv3_loss_curve.png"))

    policy = BCPolicy().to(device)
    policy.load_state_dict(torch.load(BC_V3_PATH, map_location=device, weights_only=True))
    policy.eval()

    print("Long evaluation: 5 episodes x 2000 steps")
    env = SquareTrackEnvV4()
    rollouts = render_real_env_rollouts(policy, env, n=5, steps=2000, device=device)
    env.release()

    for i, r in enumerate(rollouts):
        save_gif(r["frames"], os.path.join(VIDEO_DIR, f"bcv3_real_env_ep{i:02d}.gif"), duration=70)

    # Comparison: BC v3 vs expert vs random
    env = SquareTrackEnvV4()
    env.reset(on_tape=True)
    expert_pos = []
    for _ in range(800):
        vx, vy, omega = expert_controller(env.car)
        _, _, done, info = env.step(vx, vy, omega)
        expert_pos.append((info["x"], info["z"]))
        if done: break
    env.reset(on_tape=True)
    random_pos = []
    for _ in range(800):
        vx, vy, omega = random_controller()
        _, _, done, info = env.step(vx, vy, omega)
        random_pos.append((info["x"], info["z"]))
        if done: break
    env.release()

    plot_trajectory(
        {"bc": rollouts[0]["positions"], "expert": expert_pos, "random": random_pos},
        os.path.join(PLOT_DIR, "bcv3_trajectory_comparison.png"),
        title="BC v3 (Speed-augmented) vs Expert vs Random",
    )

    avg_reward = float(np.mean([r["cum_reward"] for r in rollouts]))
    total_laps = sum(r["total_laps"] for r in rollouts)
    summary = {
        "training_time_s": metrics.get("elapsed_s", 0) if os.path.exists(BC_V3_METRICS) else 0,
        "epochs": metrics.get("epochs", 0) if os.path.exists(BC_V3_METRICS) else 0,
        "best_val_mse": metrics.get("best_val_mse", 0) if os.path.exists(BC_V3_METRICS) else 0,
        "total_params": metrics.get("total_params", 0) if os.path.exists(BC_V3_METRICS) else 0,
        "real_env_avg_cum_reward": avg_reward,
        "real_env_total_laps": total_laps,
        "real_env_episodes": len(rollouts),
        "speed_boost_factor": 1.4,
    }
    with open(BC_V3_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
