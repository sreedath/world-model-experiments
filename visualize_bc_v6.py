"""Visualize BC v6 (larger network)."""
from __future__ import annotations
import json, os, numpy as np, torch
from train_bc_v6 import BigBCPolicy
from environment import SquareTrackEnvV4
from controllers import expert_controller, random_controller
from visualize_bc import plot_loss_curve, plot_trajectory, render_real_env_rollouts, save_gif

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
BC_V6_PATH = os.path.join(CHECKPOINT_DIR, "bc_policy_v6.pt")
BC_V6_METRICS = os.path.join(CHECKPOINT_DIR, "bc_v6_metrics.json")
BC_V6_SUMMARY = os.path.join(CHECKPOINT_DIR, "bc_v6_summary.json")


def main():
    device = torch.device("cuda")
    if os.path.exists(BC_V6_METRICS):
        with open(BC_V6_METRICS) as f:
            metrics = json.load(f)
        plot_loss_curve(metrics["history"], os.path.join(PLOT_DIR, "bcv6_loss_curve.png"))

    policy = BigBCPolicy().to(device)
    policy.load_state_dict(torch.load(BC_V6_PATH, map_location=device, weights_only=True))
    policy.eval()

    env = SquareTrackEnvV4()
    rollouts = render_real_env_rollouts(policy, env, n=5, steps=2000, device=device)
    env.release()
    for i, r in enumerate(rollouts):
        save_gif(r["frames"], os.path.join(VIDEO_DIR, f"bcv6_real_env_ep{i:02d}.gif"), duration=70)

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
        os.path.join(PLOT_DIR, "bcv6_trajectory_comparison.png"),
        title="BC v6 (Bigger Net) vs Expert vs Random",
    )

    avg_r = float(np.mean([r["cum_reward"] for r in rollouts]))
    laps = sum(r["total_laps"] for r in rollouts)
    summary = {
        "training_time_s": metrics.get("elapsed_s", 0) if os.path.exists(BC_V6_METRICS) else 0,
        "epochs_completed": metrics.get("epochs_completed", 0) if os.path.exists(BC_V6_METRICS) else 0,
        "best_val_mse": metrics.get("best_val_mse", 0) if os.path.exists(BC_V6_METRICS) else 0,
        "total_params": metrics.get("total_params", 0) if os.path.exists(BC_V6_METRICS) else 0,
        "real_env_avg_cum_reward": avg_r,
        "real_env_total_laps": laps,
        "real_env_episodes": len(rollouts),
        "architecture": "Bigger CNN with dropout + early stopping",
    }
    with open(BC_V6_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
