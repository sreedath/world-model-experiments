"""Evaluate iter 9 policy in real env."""
from __future__ import annotations
import json, os, numpy as np, torch
from stable_baselines3 import PPO

from models import WorldModelV4
from environment import SquareTrackEnvV4
from controllers import expert_controller, random_controller
from visualize_bc import plot_trajectory, render_real_env_rollouts, save_gif
from train_policy import OUTPUT_DIR

OUTPUT_DIR_LOCAL = OUTPUT_DIR
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR_LOCAL, "checkpoints")
PLOT_DIR = os.path.join(OUTPUT_DIR_LOCAL, "plots")
VIDEO_DIR = os.path.join(OUTPUT_DIR_LOCAL, "videos")
ITER9_POLICY_PATH = os.path.join(CHECKPOINT_DIR, "iter9_policy")
ITER9_METRICS_PATH = os.path.join(CHECKPOINT_DIR, "iter9_metrics.json")
ITER9_SUMMARY_PATH = os.path.join(CHECKPOINT_DIR, "iter9_summary.json")
WORLD_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "world_model_best.pt")
MAX_VX = 1.2; MAX_VY = 1.0; MAX_OMEGA = 1.8


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    wm = WorldModelV4().to(device)
    wm.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=device, weights_only=True))
    wm.eval()
    encoder = wm.encoder

    policy = PPO.load(ITER9_POLICY_PATH, device=device)

    class PolicyAdapter:
        def predict(self, obs_hwc):
            img_t = torch.from_numpy(obs_hwc.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            with torch.no_grad():
                _, mu, _ = encoder(img_t)
            z = mu[0].cpu().numpy()
            action, _ = policy.predict(z, deterministic=True)
            return np.array([action[0]*MAX_VX, action[1]*MAX_VY, action[2]*MAX_OMEGA], dtype=np.float32)

    adapter = PolicyAdapter()

    env = SquareTrackEnvV4()
    rollouts = render_real_env_rollouts(adapter, env, n=5, steps=2000, device=device)
    env.release()

    for i, r in enumerate(rollouts):
        save_gif(r["frames"], os.path.join(VIDEO_DIR, f"iter9_real_env_ep{i:02d}.gif"), duration=70)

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
        os.path.join(PLOT_DIR, "iter9_trajectory_comparison.png"),
        title="Iter 9: World Model + PPO with Position-Based Reward",
    )

    avg_r = float(np.mean([r["cum_reward"] for r in rollouts]))
    laps = sum(r["total_laps"] for r in rollouts)
    summary = {
        "approach": "PPO in dream env with position-head-based analytic reward",
        "real_env_avg_cum_reward": avg_r,
        "real_env_total_laps": laps,
        "real_env_episodes": len(rollouts),
    }
    if os.path.exists(ITER9_METRICS_PATH):
        with open(ITER9_METRICS_PATH) as f:
            m = json.load(f)
        summary["training_time_s"] = m.get("elapsed_s", 0)
        summary["total_timesteps"] = m.get("total_timesteps", 0)
        summary["n_episodes_dream"] = m.get("n_episodes", 0)

    with open(ITER9_SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
