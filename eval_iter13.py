"""Evaluate iter 13 (position-only BC)."""
from __future__ import annotations
import json, os, numpy as np, torch
from iter13_pos_only_bc import PosOnlyPolicy
from models import WorldModelV4
from environment import SquareTrackEnvV4
from controllers import expert_controller, random_controller
from visualize_bc import plot_trajectory, render_real_env_rollouts, save_gif

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
WORLD_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "world_model_best.pt")
ITER13_PATH = os.path.join(CHECKPOINT_DIR, "iter13_pos_bc.pt")
ITER13_METRICS = os.path.join(CHECKPOINT_DIR, "iter13_metrics.json")
ITER13_SUMMARY = os.path.join(CHECKPOINT_DIR, "iter13_summary.json")
MAX_VX, MAX_VY, MAX_OMEGA = 1.2, 1.0, 1.8


def main():
    device = torch.device("cuda")
    wm = WorldModelV4().to(device)
    wm.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=device, weights_only=True))
    wm.eval()

    policy = PosOnlyPolicy().to(device)
    policy.load_state_dict(torch.load(ITER13_PATH, map_location=device, weights_only=True))
    policy.eval()

    class Adapter:
        def predict(self, obs_hwc):
            img_t = torch.from_numpy(obs_hwc.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            with torch.no_grad():
                _, mu, _ = wm.encoder(img_t)
                pos = wm.predict_position(mu)
                a = policy(pos)[0].cpu().numpy()
            return np.array([a[0]*MAX_VX, a[1]*MAX_VY, a[2]*MAX_OMEGA], dtype=np.float32)

    env = SquareTrackEnvV4()
    rollouts = render_real_env_rollouts(Adapter(), env, n=5, steps=2000, device=device)
    env.release()
    for i, r in enumerate(rollouts):
        save_gif(r["frames"], os.path.join(VIDEO_DIR, f"iter13_real_env_ep{i:02d}.gif"), duration=70)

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
        os.path.join(PLOT_DIR, "iter13_trajectory_comparison.png"),
        title="Iter 13: Position-only BC (uses WM encoder + position head)",
    )

    avg = float(np.mean([r["cum_reward"] for r in rollouts]))
    laps = sum(r["total_laps"] for r in rollouts)
    summary = {
        "approach": "Position-only BC: WM encoder + position head -> tiny MLP",
        "real_env_avg_cum_reward": avg, "real_env_total_laps": laps,
        "real_env_episodes": len(rollouts),
    }
    if os.path.exists(ITER13_METRICS):
        with open(ITER13_METRICS) as f:
            m = json.load(f)
        summary["training_time_s"] = m.get("elapsed_s", 0)
        summary["best_val_mse"] = m.get("best_val_mse", 0)
    with open(ITER13_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
