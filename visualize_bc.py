"""Visualize BC policy: training curve, real-env rollouts, trajectory."""
from __future__ import annotations
import json
import os
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
BC_POLICY_PATH = os.path.join(CHECKPOINT_DIR, "bc_policy.pt")
BC_METRICS_PATH = os.path.join(CHECKPOINT_DIR, "bc_metrics.json")
BC_SUMMARY_PATH = os.path.join(CHECKPOINT_DIR, "bc_summary.json")


def _get_font(size=12):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F_SMALL = _get_font(10)
F_MED = _get_font(12)
F_LARGE = _get_font(16)


def plot_loss_curve(history, path):
    W, H = 1000, 400
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    pad_l, pad_r, pad_t, pad_b = 70, 30, 50, 50
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    epochs = [h["epoch"] for h in history]
    train = [h["train"] for h in history]
    val = [h["val"] for h in history]

    vmin = min(min(train), min(val))
    vmax = max(max(train), max(val))
    vr = vmax - vmin or 1.0

    def to_px(e, v):
        x = pad_l + int(e / max(epochs) * pw)
        y = pad_t + int((1 - (v - vmin) / vr) * ph)
        return x, y

    for frac in [0.0, 0.5, 1.0]:
        v = vmin + frac * vr
        _, y = to_px(0, v)
        draw.line([(pad_l, y), (W - pad_r, y)], fill=(235, 235, 235))
        draw.text((10, y - 6), f"{v:.4f}", fill=(100, 100, 100), font=F_SMALL)

    train_pts = [to_px(e, v) for e, v in zip(epochs, train)]
    val_pts = [to_px(e, v) for e, v in zip(epochs, val)]
    for i in range(1, len(train_pts)):
        draw.line([train_pts[i-1], train_pts[i]], fill=(60, 140, 200), width=2)
    for i in range(1, len(val_pts)):
        draw.line([val_pts[i-1], val_pts[i]], fill=(220, 100, 80), width=2)

    draw.text((W // 2 - 100, 10), "Behavior Cloning Loss", fill=(30, 30, 30), font=F_LARGE)
    draw.line([(W - 200, 35), (W - 180, 35)], fill=(60, 140, 200), width=2)
    draw.text((W - 175, 30), "Train MSE", fill=(60, 60, 60), font=F_SMALL)
    draw.line([(W - 200, 50), (W - 180, 50)], fill=(220, 100, 80), width=2)
    draw.text((W - 175, 45), "Val MSE", fill=(60, 60, 60), font=F_SMALL)
    draw.text((W // 2 - 30, H - 20), "Epoch", fill=(80, 80, 80), font=F_SMALL)

    img.save(path)


def plot_trajectory(positions_by_label, path, title="Trajectory"):
    """Top-down trajectories of multiple controllers."""
    from environment import get_checkpoint_positions
    from config import HALF
    W, H = 800, 800
    img = Image.new("RGB", (W, H), (250, 250, 250))
    draw = ImageDraw.Draw(img)

    def w2p(x, z):
        return int((x + 12) / 24 * W), int((12 - z) / 24 * H)

    draw.rectangle([w2p(-12, 12), w2p(12, -12)], fill=(70, 70, 80))
    h = HALF
    for (x1, z1), (x2, z2) in [((-h, h), (h, h)), ((h, h), (h, -h)),
                                ((h, -h), (-h, -h)), ((-h, -h), (-h, h))]:
        draw.line([w2p(x1, z1), w2p(x2, z2)], fill=(255, 255, 255), width=10)

    for cx, cz in get_checkpoint_positions():
        px, py = w2p(cx, cz)
        draw.ellipse([px-7, py-7, px+7, py+7], fill=(255, 40, 50), outline=(150, 20, 30), width=2)

    palette = {
        "bc": (80, 200, 255),
        "expert": (100, 220, 100),
        "random": (220, 180, 100),
        "ppo": (220, 100, 220),
    }
    for label, positions in positions_by_label.items():
        col = palette.get(label, (200, 100, 200))
        pixels = [w2p(x, z) for x, z in positions]
        for i in range(1, len(pixels)):
            draw.line([pixels[i-1], pixels[i]], fill=col, width=3)
        if pixels:
            draw.ellipse([pixels[0][0]-10, pixels[0][1]-10, pixels[0][0]+10, pixels[0][1]+10],
                         fill=col, outline=(0, 0, 0), width=2)

    ly = 20
    for label, col in palette.items():
        if label in positions_by_label:
            draw.rectangle([W - 180, ly, W - 160, ly + 15], fill=col)
            draw.text((W - 150, ly), label.upper(), fill=(20, 20, 20), font=F_MED)
            ly += 22

    draw.text((10, 10), title, fill=(20, 20, 20), font=F_MED)
    img.save(path)


def render_real_env_rollouts(policy, env, n=5, steps=600, device="cuda"):
    """Run BC policy in real env, collect frames + trajectories + rewards."""
    rollouts = []
    for ep in range(n):
        obs = env.reset(on_tape=True)
        pil_frames = []
        positions = []
        cum_reward = 0.0
        for step in range(steps):
            action = policy.predict(obs)
            vx, vy, omega = float(action[0]), float(action[1]), float(action[2])
            obs, reward, done, info = env.step(vx, vy, omega)
            cum_reward += reward
            positions.append((info["x"], info["z"]))

            if step % 4 == 0:
                pil = Image.fromarray(obs).resize((256, 256), Image.NEAREST)
                draw = ImageDraw.Draw(pil)
                draw.rectangle([0, 0, 256, 26], fill=(0, 0, 0, 220))
                draw.text((4, 4), f"BC Policy  Ep{ep}  t={step}", fill=(255, 255, 0), font=F_MED)
                draw.rectangle([0, 220, 256, 256], fill=(0, 0, 0, 220))
                draw.text((4, 222), f"vx:{vx:+.2f} vy:{vy:+.2f} w:{omega:+.2f}",
                          fill=(150, 255, 150), font=F_SMALL)
                draw.text((4, 234), f"r:{reward:+.2f} CUM:{cum_reward:+.1f} laps:{info.get('total_laps', 0)}",
                          fill=(255, 255, 150), font=F_SMALL)
                draw.text((4, 246), f"CP:{info.get('checkpoints_collected', 0)}/20",
                          fill=(180, 220, 255), font=F_SMALL)
                pil_frames.append(pil)

            if done:
                break

        rollouts.append({
            "frames": pil_frames, "positions": positions,
            "cum_reward": cum_reward, "total_laps": info.get("total_laps", 0),
        })
    return rollouts


def save_gif(frames, path, duration=80):
    if not frames:
        return
    frames[0].save(path, save_all=True, append_images=list(frames[1:]),
                   duration=duration, loop=0, optimize=True)


def main():
    from train_bc import BCPolicy
    from environment import SquareTrackEnvV4
    from controllers import expert_controller, random_controller

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    # Loss curve
    if os.path.exists(BC_METRICS_PATH):
        with open(BC_METRICS_PATH) as f:
            metrics = json.load(f)
        plot_loss_curve(metrics["history"], os.path.join(PLOT_DIR, "bc_loss_curve.png"))
        print("  BC loss curve saved")

    # Load policy
    policy = BCPolicy().to(device)
    policy.load_state_dict(torch.load(BC_POLICY_PATH, map_location=device, weights_only=True))
    policy.eval()
    print(f"BC policy loaded ({sum(p.numel() for p in policy.parameters()):,} params)")

    # Real env rollouts
    print("Running BC rollouts in real env...")
    env = SquareTrackEnvV4()
    bc_rollouts = render_real_env_rollouts(policy, env, n=5, steps=600, device=device)
    env.release()

    for i, r in enumerate(bc_rollouts):
        save_gif(r["frames"], os.path.join(VIDEO_DIR, f"bc_real_env_ep{i:02d}.gif"), duration=80)
    print(f"  {len(bc_rollouts)} BC real-env GIFs saved")

    # Comparison: BC vs expert vs random (first ep only)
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
        {"bc": bc_rollouts[0]["positions"], "expert": expert_pos, "random": random_pos},
        os.path.join(PLOT_DIR, "bc_trajectory_comparison.png"),
        title="BC Policy vs Expert vs Random",
    )

    # Summary
    avg_reward = float(np.mean([r["cum_reward"] for r in bc_rollouts]))
    total_laps = sum(r["total_laps"] for r in bc_rollouts)
    summary = {
        "training_time_s": metrics.get("elapsed_s", 0) if os.path.exists(BC_METRICS_PATH) else 0,
        "epochs": metrics.get("epochs", 0) if os.path.exists(BC_METRICS_PATH) else 0,
        "best_val_mse": metrics.get("best_val_mse", 0) if os.path.exists(BC_METRICS_PATH) else 0,
        "total_params": metrics.get("total_params", 0) if os.path.exists(BC_METRICS_PATH) else 0,
        "real_env_avg_cum_reward": avg_reward,
        "real_env_total_laps": total_laps,
        "real_env_episodes": len(bc_rollouts),
    }
    with open(BC_SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== BC Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
