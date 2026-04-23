"""
Comprehensive policy visualizations.

Generates:
- Per-episode reward plot (raw + rolling avg)
- Mean reward over timesteps
- PPO losses (policy, value, entropy)
- KL divergence + clip fraction (training health)
- Explained variance (value function quality)
- Action distribution histograms (evolving over training)
- Policy architecture diagram
- Dream rollout GIFs with policy
- Real env inference GIFs + trajectory plots
- Policy vs expert vs random comparison
"""
from __future__ import annotations
import os
import json
import math
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from models import WorldModelV4
from dream_env import DreamEnvLatent, MAX_VX, MAX_VY, MAX_OMEGA, ACTION_DIM
from environment import SquareTrackEnvV4, get_checkpoint_positions
from controllers import expert_controller, random_controller

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
TRAINING_DATA_PATH = os.path.join(OUTPUT_DIR, "data", "training_data.npz")
WORLD_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "world_model_best.pt")
POLICY_PATH = os.path.join(CHECKPOINT_DIR, "ppo_policy_final")
METRICS_PATH = os.path.join(CHECKPOINT_DIR, "ppo_metrics.json")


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
F_XLARGE = _get_font(20)


def _plot_line(draw, xs, ys, bbox, color, width=2):
    """Plot a line series within a bounding box (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = bbox
    if len(xs) < 2: return
    xr = max(xs) - min(xs) or 1.0
    yr = max(ys) - min(ys) or 1.0
    ymin, ymax = min(ys), max(ys)
    xmin = min(xs)
    pts = []
    for x, y in zip(xs, ys):
        px = x1 + int((x - xmin) / xr * (x2 - x1))
        py = y1 + int((1 - (y - ymin) / yr) * (y2 - y1))
        pts.append((px, py))
    for i in range(1, len(pts)):
        draw.line([pts[i-1], pts[i]], fill=color, width=width)


def plot_episode_rewards(metrics, path):
    """Raw episode rewards + rolling average on single plot."""
    rewards = metrics["episode_rewards"]
    timesteps = metrics["episode_timesteps"]
    if not rewards:
        return

    W, H = 1200, 500
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    pad_l, pad_r, pad_t, pad_b = 80, 30, 50, 60
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    r_min = min(rewards)
    r_max = max(rewards)
    rr = r_max - r_min or 1.0
    r_min -= rr * 0.05
    r_max += rr * 0.05
    rr = r_max - r_min

    def to_px(t, r):
        x = pad_l + int(t / max(timesteps) * pw)
        y = pad_t + int((1 - (r - r_min) / rr) * ph)
        return x, y

    # Grid + axis labels
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        r_val = r_min + frac * rr
        _, y = to_px(0, r_val)
        draw.line([(pad_l, y), (W - pad_r, y)], fill=(235, 235, 235))
        draw.text((10, y - 6), f"{r_val:+.0f}", fill=(100, 100, 100), font=F_SMALL)

    if r_min < 0 < r_max:
        _, y = to_px(0, 0)
        draw.line([(pad_l, y), (W - pad_r, y)], fill=(180, 100, 100), width=2)

    # Timestep axis
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        t_val = frac * max(timesteps)
        x, _ = to_px(t_val, 0)
        draw.line([(x, pad_t), (x, pad_t + ph)], fill=(235, 235, 235))
        draw.text((x - 20, pad_t + ph + 5), f"{int(t_val/1000)}k", fill=(100, 100, 100), font=F_SMALL)

    # Raw dots (light blue)
    for t, r in zip(timesteps, rewards):
        x, y = to_px(t, r)
        draw.ellipse([x-2, y-2, x+2, y+2], fill=(160, 200, 240))

    # Rolling avg (50-episode window)
    window = min(50, len(rewards) // 3 or 1)
    rolling = []
    for i in range(len(rewards)):
        s = max(0, i - window + 1)
        rolling.append(float(np.mean(rewards[s:i+1])))
    pts = [to_px(t, r) for t, r in zip(timesteps, rolling)]
    for i in range(1, len(pts)):
        draw.line([pts[i-1], pts[i]], fill=(30, 100, 200), width=3)

    # Labels
    draw.text((W // 2 - 140, 10), "Episode Reward During PPO Training",
              fill=(30, 30, 30), font=F_LARGE)
    draw.text((W // 2 - 50, H - 20), "Timesteps (k)", fill=(80, 80, 80), font=F_MED)
    draw.text((5, H // 2 - 30), "Reward", fill=(80, 80, 80), font=F_MED)

    # Legend
    draw.ellipse([W - 200, 35, W - 194, 41], fill=(160, 200, 240))
    draw.text((W - 188, 32), "Episode reward", fill=(100, 100, 100), font=F_SMALL)
    draw.line([(W - 200, 52), (W - 180, 52)], fill=(30, 100, 200), width=3)
    draw.text((W - 175, 48), f"Rolling avg (w={window})", fill=(100, 100, 100), font=F_SMALL)

    # Stats
    final_avg = float(np.mean(rewards[-50:])) if len(rewards) >= 10 else float(np.mean(rewards))
    draw.text((20, 30),
              f"Initial: {rewards[0]:+.1f}  |  Final avg (last 50): {final_avg:+.1f}  |  N episodes: {len(rewards)}",
              fill=(50, 50, 50), font=F_MED)

    img.save(path)


def plot_ppo_losses(metrics, path):
    """Multi-panel: policy loss, value loss, entropy loss."""
    ts = metrics["iter_timesteps"]
    if not ts:
        return

    W, H = 1200, 400
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    panels = [
        ("Policy Loss", metrics["iter_policy_loss"], (200, 60, 80)),
        ("Value Loss", metrics["iter_value_loss"], (60, 140, 200)),
        ("Entropy Loss", metrics["iter_entropy_loss"], (60, 180, 120)),
    ]

    pw = (W - 120) // 3
    for i, (label, vals, color) in enumerate(panels):
        if not vals:
            continue
        ox = 40 + i * (pw + 20)
        oy = 50
        sub_h = H - 100

        vmin = min(vals); vmax = max(vals)
        vr = max(vmax - vmin, 1e-6)
        vmin -= vr * 0.05; vmax += vr * 0.05
        vr = vmax - vmin

        def to_px(t, v):
            x = ox + int(t / max(ts) * pw)
            y = oy + int((1 - (v - vmin) / vr) * sub_h)
            return x, y

        # Grid
        for frac in [0.0, 0.5, 1.0]:
            v = vmin + frac * vr
            _, y = to_px(0, v)
            draw.line([(ox, y), (ox + pw, y)], fill=(235, 235, 235))
            draw.text((ox - 35, y - 6), f"{v:.3f}", fill=(100, 100, 100), font=F_SMALL)

        # Line
        pts = [to_px(t, v) for t, v in zip(ts[:len(vals)], vals)]
        for j in range(1, len(pts)):
            draw.line([pts[j-1], pts[j]], fill=color, width=2)

        draw.text((ox + pw // 2 - 40, 20), label, fill=(30, 30, 30), font=F_MED)
        draw.text((ox + pw // 2 - 20, oy + sub_h + 5), "Timestep", fill=(100, 100, 100), font=F_SMALL)

    draw.text((W // 2 - 100, 5), "PPO Training Losses", fill=(30, 30, 30), font=F_LARGE)
    img.save(path)


def plot_training_health(metrics, path):
    """KL divergence + clip fraction + explained variance."""
    ts = metrics["iter_timesteps"]
    if not ts:
        return

    W, H = 1200, 400
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    panels = [
        ("Approx KL Divergence", metrics["iter_approx_kl"], (180, 80, 180), "Should stay small (target ~0.01-0.05)"),
        ("Clip Fraction", metrics["iter_clip_fraction"], (200, 140, 40), "Fraction of samples clipped"),
        ("Explained Variance", metrics["iter_explained_var"], (60, 140, 200), "Value function quality (target: ~1)"),
    ]

    pw = (W - 120) // 3
    for i, (label, vals, color, subtitle) in enumerate(panels):
        if not vals:
            continue
        ox = 40 + i * (pw + 20)
        oy = 70
        sub_h = H - 130

        vmin = min(vals); vmax = max(vals)
        vr = max(vmax - vmin, 1e-6)
        vmin -= vr * 0.05; vmax += vr * 0.05
        vr = vmax - vmin

        def to_px(t, v):
            x = ox + int(t / max(ts) * pw)
            y = oy + int((1 - (v - vmin) / vr) * sub_h)
            return x, y

        for frac in [0.0, 0.5, 1.0]:
            v = vmin + frac * vr
            _, y = to_px(0, v)
            draw.line([(ox, y), (ox + pw, y)], fill=(235, 235, 235))
            draw.text((ox - 35, y - 6), f"{v:.3f}", fill=(100, 100, 100), font=F_SMALL)

        pts = [to_px(t, v) for t, v in zip(ts[:len(vals)], vals)]
        for j in range(1, len(pts)):
            draw.line([pts[j-1], pts[j]], fill=color, width=2)

        draw.text((ox + pw // 2 - 60, 25), label, fill=(30, 30, 30), font=F_MED)
        draw.text((ox + 5, 45), subtitle, fill=(110, 110, 110), font=F_SMALL)

    draw.text((W // 2 - 120, 5), "PPO Training Health Metrics", fill=(30, 30, 30), font=F_LARGE)
    img.save(path)


def plot_action_distribution_evolution(metrics, path):
    """Show how action distributions change during training."""
    snaps = metrics["action_snapshots"]
    if not snaps:
        return

    # Take snapshots: start, 25%, 50%, 75%, end
    n = len(snaps)
    if n == 0:
        return
    pick_indices = [0, n // 4, n // 2, 3 * n // 4, n - 1]
    pick_indices = list(dict.fromkeys([min(i, n - 1) for i in pick_indices]))

    W = 1200; H = 250 * len(pick_indices) + 80
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((W // 2 - 150, 10), "Policy Action Distributions (over training)",
              fill=(30, 30, 30), font=F_LARGE)

    action_labels = ["vx", "vy", "omega"]
    action_ranges = [(-1, 1), (-1, 1), (-1, 1)]

    for row, idx in enumerate(pick_indices):
        snap = snaps[idx]
        ts = snap["t"]
        actions = np.array(snap["actions"])
        row_y = 50 + row * 200

        draw.text((20, row_y), f"Timestep: {ts:,}", fill=(40, 40, 40), font=F_MED)

        col_w = (W - 100) // 3
        for c, (label, rng) in enumerate(zip(action_labels, action_ranges)):
            ox = 50 + c * (col_w + 20)
            oy = row_y + 25
            ah = 150

            vals = actions[:, c]
            hist, bins = np.histogram(vals, bins=25, range=rng)
            max_h = max(hist.max(), 1)

            for b in range(len(hist)):
                x = ox + int(b / len(hist) * col_w)
                bw = max(1, col_w // len(hist))
                h = int(hist[b] / max_h * ah)
                color = (100, 140, 220) if c < 2 else (220, 140, 100)
                draw.rectangle([x, oy + ah - h, x + bw - 1, oy + ah],
                               fill=color)

            # Axis + label
            draw.line([(ox, oy + ah), (ox + col_w, oy + ah)], fill=(50, 50, 50))
            draw.text((ox + col_w // 2 - 10, oy - 15), label, fill=(30, 30, 30), font=F_MED)
            draw.text((ox, oy + ah + 5), f"{rng[0]}", fill=(80, 80, 80), font=F_SMALL)
            draw.text((ox + col_w - 15, oy + ah + 5), f"{rng[1]}", fill=(80, 80, 80), font=F_SMALL)

    img.save(path)


def plot_policy_architecture(model, path):
    """Diagram of the policy network."""
    W, H = 1000, 600
    img = Image.new("RGB", (W, H), (250, 250, 252))
    draw = ImageDraw.Draw(img)

    draw.text((W // 2 - 150, 10), "PPO MlpPolicy Architecture",
              fill=(20, 30, 50), font=F_XLARGE)

    total = sum(p.numel() for p in model.policy.parameters())
    draw.text((W // 2 - 120, 42),
              f"Total: {total:,} parameters  |  Input: z[256]  |  Output: action[3]",
              fill=(70, 70, 70), font=F_MED)

    # Layout: shared -> policy head / value head
    # Input
    draw.rectangle([50, 100, 200, 160], fill=(200, 230, 255), outline=(30, 30, 30), width=2)
    draw.text((70, 115), "Latent z", fill=(20, 30, 50), font=F_MED)
    draw.text((70, 135), "[256]", fill=(40, 40, 60), font=F_SMALL)

    # Shared features extractor (MlpExtractor) - just feeds through
    draw.rectangle([280, 100, 500, 160], fill=(220, 220, 240), outline=(30, 30, 30), width=2)
    draw.text((295, 112), "MlpExtractor", fill=(20, 30, 50), font=F_MED)
    draw.text((295, 132), "MLP(256 -> 64 -> 64)", fill=(40, 40, 60), font=F_SMALL)

    # Actor / Policy head
    draw.rectangle([600, 60, 900, 140], fill=(255, 210, 180), outline=(30, 30, 30), width=2)
    draw.text((615, 70), "Policy Head (Actor)", fill=(20, 30, 50), font=F_MED)
    draw.text((615, 90), "FC(64 -> 3)", fill=(40, 40, 60), font=F_SMALL)
    draw.text((615, 108), "-> action mean (vx, vy, omega)", fill=(40, 40, 60), font=F_SMALL)
    draw.text((615, 122), "+ learned log_std", fill=(40, 40, 60), font=F_SMALL)

    # Critic / Value head
    draw.rectangle([600, 200, 900, 260], fill=(200, 230, 200), outline=(30, 30, 30), width=2)
    draw.text((615, 210), "Value Head (Critic)", fill=(20, 30, 50), font=F_MED)
    draw.text((615, 230), "FC(64 -> 1)", fill=(40, 40, 60), font=F_SMALL)
    draw.text((615, 245), "-> V(s)", fill=(40, 40, 60), font=F_SMALL)

    # Arrows
    draw.line([(200, 130), (280, 130)], fill=(50, 50, 80), width=2)
    draw.polygon([(280, 130), (272, 126), (272, 134)], fill=(50, 50, 80))
    draw.line([(500, 130), (600, 100)], fill=(50, 50, 80), width=2)
    draw.polygon([(600, 100), (594, 108), (590, 96)], fill=(50, 50, 80))
    draw.line([(500, 130), (600, 230)], fill=(50, 50, 80), width=2)
    draw.polygon([(600, 230), (594, 222), (590, 234)], fill=(50, 50, 80))

    # Output
    draw.rectangle([600, 320, 900, 380], fill=(255, 230, 200), outline=(30, 30, 30), width=2)
    draw.text((615, 330), "Action [3]", fill=(20, 30, 50), font=F_MED)
    draw.text((615, 350), "Gaussian sample", fill=(40, 40, 60), font=F_SMALL)
    draw.text((615, 363), "scaled to (vx, vy, omega)", fill=(40, 40, 60), font=F_SMALL)

    draw.line([(750, 140), (750, 320)], fill=(50, 50, 80), width=2)
    draw.polygon([(750, 320), (746, 312), (754, 312)], fill=(50, 50, 80))

    # PPO training annotation
    draw.rectangle([50, 400, 900, 560], fill=(245, 245, 250), outline=(150, 150, 170), width=1)
    draw.text((60, 415), "PPO Training Objective", fill=(20, 30, 50), font=F_MED)
    draw.text((60, 435), "L = L_clip + 0.5 * L_value - 0.01 * L_entropy", fill=(40, 40, 60), font=F_SMALL)
    draw.text((60, 455), "• L_clip: clipped surrogate objective (ε = 0.2)",
              fill=(60, 60, 80), font=F_SMALL)
    draw.text((60, 470), "• L_value: MSE(V(s), V_target)",
              fill=(60, 60, 80), font=F_SMALL)
    draw.text((60, 485), "• L_entropy: -0.01 * H(π) encourages exploration",
              fill=(60, 60, 80), font=F_SMALL)
    draw.text((60, 505), "Inference pipeline:",
              fill=(40, 40, 60), font=F_MED)
    draw.text((60, 525), "real_image -> world_model.encoder -> z -> policy -> action -> env",
              fill=(60, 60, 80), font=F_SMALL)

    img.save(path)


def generate_dream_gifs(wm, policy, anchor_images, n=5, steps=64, device="cuda"):
    """Run policy in dream env, decode frames, save as GIFs."""
    env = DreamEnvLatent(wm, anchor_images, max_steps=steps, device=device)
    gifs = []
    for i in range(n):
        obs, _ = env.reset()
        pil_frames = []
        cum_reward = 0.0
        for step in range(steps):
            action, _ = policy.predict(obs, deterministic=True)
            # Decode current z for visualization
            z_tensor = torch.from_numpy(obs).unsqueeze(0).to(device)
            with torch.no_grad():
                decoded = wm.decode(z_tensor)
            frame = (decoded[0].cpu().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)

            # Overlay
            pil = Image.fromarray(frame).resize((256, 256), Image.NEAREST)
            draw = ImageDraw.Draw(pil)
            draw.rectangle([0, 0, 256, 26], fill=(0, 0, 0, 200))
            draw.text((4, 4), f"Dream t={step}", fill=(255, 255, 0), font=F_MED)
            draw.rectangle([0, 230, 256, 256], fill=(0, 0, 0, 200))
            sa = (action[0] * MAX_VX, action[1] * MAX_VY, action[2] * MAX_OMEGA)
            draw.text((4, 232), f"vx:{sa[0]:+.2f} vy:{sa[1]:+.2f} w:{sa[2]:+.2f}",
                      fill=(150, 255, 150), font=F_SMALL)
            draw.text((4, 243), f"CUM: {cum_reward:+.1f}",
                      fill=(255, 255, 150), font=F_SMALL)
            pil_frames.append(pil)

            obs, reward, term, trunc, _ = env.step(action)
            cum_reward += reward
            if term or trunc:
                break
        gifs.append(pil_frames)
    return gifs


def save_gif(frames, path, duration=80):
    if not frames:
        return
    frames[0].save(path, save_all=True, append_images=list(frames[1:]),
                   duration=duration, loop=0, optimize=True)


def render_real_env_rollouts(wm, policy, env, n=5, steps=600, device="cuda"):
    """Run policy in real 3D env, collect frames + trajectories + rewards."""
    encoder = wm.encoder
    rollouts = []
    for ep in range(n):
        obs = env.reset(on_tape=True)
        pil_frames = []
        positions = []
        cum_reward = 0.0
        rewards_series = []
        for step in range(steps):
            # Encode real image to z
            img_tensor = torch.from_numpy(obs.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            with torch.no_grad():
                _, mu, _ = encoder(img_tensor)
            z = mu[0].cpu().numpy()

            action, _ = policy.predict(z, deterministic=True)
            vx = float(action[0] * MAX_VX)
            vy = float(action[1] * MAX_VY)
            omega = float(action[2] * MAX_OMEGA)

            obs, reward, done, info = env.step(vx, vy, omega)
            cum_reward += reward
            rewards_series.append(reward)
            positions.append((info["x"], info["z"]))

            if step % 4 == 0:
                pil = Image.fromarray(obs).resize((256, 256), Image.NEAREST)
                draw = ImageDraw.Draw(pil)
                draw.rectangle([0, 0, 256, 26], fill=(0, 0, 0, 200))
                draw.text((4, 4), f"REAL ENV  Ep{ep}  t={step}", fill=(255, 255, 0), font=F_MED)
                draw.rectangle([0, 220, 256, 256], fill=(0, 0, 0, 200))
                draw.text((4, 222), f"vx:{vx:+.2f} vy:{vy:+.2f} w:{omega:+.2f}",
                          fill=(150, 255, 150), font=F_SMALL)
                draw.text((4, 234), f"r:{reward:+.2f} CUM:{cum_reward:+.1f} laps:{info.get('total_laps', 0)}",
                          fill=(255, 255, 150), font=F_SMALL)
                cp = info.get("last_checkpoint_idx", -1)
                draw.text((4, 246), f"CP: {info.get('checkpoints_collected', 0)}/20",
                          fill=(180, 220, 255), font=F_SMALL)
                pil_frames.append(pil)

            if done:
                break

        rollouts.append({
            "frames": pil_frames, "positions": positions,
            "rewards": rewards_series, "cum_reward": cum_reward,
            "total_laps": info.get("total_laps", 0),
        })
    return rollouts


def plot_trajectory_comparison(rollouts_by_policy, path):
    """Top-down comparison of multiple policies on the track."""
    W, H = 800, 800
    img = Image.new("RGB", (W, H), (250, 250, 250))
    draw = ImageDraw.Draw(img)

    def w2p(x, z):
        px = int((x + 12) / 24 * W)
        py = int((12 - z) / 24 * H)
        return px, py

    draw.rectangle([w2p(-12, 12), w2p(12, -12)], fill=(70, 70, 80))

    from config import HALF
    h = HALF
    for (x1, z1), (x2, z2) in [((-h, h), (h, h)), ((h, h), (h, -h)),
                                ((h, -h), (-h, -h)), ((-h, -h), (-h, h))]:
        draw.line([w2p(x1, z1), w2p(x2, z2)], fill=(255, 255, 255), width=10)

    cp_positions = get_checkpoint_positions()
    for i, (cx, cz) in enumerate(cp_positions):
        px, py = w2p(cx, cz)
        draw.ellipse([px-8, py-8, px+8, py+8], fill=(255, 40, 50), outline=(150, 20, 30), width=2)

    # Draw trajectories
    colors = {
        "ppo": (60, 180, 220),
        "expert": (100, 220, 100),
        "random": (220, 180, 100),
    }
    for name, positions in rollouts_by_policy.items():
        col = colors.get(name, (200, 100, 200))
        pixels = [w2p(x, z) for x, z in positions]
        for i in range(1, len(pixels)):
            draw.line([pixels[i-1], pixels[i]], fill=col, width=3)
        # Start
        if pixels:
            draw.ellipse([pixels[0][0]-10, pixels[0][1]-10, pixels[0][0]+10, pixels[0][1]+10],
                         fill=col, outline=(0, 0, 0), width=2)

    # Legend
    ly = 20
    for name, col in colors.items():
        if name in rollouts_by_policy:
            draw.rectangle([W - 180, ly, W - 160, ly + 15], fill=col)
            draw.text((W - 150, ly), name.upper(), fill=(20, 20, 20), font=F_MED)
            ly += 22

    draw.text((10, 10), "Trajectory Comparison: PPO Policy vs Expert vs Random",
              fill=(20, 20, 20), font=F_MED)
    draw.text((10, H - 20), "Red dots = checkpoints; Big circle = start",
              fill=(120, 120, 120), font=F_SMALL)

    img.save(path)


def plot_inference_rewards(rollouts, path, title="Real-Env Inference Rewards"):
    """Per-episode real-env reward barplot."""
    W, H = 800, 400
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    pad_l, pad_t, pad_b = 80, 50, 60
    pw = W - pad_l - 40
    ph = H - pad_t - pad_b

    rewards = [r["cum_reward"] for r in rollouts]
    laps = [r["total_laps"] for r in rollouts]
    r_min = min(min(rewards), 0)
    r_max = max(max(rewards), 0)
    rr = r_max - r_min or 1.0

    n = len(rollouts)
    bar_w = pw / (n + 1)

    for i, (r, l) in enumerate(zip(rewards, laps)):
        bx = pad_l + int((i + 0.5) * bar_w)
        if r >= 0:
            _, y0 = pad_t + ph, pad_t + ph
            y1 = pad_t + int((1 - r / rr) * ph) if r_max != 0 else pad_t
            if r_min < 0:
                y0 = pad_t + int((1 - 0 / rr + r_min / rr) * ph)
            color = (60, 180, 120)
        else:
            y0 = pad_t + int((1 - 0 / rr + r_min / rr) * ph)
            y1 = pad_t + int((1 - r / rr + r_min / rr) * ph)
            color = (220, 100, 100)
        # Just paint bars from zero
        zero_y = pad_t + int((r_max - 0) / rr * ph) if r_min < 0 else pad_t + ph
        top_y = pad_t + int((r_max - r) / rr * ph)
        draw.rectangle([bx - int(bar_w / 3), min(top_y, zero_y),
                        bx + int(bar_w / 3), max(top_y, zero_y)],
                       fill=color, outline=(40, 40, 40))
        draw.text((bx - 10, pad_t + ph + 5), f"ep{i}", fill=(80, 80, 80), font=F_SMALL)
        draw.text((bx - 20, top_y - 18 if top_y < zero_y else top_y + 2),
                  f"{r:+.0f}\nL{l}", fill=(50, 50, 50), font=F_SMALL)

    # Zero line
    if r_min < 0:
        zero_y = pad_t + int((r_max - 0) / rr * ph)
        draw.line([(pad_l, zero_y), (W - 20, zero_y)], fill=(150, 150, 150), width=1)

    # Axis
    for frac in [0.0, 0.5, 1.0]:
        v = r_min + frac * rr
        y = pad_t + int((r_max - v) / rr * ph)
        draw.text((10, y - 6), f"{v:+.0f}", fill=(100, 100, 100), font=F_SMALL)

    draw.text((W // 2 - 140, 10), title, fill=(30, 30, 30), font=F_LARGE)

    img.save(path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    # Load metrics
    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    print("Generating training plots...")
    plot_episode_rewards(metrics, os.path.join(PLOT_DIR, "ppo_episode_rewards.png"))
    plot_ppo_losses(metrics, os.path.join(PLOT_DIR, "ppo_losses.png"))
    plot_training_health(metrics, os.path.join(PLOT_DIR, "ppo_health.png"))
    plot_action_distribution_evolution(metrics, os.path.join(PLOT_DIR, "ppo_action_evolution.png"))

    # Load models
    wm = WorldModelV4().to(device)
    wm.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=device, weights_only=True))
    wm.eval()
    for p in wm.parameters():
        p.requires_grad = False

    policy = PPO.load(POLICY_PATH, device=device)
    plot_policy_architecture(policy, os.path.join(PLOT_DIR, "ppo_architecture.png"))
    print("  Architecture diagram saved")

    # Dream rollout GIFs
    print("Generating dream GIFs...")
    data = np.load(TRAINING_DATA_PATH)
    anchor_images = data["imgs_prev"][:5000]

    dream_gifs = generate_dream_gifs(wm, policy, anchor_images, n=5, steps=64, device=device)
    for i, frames in enumerate(dream_gifs):
        save_gif(frames, os.path.join(VIDEO_DIR, f"ppo_dream_ep{i:02d}.gif"), duration=100)
    print(f"  {len(dream_gifs)} dream GIFs saved")

    # Real env rollouts
    print("Running real-env rollouts...")
    env = SquareTrackEnvV4()
    ppo_rollouts = render_real_env_rollouts(wm, policy, env, n=5, steps=600, device=device)
    env.release()

    for i, r in enumerate(ppo_rollouts):
        save_gif(r["frames"], os.path.join(VIDEO_DIR, f"ppo_real_env_ep{i:02d}.gif"), duration=80)
    print(f"  {len(ppo_rollouts)} real-env GIFs saved")

    # Expert and random rollouts for comparison (first episode only)
    print("Running expert + random for comparison...")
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

    # Trajectory comparison
    plot_trajectory_comparison(
        {
            "ppo": ppo_rollouts[0]["positions"],
            "expert": expert_pos,
            "random": random_pos,
        },
        os.path.join(PLOT_DIR, "ppo_trajectory_comparison.png"),
    )
    print("  Trajectory comparison saved")

    # Per-episode real-env rewards
    plot_inference_rewards(ppo_rollouts, os.path.join(PLOT_DIR, "ppo_inference_rewards.png"),
                           title="Real-Env Inference Rewards (PPO Policy)")

    # Save summary
    summary = {
        "training_time_s": metrics["elapsed_s"],
        "total_timesteps": metrics["total_timesteps"],
        "total_episodes": len(metrics["episode_rewards"]),
        "final_avg_reward_dream": float(np.mean(metrics["episode_rewards"][-50:])) if len(metrics["episode_rewards"]) >= 10 else 0,
        "real_env_avg_cum_reward": float(np.mean([r["cum_reward"] for r in ppo_rollouts])),
        "real_env_total_laps": sum(r["total_laps"] for r in ppo_rollouts),
    }
    with open(os.path.join(CHECKPOINT_DIR, "ppo_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
