"""Visualization utilities: GIFs, trajectory plots, reward/action histograms."""
from __future__ import annotations
import os
from typing import Sequence
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _get_font(size=12):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_SMALL = _get_font(11)
FONT_MEDIUM = _get_font(13)
FONT_LARGE = _get_font(15)


def make_overlay_frame(
    obs: np.ndarray,
    episode_id: int,
    step: int,
    action: tuple[float, float, float],
    reward: float,
    cum_reward: float,
    info: dict,
    display_size: int = 320,
) -> Image.Image:
    """Frame with episode ID, step, action, per-step reward, cumulative reward."""
    img = Image.fromarray(obs).resize((display_size, display_size), Image.NEAREST)
    draw = ImageDraw.Draw(img)

    vx, vy, omega = action
    tape_dist = info.get("tape_distance", -1.0)
    on_track = tape_dist < 0.5 if tape_dist >= 0 else False
    checkpoint_idx = info.get("last_checkpoint_idx", -1)
    checkpoints_collected = info.get("checkpoints_collected", 0)
    total_laps = info.get("total_laps", 0)
    direction = info.get("expected_direction", 0)
    checkpoint_crossed = info.get("checkpoint_crossed", False)
    checkpoint_backtrack = info.get("checkpoint_backtrack", False)

    # Top banner
    draw.rectangle([0, 0, display_size, 30], fill=(0, 0, 0, 180))
    draw.text((5, 4), f"Ep {episode_id}  Step {step}", fill=(255, 255, 0), font=FONT_MEDIUM)
    dir_label = "CW" if direction > 0 else "CCW" if direction < 0 else "--"
    draw.text((display_size - 90, 4), f"{dir_label}  L{total_laps}", fill=(200, 200, 255), font=FONT_MEDIUM)

    # Checkpoint indicator (big when just crossed)
    if checkpoint_crossed:
        draw.text((display_size // 2 - 60, 18), f"+CHECKPOINT {checkpoint_idx}!", fill=(0, 255, 100), font=FONT_MEDIUM)
    elif checkpoint_backtrack:
        draw.text((display_size // 2 - 60, 18), f"-BACKTRACK", fill=(255, 80, 80), font=FONT_MEDIUM)

    # Bottom panel
    y0 = display_size - 78
    draw.rectangle([0, y0, display_size, display_size], fill=(0, 0, 0, 180))

    # Action
    draw.text((5, y0 + 4), f"vx:{vx:+.2f} vy:{vy:+.2f} w:{omega:+.2f}",
              fill=(180, 255, 180), font=FONT_SMALL)
    # Reward
    rew_color = (0, 255, 100) if reward > 0 else (255, 80, 80) if reward < -0.1 else (255, 255, 150)
    draw.text((5, y0 + 18), f"r:{reward:+.2f}  CUM:{cum_reward:+.1f}",
              fill=rew_color, font=FONT_SMALL)
    # Checkpoint progress
    draw.text((5, y0 + 32), f"CP:{checkpoints_collected}/20  tape:{tape_dist:.2f}m",
              fill=(200, 200, 255), font=FONT_SMALL)
    # On/off
    status_color = (0, 255, 0) if on_track else (255, 60, 60)
    status = "ON TAPE" if on_track else "OFF TRACK"
    draw.text((display_size - 85, y0 + 32), status, fill=status_color, font=FONT_SMALL)

    return img


def save_gif(frames, path, duration=80, loop=0):
    if not frames:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frames[0].save(path, save_all=True, append_images=list(frames[1:]),
                   duration=duration, loop=loop, optimize=True)


def plot_episode_rewards(rewards_per_episode, path, title="Cumulative Reward per Episode"):
    """Bar plot of per-episode cumulative rewards."""
    n = len(rewards_per_episode)
    W = max(800, 200 + n * 2)
    H = 400
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    pad_l, pad_r, pad_t, pad_b = 80, 30, 40, 60
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    r_min = min(min(rewards_per_episode), 0)
    r_max = max(max(rewards_per_episode), 0)
    r_range = r_max - r_min or 1.0
    r_min -= r_range * 0.08
    r_max += r_range * 0.08
    r_range = r_max - r_min

    def to_px(i, r):
        x = pad_l + int(i / max(n - 1, 1) * pw)
        y = pad_t + int((1 - (r - r_min) / r_range) * ph)
        return x, y

    # Grid
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        r_val = r_min + frac * r_range
        _, y = to_px(0, r_val)
        draw.line([(pad_l, y), (W - pad_r, y)], fill=(230, 230, 230))
        draw.text((5, y - 8), f"{r_val:.0f}", fill=(100, 100, 100), font=FONT_SMALL)

    # Zero line
    if r_min < 0 < r_max:
        _, y = to_px(0, 0)
        draw.line([(pad_l, y), (W - pad_r, y)], fill=(200, 100, 100), width=2)

    # Bars
    bar_w = max(1, pw // n - 1)
    for i, r in enumerate(rewards_per_episode):
        x, y = to_px(i, r)
        _, y0 = to_px(0, 0)
        color = (60, 160, 80) if r > 0 else (220, 100, 80)
        draw.rectangle([x - bar_w//2, min(y, y0), x + bar_w//2, max(y, y0)], fill=color)

    draw.text((W // 2 - 100, 8), title, fill=(30, 30, 30), font=FONT_LARGE)
    draw.text((W // 2 - 40, H - 25), "Episode #", fill=(80, 80, 80), font=FONT_SMALL)
    draw.text((5, H // 2 - 40), "Reward", fill=(80, 80, 80), font=FONT_SMALL)

    img.save(path)


def plot_action_histogram(actions, path, title="Action Distribution"):
    """Histogram of vx, vy, omega actions."""
    actions = np.array(actions)  # (N, 3)
    W, H = 900, 300
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    from config import MAX_VX, MAX_VY, MAX_OMEGA
    ranges = [(-MAX_VX, MAX_VX), (-MAX_VY, MAX_VY), (-MAX_OMEGA, MAX_OMEGA)]
    labels = ["vx", "vy", "omega"]

    pad_l, pad_t, pad_b = 40, 40, 50
    sub_w = (W - pad_l * 3) // 3

    for i in range(3):
        col_x = pad_l + i * (sub_w + pad_l)
        sub_h = H - pad_t - pad_b
        vals = actions[:, i]

        n_bins = 30
        hist, bins = np.histogram(vals, bins=n_bins, range=ranges[i])
        max_count = max(hist.max(), 1)

        # Plot
        for b in range(n_bins):
            x = col_x + int(b / n_bins * sub_w)
            h = int(hist[b] / max_count * sub_h)
            bar_w = max(1, sub_w // n_bins - 1)
            draw.rectangle([x, pad_t + sub_h - h, x + bar_w, pad_t + sub_h],
                           fill=(70, 120, 200))

        # Axis
        draw.line([(col_x, pad_t + sub_h), (col_x + sub_w, pad_t + sub_h)], fill=(50, 50, 50))
        # Label
        draw.text((col_x + sub_w // 2 - 10, pad_t - 20), labels[i],
                  fill=(30, 30, 30), font=FONT_MEDIUM)
        draw.text((col_x, pad_t + sub_h + 5), f"{ranges[i][0]:.1f}",
                  fill=(80, 80, 80), font=FONT_SMALL)
        draw.text((col_x + sub_w - 30, pad_t + sub_h + 5), f"{ranges[i][1]:.1f}",
                  fill=(80, 80, 80), font=FONT_SMALL)

    draw.text((W // 2 - 80, 5), title, fill=(30, 30, 30), font=FONT_LARGE)
    img.save(path)


def plot_checkpoint_coverage(checkpoints_visited, path, title="Checkpoint Coverage"):
    """Bar chart: how many times each checkpoint was crossed."""
    from config import N_CHECKPOINTS
    W, H = 900, 300
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    pad_l, pad_r, pad_t, pad_b = 60, 30, 40, 40
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    max_count = max(max(checkpoints_visited), 1)
    bar_w = pw / N_CHECKPOINTS

    for i, count in enumerate(checkpoints_visited):
        x = pad_l + int(i * bar_w)
        h = int(count / max_count * ph)
        color = (220, 50, 70)  # red (matching the checkpoint dots)
        draw.rectangle([x + 1, pad_t + ph - h, x + int(bar_w) - 1, pad_t + ph], fill=color)
        if count > 0:
            draw.text((x + 2, pad_t + ph - h - 12), f"{count}", fill=(50, 50, 50), font=FONT_SMALL)
        # Index label
        draw.text((x + int(bar_w)/2 - 5, pad_t + ph + 5), f"{i}", fill=(80, 80, 80), font=FONT_SMALL)

    draw.text((W // 2 - 100, 5), title, fill=(30, 30, 30), font=FONT_LARGE)
    draw.text((5, H // 2 - 30), "Visits", fill=(80, 80, 80), font=FONT_SMALL)
    draw.text((W // 2 - 40, H - 15), "Checkpoint #", fill=(80, 80, 80), font=FONT_SMALL)

    img.save(path)


def plot_trajectory_2d(positions, checkpoint_positions, path, title="Trajectory"):
    """Top-down view of trajectory with checkpoints marked."""
    W, H = 600, 600
    img = Image.new("RGB", (W, H), (250, 250, 250))
    draw = ImageDraw.Draw(img)

    def w2p(x, z):
        px = int((x + 12) / 24 * W)
        py = int((12 - z) / 24 * H)
        return px, py

    # Floor
    draw.rectangle([w2p(-12, 12), w2p(12, -12)], fill=(70, 70, 80))

    # Tape edges
    from config import HALF
    h = HALF
    for (x1, z1), (x2, z2) in [((-h, h), (h, h)), ((h, h), (h, -h)),
                                ((h, -h), (-h, -h)), ((-h, -h), (-h, h))]:
        draw.line([w2p(x1, z1), w2p(x2, z2)], fill=(255, 255, 255), width=8)

    # Checkpoints (red dots)
    for i, (cx, cz) in enumerate(checkpoint_positions):
        px, py = w2p(cx, cz)
        draw.ellipse([px-8, py-8, px+8, py+8], fill=(255, 40, 50), outline=(150, 20, 30), width=2)
        draw.text((px + 10, py - 6), str(i), fill=(255, 200, 100), font=FONT_SMALL)

    # Trajectory (gradient green to red)
    pixels = [w2p(x, z) for x, z in positions]
    if len(pixels) > 1:
        for i in range(len(pixels) - 1):
            t = i / max(len(pixels) - 1, 1)
            r = int(50 + t * 200); g = int(200 - t * 150); b = 50
            draw.line([pixels[i], pixels[i+1]], fill=(r, g, b), width=3)

    # Start/end markers
    draw.ellipse([pixels[0][0]-10, pixels[0][1]-10, pixels[0][0]+10, pixels[0][1]+10],
                 fill=(0, 220, 0), outline=(0, 100, 0), width=2)
    draw.ellipse([pixels[-1][0]-10, pixels[-1][1]-10, pixels[-1][0]+10, pixels[-1][1]+10],
                 fill=(100, 50, 200), outline=(50, 20, 100), width=2)

    draw.text((10, 10), title, fill=(20, 20, 20), font=FONT_MEDIUM)
    draw.text((10, H - 20), "Green=start, Purple=end, Red=checkpoints",
              fill=(80, 80, 80), font=FONT_SMALL)

    img.save(path)
