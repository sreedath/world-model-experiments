"""
Comprehensive world model visualizations.

Generates beautiful PNGs and GIFs showing:
- Reconstruction quality (grid + GIF)
- Next-frame prediction (grid + GIF + error maps)
- Dream rollouts (short 12-step, long 40-step, side-by-side with reality)
- Action conditioning (same frame, different actions)
- Latent space PCA projection (colored by track position)
- Reward prediction scatter + heatmap
- Position prediction scatter + heatmap
- Training loss curves
- Architecture diagram
"""
from __future__ import annotations
import os
import json
import math
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def _get_font(size=12):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F_SMALL = _get_font(10)
F_MED = _get_font(12)
F_LARGE = _get_font(16)
F_XLARGE = _get_font(20)


def _tensor_to_np(t):
    return (t.detach().cpu().permute(0, 2, 3, 1).numpy() * 255).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# RECONSTRUCTION GRID
# ---------------------------------------------------------------------------
def reconstruction_grid(model, val_obs, path, n=16, size=160, device="cuda"):
    """4x4 grid: real vs reconstructed side-by-side."""
    model.eval()
    with torch.no_grad():
        obs = val_obs[:n].to(device)
        out = model(obs, torch.zeros(n, 3, device=device))  # action doesn't matter for recon
        recon = out["obs_recon"]

    reals = _tensor_to_np(obs)
    recons = _tensor_to_np(recon)

    cols = 4
    rows = 4
    pad = 4
    W = cols * (size * 2 + pad) + pad + 100
    H = rows * (size + 30) + 60
    img = Image.new("RGB", (W, H), (20, 24, 30))
    draw = ImageDraw.Draw(img)

    draw.text((20, 12), "Reconstruction Quality (Real | Reconstructed)",
              fill=(230, 230, 230), font=F_LARGE)

    for i in range(n):
        r, c = i // cols, i % cols
        x0 = pad + c * (size * 2 + pad)
        y0 = 50 + r * (size + 30)
        Image.fromarray(reals[i]).resize((size, size), Image.NEAREST).convert("RGB").save("/tmp/_r.png")
        img.paste(Image.fromarray(reals[i]).resize((size, size), Image.NEAREST), (x0, y0))
        img.paste(Image.fromarray(recons[i]).resize((size, size), Image.NEAREST), (x0 + size, y0))
        draw.rectangle([x0 + size - 1, y0, x0 + size + 1, y0 + size], fill=(200, 200, 200))
        draw.text((x0 + 4, y0 + size + 4), f"#{i}", fill=(160, 160, 160), font=F_SMALL)

    # Legend
    draw.text((W - 90, 55), "Real", fill=(150, 255, 150), font=F_MED)
    draw.text((W - 90, 75), "Recon", fill=(150, 200, 255), font=F_MED)

    img.save(path)


# ---------------------------------------------------------------------------
# NEXT-FRAME PREDICTION GRID
# ---------------------------------------------------------------------------
def prediction_grid(model, val_obs, val_next, val_action, val_reward, path,
                    n=9, size=140, device="cuda"):
    """3-column grid: current | true_next | predicted_next, for n examples."""
    model.eval()
    with torch.no_grad():
        obs = val_obs[:n].to(device)
        action = val_action[:n].to(device)
        out = model(obs, action)
        pred = out["obs_pred"]
        r_pred = out["reward_pred"][:, 0]

    reals_curr = _tensor_to_np(obs)
    reals_next = _tensor_to_np(val_next[:n])
    preds = _tensor_to_np(pred)

    cols = 3
    rows = n
    pad = 4
    W = cols * size + pad * (cols + 1) + 100
    H = rows * (size + 20) + 40
    img = Image.new("RGB", (W, H), (20, 24, 30))
    draw = ImageDraw.Draw(img)

    draw.text((20, 10), "Next-Frame Prediction", fill=(230, 230, 230), font=F_LARGE)
    headers = ["Current", "True Next", "Predicted"]
    for c, h in enumerate(headers):
        x = pad + c * (size + pad) + size // 2 - 30
        draw.text((x, 36), h, fill=(180, 200, 220), font=F_MED)

    for i in range(n):
        y = 58 + i * (size + 20)
        for c, arr in enumerate([reals_curr[i], reals_next[i], preds[i]]):
            x = pad + c * (size + pad)
            img.paste(Image.fromarray(arr).resize((size, size), Image.NEAREST), (x, y))

        # Info sidebar
        x_info = pad + cols * (size + pad)
        a = val_action[i].tolist()
        r_t = float(val_reward[i])
        r_p = float(r_pred[i])
        info_y = y
        draw.text((x_info, info_y), f"#{i}", fill=(160, 160, 160), font=F_MED)
        draw.text((x_info, info_y + 18), f"vx:{a[0]:+.2f}", fill=(200, 220, 255), font=F_SMALL)
        draw.text((x_info, info_y + 32), f"vy:{a[1]:+.2f}", fill=(200, 220, 255), font=F_SMALL)
        draw.text((x_info, info_y + 46), f"w:{a[2]:+.2f}", fill=(200, 220, 255), font=F_SMALL)
        rcol = (100, 255, 130) if r_t > 0 else (255, 100, 100) if r_t < -0.1 else (200, 200, 200)
        draw.text((x_info, info_y + 62), f"r_true:{r_t:+.2f}", fill=rcol, font=F_SMALL)
        pcol = (100, 255, 130) if r_p > 0 else (255, 100, 100) if r_p < -0.1 else (200, 200, 200)
        draw.text((x_info, info_y + 76), f"r_pred:{r_p:+.2f}", fill=pcol, font=F_SMALL)

    img.save(path)


# ---------------------------------------------------------------------------
# ERROR MAP
# ---------------------------------------------------------------------------
def prediction_error_maps(model, val_obs, val_next, val_action, path,
                          n=8, size=150, device="cuda"):
    """Show |predicted - true| as heatmap to identify where model struggles."""
    model.eval()
    with torch.no_grad():
        obs = val_obs[:n].to(device)
        action = val_action[:n].to(device)
        out = model(obs, action)

    true_next = val_next[:n].to(device)
    err = (out["obs_pred"] - true_next).abs().mean(dim=1)  # (N, H, W) averaged over channels
    err_np = (err.detach().cpu().numpy() * 255 * 3).clip(0, 255).astype(np.uint8)  # amplify

    trues = _tensor_to_np(true_next)
    preds = _tensor_to_np(out["obs_pred"])

    cols = 4
    rows = (n + cols - 1) // cols
    pad = 4
    cell_w = size * 3 + pad * 2
    W = cols * cell_w + pad * (cols + 1)
    H = rows * (size + 40) + 40
    img = Image.new("RGB", (W, H), (20, 24, 30))
    draw = ImageDraw.Draw(img)
    draw.text((20, 10), "Prediction Error Maps (True | Predicted | Error)",
              fill=(230, 230, 230), font=F_LARGE)

    for i in range(n):
        r, c = i // cols, i % cols
        x0 = pad + c * cell_w
        y0 = 40 + r * (size + 40)
        img.paste(Image.fromarray(trues[i]).resize((size, size), Image.NEAREST), (x0, y0))
        img.paste(Image.fromarray(preds[i]).resize((size, size), Image.NEAREST), (x0 + size, y0))
        # Heat map: grayscale -> red
        err_rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        err_rgb[..., 0] = err_np[i]  # red channel
        err_rgb[..., 1] = err_np[i] // 3
        img.paste(Image.fromarray(err_rgb).resize((size, size), Image.NEAREST), (x0 + 2*size, y0))
        draw.text((x0 + 4, y0 + size + 4), f"#{i}", fill=(160, 160, 160), font=F_SMALL)

    img.save(path)


# ---------------------------------------------------------------------------
# DREAM ROLLOUTS
# ---------------------------------------------------------------------------
def dream_rollout_strip(model, start_obs, actions, path, label="Dream Rollout",
                        size=128, device="cuda"):
    """Horizontal strip of dreamed frames. actions: (T, 3)."""
    model.eval()
    with torch.no_grad():
        obs_t = start_obs.unsqueeze(0).to(device)
        z = model.encode(obs_t, deterministic=True)
        frames = [_tensor_to_np(obs_t)[0]]
        for a in actions:
            a_t = torch.tensor(a, dtype=torch.float32, device=device).unsqueeze(0)
            z = model.predict_next(z, a_t, deterministic=True)
            decoded = model.decode(z)
            frames.append(_tensor_to_np(decoded)[0])

    n = len(frames)
    gap = 2
    W = n * size + (n - 1) * gap
    H = size + 40
    img = Image.new("RGB", (W, H), (20, 24, 30))
    draw = ImageDraw.Draw(img)
    for i, f in enumerate(frames):
        x = i * (size + gap)
        img.paste(Image.fromarray(f).resize((size, size), Image.NEAREST), (x, 20))
        tag = "t=0" if i == 0 else f"t+{i}"
        draw.text((x + 4, size + 22), tag, fill=(160, 160, 160), font=F_SMALL)
    draw.text((4, 2), label, fill=(230, 230, 230), font=F_MED)
    img.save(path)


def reality_vs_dream_gif(model, obs_sequence, action_sequence, path,
                          size=192, duration=120, device="cuda"):
    """Side-by-side GIF: real observations vs dreamed from same start+actions."""
    model.eval()
    T = len(obs_sequence) - 1  # number of transitions

    reals = [obs_sequence[0]]  # list of (H, W, 3) uint8
    for i in range(T):
        reals.append(obs_sequence[i + 1])

    with torch.no_grad():
        obs_t = torch.from_numpy(obs_sequence[0]).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        z = model.encode(obs_t, deterministic=True)
        dreams = [obs_sequence[0]]
        for a in action_sequence[:T]:
            a_t = torch.tensor(a, dtype=torch.float32, device=device).unsqueeze(0)
            z = model.predict_next(z, a_t, deterministic=True)
            decoded = model.decode(z)
            dreams.append(_tensor_to_np(decoded)[0])

    pad = 4
    W = size * 2 + pad
    H = size + 28
    pil_frames = []
    for i in range(T + 1):
        f = Image.new("RGB", (W, H), (20, 24, 30))
        d = ImageDraw.Draw(f)
        f.paste(Image.fromarray(reals[i]).resize((size, size), Image.NEAREST), (0, 20))
        f.paste(Image.fromarray(dreams[i]).resize((size, size), Image.NEAREST), (size + pad, 20))
        d.text((4, 2), f"Real (t={i})", fill=(150, 255, 150), font=F_SMALL)
        d.text((size + pad + 4, 2), "Dream", fill=(150, 200, 255), font=F_SMALL)
        d.text((4, size + 22), f"Step {i}", fill=(200, 200, 200), font=F_SMALL)
        pil_frames.append(f)

    pil_frames[0].save(path, save_all=True, append_images=pil_frames[1:],
                        duration=duration, loop=0, optimize=True)


# ---------------------------------------------------------------------------
# ACTION CONDITIONING
# ---------------------------------------------------------------------------
def action_conditioning_demo(model, start_obs, path, size=140, device="cuda"):
    """From one starting frame, show 6-step dream for each of 4 different actions."""
    MAX_VX = 1.2; MAX_VY = 1.0; MAX_OMEGA = 1.8
    action_sets = {
        "Forward": [(0.7*MAX_VX, 0, 0)] * 6,
        "Turn left": [(0.5*MAX_VX, 0, -MAX_OMEGA*0.7)] * 6,
        "Turn right": [(0.5*MAX_VX, 0, MAX_OMEGA*0.7)] * 6,
        "Reverse": [(-0.5*MAX_VX, 0, 0)] * 6,
    }
    model.eval()
    rows_imgs = {}
    with torch.no_grad():
        for name, acts in action_sets.items():
            obs_t = start_obs.unsqueeze(0).to(device)
            z = model.encode(obs_t, deterministic=True)
            frames = [_tensor_to_np(obs_t)[0]]
            for a in acts:
                a_t = torch.tensor(a, dtype=torch.float32, device=device).unsqueeze(0)
                z = model.predict_next(z, a_t, deterministic=True)
                frames.append(_tensor_to_np(model.decode(z))[0])
            rows_imgs[name] = frames

    n_col = 7  # start + 6 future
    pad = 4
    W = n_col * size + (n_col - 1) * pad + 120
    H = len(rows_imgs) * (size + 10) + 50
    img = Image.new("RGB", (W, H), (20, 24, 30))
    draw = ImageDraw.Draw(img)
    draw.text((20, 10), "Action Conditioning: Same Start, Different Actions",
              fill=(230, 230, 230), font=F_LARGE)

    for r, (name, frames) in enumerate(rows_imgs.items()):
        y = 42 + r * (size + 10)
        draw.text((8, y + size // 2 - 8), name, fill=(220, 220, 100), font=F_MED)
        for c, f in enumerate(frames):
            x = 110 + c * (size + pad)
            img.paste(Image.fromarray(f).resize((size, size), Image.NEAREST), (x, y))

    img.save(path)


# ---------------------------------------------------------------------------
# LATENT SPACE PROJECTION
# ---------------------------------------------------------------------------
def latent_pca_plot(model, val_obs, val_positions, path, n=5000, device="cuda"):
    """PCA of encoded latents, colored by track progress."""
    from environment import track_progress
    model.eval()
    all_z = []
    all_prog = []
    bs = 256
    n = min(n, len(val_obs))
    with torch.no_grad():
        for i in range(0, n, bs):
            obs = val_obs[i:i+bs].to(device)
            z = model.encode(obs, deterministic=True)
            all_z.append(z.cpu().numpy())
            for j in range(len(obs)):
                x, zz = val_positions[i+j][0], val_positions[i+j][1]
                all_prog.append(track_progress(float(x), float(zz)))
    Z = np.concatenate(all_z, axis=0)
    progs = np.array(all_prog)

    # PCA: top 2 components
    Z_centered = Z - Z.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Z_centered, full_matrices=False)
    pcs = Z_centered @ Vt[:2].T

    W, H = 700, 700
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    pad = 60
    pw = W - 2*pad
    ph = H - 2*pad

    x_min, x_max = pcs[:, 0].min(), pcs[:, 0].max()
    y_min, y_max = pcs[:, 1].min(), pcs[:, 1].max()
    xr = x_max - x_min or 1.0
    yr = y_max - y_min or 1.0

    def to_px(x, y):
        px = pad + int((x - x_min) / xr * pw)
        py = pad + int((1 - (y - y_min) / yr) * ph)
        return px, py

    # Color by progress (HSV-ish around the loop)
    def progress_color(p):
        # p in [0, 4)
        frac = p / 4.0
        hue = frac  # 0 to 1
        # Simple rainbow
        h = hue * 360
        if h < 60:     return (255, int(h * 255 / 60), 0)
        elif h < 120:  return (int((120 - h) * 255 / 60), 255, 0)
        elif h < 180:  return (0, 255, int((h - 120) * 255 / 60))
        elif h < 240:  return (0, int((240 - h) * 255 / 60), 255)
        elif h < 300:  return (int((h - 240) * 255 / 60), 0, 255)
        else:          return (255, 0, int((360 - h) * 255 / 60))

    for i in range(len(pcs)):
        px, py = to_px(pcs[i, 0], pcs[i, 1])
        draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=progress_color(progs[i]))

    draw.text((W // 2 - 130, 10), "Latent Space PCA (color = track progress)",
              fill=(30, 30, 30), font=F_LARGE)
    draw.text((pad, H - 20), "PC 1", fill=(80, 80, 80), font=F_SMALL)
    draw.text((10, H // 2), "PC 2", fill=(80, 80, 80), font=F_SMALL)

    # Legend
    for i in range(20):
        p = i * 0.2
        x = W - 120
        y = pad + i * 14
        draw.rectangle([x, y, x + 20, y + 10], fill=progress_color(p))
        draw.text((x + 25, y - 1), f"prog {p:.1f}", fill=(60, 60, 60), font=F_SMALL)

    img.save(path)


# ---------------------------------------------------------------------------
# REWARD PREDICTION SCATTER
# ---------------------------------------------------------------------------
def reward_scatter(model, val_obs, val_action, val_reward, path, n=5000, device="cuda"):
    """Scatter: predicted reward vs true reward."""
    model.eval()
    preds = []
    trues = []
    bs = 256
    n = min(n, len(val_obs))
    with torch.no_grad():
        for i in range(0, n, bs):
            obs = val_obs[i:i+bs].to(device)
            act = val_action[i:i+bs].to(device)
            out = model(obs, act)
            preds.append(out["reward_pred"][:, 0].cpu().numpy())
            trues.append(val_reward[i:i+bs].cpu().numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)

    W, H = 700, 700
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    pad = 70

    r_min = min(preds.min(), trues.min()) - 1
    r_max = max(preds.max(), trues.max()) + 1
    rr = r_max - r_min or 1.0

    def to_px(t, p):
        x = pad + int((t - r_min) / rr * (W - 2*pad))
        y = pad + int((1 - (p - r_min) / rr) * (H - 2*pad))
        return x, y

    # Grid
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        v = r_min + frac * rr
        _, y = to_px(v, r_min)
        x, _ = to_px(r_min, v)
        draw.line([(pad, y), (W - pad, y)], fill=(230, 230, 230))
        draw.line([(x, pad), (x, H - pad)], fill=(230, 230, 230))
        draw.text((8, y - 6), f"{v:+.1f}", fill=(100, 100, 100), font=F_SMALL)
        draw.text((x - 10, H - pad + 6), f"{v:+.1f}", fill=(100, 100, 100), font=F_SMALL)

    # Perfect diagonal
    x0, y0 = to_px(r_min, r_min)
    x1, y1 = to_px(r_max, r_max)
    draw.line([(x0, y0), (x1, y1)], fill=(200, 80, 80), width=2)

    # Points
    for t, p in zip(trues, preds):
        x, y = to_px(t, p)
        col = (60, 140, 220) if abs(p - t) < 0.5 else (200, 130, 50)
        draw.ellipse([x-1, y-1, x+1, y+1], fill=col)

    # Correlation
    corr = float(np.corrcoef(trues, preds)[0, 1])
    mse = float(np.mean((trues - preds) ** 2))
    draw.text((W // 2 - 120, 10), "Reward Prediction Accuracy", fill=(30, 30, 30), font=F_LARGE)
    draw.text((20, 40), f"Pearson r = {corr:.3f}   MSE = {mse:.3f}",
              fill=(30, 30, 30), font=F_MED)
    draw.text((W - 300, H - 25), "X = true reward    Y = predicted reward",
              fill=(100, 100, 100), font=F_SMALL)

    img.save(path)


# ---------------------------------------------------------------------------
# POSITION PREDICTION
# ---------------------------------------------------------------------------
def position_scatter(model, val_obs, val_positions, path, n=5000, device="cuda"):
    """Scatter: predicted (x, z) vs true (x, z). Validates position encoding."""
    model.eval()
    preds_all = []
    trues_all = []
    bs = 256
    n = min(n, len(val_obs))
    with torch.no_grad():
        for i in range(0, n, bs):
            obs = val_obs[i:i+bs].to(device)
            z = model.encode(obs, deterministic=True)
            pos_pred = model.predict_position(z).cpu().numpy()
            preds_all.append(pos_pred)
            trues_all.append(val_positions[i:i+bs, :3].cpu().numpy())
    preds = np.concatenate(preds_all)
    trues = np.concatenate(trues_all)

    W, H = 1050, 350
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    labels = ["x", "z", "heading"]
    for i in range(3):
        sub_x = 50 + i * 340
        t = trues[:, i]
        p = preds[:, i]
        v_min = min(t.min(), p.min()) - 0.5
        v_max = max(t.max(), p.max()) + 0.5
        vr = v_max - v_min or 1.0
        size = 280

        def _to(tv, pv):
            x = sub_x + int((tv - v_min) / vr * size)
            y = 50 + int((1 - (pv - v_min) / vr) * size)
            return x, y

        # Diagonal
        x0, y0 = _to(v_min, v_min)
        x1, y1 = _to(v_max, v_max)
        draw.line([(x0, y0), (x1, y1)], fill=(200, 80, 80), width=2)
        draw.rectangle([sub_x, 50, sub_x + size, 50 + size], outline=(180, 180, 180))

        for tv, pv in zip(t, p):
            xp, yp = _to(tv, pv)
            draw.ellipse([xp-1, yp-1, xp+1, yp+1], fill=(60, 140, 220))

        err = float(np.mean(np.abs(t - p)))
        draw.text((sub_x + size // 2 - 30, 20), labels[i], fill=(30, 30, 30), font=F_LARGE)
        draw.text((sub_x, 340), f"MAE: {err:.3f}", fill=(30, 30, 30), font=F_MED)

    draw.text((W // 2 - 150, 5), "Position Prediction from Latent z",
              fill=(30, 30, 30), font=F_LARGE)
    img.save(path)


# ---------------------------------------------------------------------------
# TRAINING LOSS CURVES
# ---------------------------------------------------------------------------
def loss_curves(history, path):
    """Plot per-component loss curves."""
    if not history:
        return

    W, H = 1200, 700
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # 2x3 grid of sub-plots
    keys = ["total", "recon", "next_frame", "reward", "position", "kl"]
    labels = ["Total Loss", "Reconstruction (current frame)", "Next-Frame Prediction",
              "Reward Prediction", "Position Prediction", "KL Divergence"]
    colors = [(200, 60, 80), (60, 140, 200), (60, 180, 120), (220, 140, 40),
              (160, 80, 200), (120, 80, 160)]

    epochs = [h["epoch"] for h in history]
    n = len(epochs)
    sub_w = W // 3
    sub_h = H // 2
    pad_l, pad_r, pad_t, pad_b = 50, 20, 40, 35

    for idx, (key, label, col) in enumerate(zip(keys, labels, colors)):
        r, c = idx // 3, idx % 3
        ox = c * sub_w
        oy = r * sub_h

        try:
            train_vals = [h["train"][key] for h in history]
            val_vals = [h["val"][key] for h in history]
        except KeyError:
            continue

        vmin = min(min(train_vals), min(val_vals))
        vmax = max(max(train_vals), max(val_vals))
        vr = max(vmax - vmin, 1e-6)
        vmin -= vr * 0.05
        vmax += vr * 0.05
        vr = vmax - vmin

        def to_px(i, v):
            x = ox + pad_l + int(i / max(n - 1, 1) * (sub_w - pad_l - pad_r))
            y = oy + pad_t + int((1 - (v - vmin) / vr) * (sub_h - pad_t - pad_b))
            return x, y

        # Grid + axis
        for frac in [0.0, 0.5, 1.0]:
            v = vmin + frac * vr
            _, y = to_px(0, v)
            draw.line([(ox + pad_l, y), (ox + sub_w - pad_r, y)], fill=(240, 240, 240))
            draw.text((ox + 4, y - 5), f"{v:.3f}", fill=(100, 100, 100), font=F_SMALL)

        # Train curve
        for i in range(1, n):
            draw.line([to_px(i-1, train_vals[i-1]), to_px(i, train_vals[i])],
                      fill=col, width=2)
        # Val curve (dashed, lighter)
        val_col = tuple(min(255, int(v * 0.6) + 100) for v in col)
        for i in range(1, n):
            if i % 2 == 0:
                draw.line([to_px(i-1, val_vals[i-1]), to_px(i, val_vals[i])],
                          fill=val_col, width=1)

        # Title
        draw.text((ox + sub_w // 2 - 60, oy + 8), label, fill=(30, 30, 30), font=F_MED)
        draw.text((ox + pad_l + 4, oy + sub_h - 18), "Epoch", fill=(100, 100, 100), font=F_SMALL)

    img.save(path)


# ---------------------------------------------------------------------------
# ARCHITECTURE DIAGRAM
# ---------------------------------------------------------------------------
def architecture_diagram(arch_summary, path):
    """Beautiful ASCII-art style architecture diagram with param counts."""
    W, H = 1200, 700
    img = Image.new("RGB", (W, H), (250, 250, 252))
    draw = ImageDraw.Draw(img)

    draw.text((W // 2 - 180, 10), "VAE World Model v4 Architecture",
              fill=(20, 30, 50), font=F_XLARGE)

    total = arch_summary["total_params"]
    draw.text((W // 2 - 100, 42), f"Total: {total:,} parameters  |  Latent dim: {arch_summary['latent_dim']}",
              fill=(70, 70, 70), font=F_MED)

    # Component boxes
    comps = arch_summary["components"]
    layout = [
        ("encoder", 50, 100, 200, 80, (200, 230, 255)),
        ("decoder", 950, 100, 200, 80, (200, 230, 255)),
        ("action_encoder", 50, 240, 200, 60, (255, 230, 180)),
        ("transition", 450, 240, 300, 80, (200, 255, 200)),
        ("reward_head", 950, 400, 200, 60, (255, 200, 200)),
        ("position_head", 50, 400, 200, 60, (255, 210, 240)),
    ]
    descriptions = {
        "encoder": "Conv(3→32→64→128→256)\nFC → (μ, logσ²) [256]",
        "decoder": "FC(256→16384)\nConvT(256→128→64→32→3)",
        "action_encoder": "MLP(3→64→64)",
        "transition": "MLP(256+64→512→512)\n→ (μ', logσ²') [256] + residual",
        "reward_head": "MLP(256+64→128→64→1)",
        "position_head": "MLP(256→128→64→3)\n(x, z, heading) AUXILIARY",
    }

    for name, x, y, w, h, col in layout:
        draw.rectangle([x, y, x+w, y+h], fill=col, outline=(30, 30, 30), width=2)
        draw.text((x + 8, y + 5), name, fill=(20, 30, 50), font=F_MED)
        desc = descriptions.get(name, "")
        for line_i, line in enumerate(desc.split("\n")):
            draw.text((x + 8, y + 22 + line_i * 13), line, fill=(40, 40, 60), font=F_SMALL)
        params = comps.get(name, 0)
        draw.text((x + 8, y + h - 14), f"{params:,} params", fill=(100, 20, 20), font=F_SMALL)

    # Arrows
    arrows = [
        (250, 140, 450, 280, "z"),
        (250, 270, 450, 275, "a_emb"),
        (750, 280, 950, 140, "z_next → decode"),
        (750, 295, 950, 430, "z_next → reward"),
        (150, 180, 150, 400, "z → position (aux)"),
    ]
    for x1, y1, x2, y2, lbl in arrows:
        draw.line([(x1, y1), (x2, y2)], fill=(50, 50, 80), width=2)
        # Arrowhead
        draw.polygon([(x2, y2), (x2 - 8, y2 - 4), (x2 - 8, y2 + 4)], fill=(50, 50, 80))
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        draw.text((mx, my - 14), lbl, fill=(80, 40, 120), font=F_SMALL)

    # Input/output labels
    draw.text((10, 100 - 20), "Image [3, 128, 128]", fill=(100, 20, 20), font=F_SMALL)
    draw.text((950, 100 - 20), "Predicted Next Image", fill=(100, 20, 20), font=F_SMALL)
    draw.text((10, 240 - 20), "Action [vx, vy, ω]", fill=(100, 20, 20), font=F_SMALL)
    draw.text((950, 400 - 20), "Predicted Reward", fill=(100, 20, 20), font=F_SMALL)
    draw.text((10, 400 - 20), "Aux: Position", fill=(100, 20, 20), font=F_SMALL)

    img.save(path)


def save_gif(frames, path, duration=100):
    if not frames:
        return
    frames[0].save(path, save_all=True, append_images=list(frames[1:]),
                   duration=duration, loop=0, optimize=True)
