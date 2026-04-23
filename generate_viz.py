"""
Generate all world model visualizations after training.
Called after train_world_model.py completes.
"""
from __future__ import annotations
import json
import os
import numpy as np
import torch

from models import WorldModelV4
from visualize_world_model import (
    reconstruction_grid, prediction_grid, prediction_error_maps,
    dream_rollout_strip, reality_vs_dream_gif, action_conditioning_demo,
    latent_pca_plot, reward_scatter, position_scatter,
    loss_curves, architecture_diagram, save_gif,
)

TRAINING_DATA_PATH = os.path.join(os.path.dirname(__file__), "outputs", "data", "training_data.npz")
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "checkpoints")
PLOT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "plots")
VIDEO_DIR = os.path.join(os.path.dirname(__file__), "outputs", "videos")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Generating viz on {device}")

    # Load model
    model = WorldModelV4().to(device)
    ckpt_path = os.path.join(CHECKPOINT_DIR, "world_model_best.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    print(f"Loaded {ckpt_path}")

    # Architecture
    arch = model.get_architecture_summary()
    with open(os.path.join(CHECKPOINT_DIR, "architecture.json"), "w") as f:
        json.dump(arch, f, indent=2)
    architecture_diagram(arch, os.path.join(PLOT_DIR, "wm_architecture.png"))
    print("  Architecture diagram")

    # Load validation data
    data_dir = os.path.dirname(TRAINING_DATA_PATH)
    npy_prev = os.path.join(data_dir, "imgs_prev.npy")
    if os.path.exists(npy_prev):
        imgs_prev = np.load(npy_prev)
        imgs_next = np.load(os.path.join(data_dir, "imgs_next.npy"))
        actions = np.load(os.path.join(data_dir, "actions.npy"))
        rewards = np.load(os.path.join(data_dir, "rewards.npy"))
        positions = np.load(os.path.join(data_dir, "positions.npy"))
    else:
        data = np.load(TRAINING_DATA_PATH)
        imgs_prev = data["imgs_prev"]
        imgs_next = data["imgs_next"]
        actions = data["actions"]
        rewards = data["rewards"]
        positions = data["positions"]

    n = len(imgs_prev)
    n_val_start = int(n * 0.9)
    # Validation slice
    v_obs = torch.from_numpy(imgs_prev[n_val_start:n_val_start+5000].copy()).permute(0, 3, 1, 2).float() / 255.0
    v_next = torch.from_numpy(imgs_next[n_val_start:n_val_start+5000].copy()).permute(0, 3, 1, 2).float() / 255.0
    v_action = torch.from_numpy(actions[n_val_start:n_val_start+5000].copy()).float()
    v_reward = torch.from_numpy(rewards[n_val_start:n_val_start+5000].copy()).float()
    v_pos = torch.from_numpy(positions[n_val_start:n_val_start+5000].copy()).float()

    # Reconstruction
    reconstruction_grid(model, v_obs, os.path.join(PLOT_DIR, "wm_reconstruction_grid.png"),
                        n=16, device=device)
    print("  Reconstruction grid")

    # Prediction
    prediction_grid(model, v_obs, v_next, v_action, v_reward,
                    os.path.join(PLOT_DIR, "wm_prediction_grid.png"), n=9, device=device)
    print("  Prediction grid")

    # Error maps
    prediction_error_maps(model, v_obs, v_next, v_action,
                          os.path.join(PLOT_DIR, "wm_error_maps.png"), n=8, device=device)
    print("  Error maps")

    # Reward scatter
    reward_scatter(model, v_obs, v_action, v_reward,
                   os.path.join(PLOT_DIR, "wm_reward_scatter.png"), device=device)
    print("  Reward scatter")

    # Position scatter
    position_scatter(model, v_obs, v_pos,
                     os.path.join(PLOT_DIR, "wm_position_scatter.png"), device=device)
    print("  Position scatter")

    # Latent PCA
    try:
        latent_pca_plot(model, v_obs, v_pos,
                        os.path.join(PLOT_DIR, "wm_latent_pca.png"), n=3000, device=device)
        print("  Latent PCA")
    except Exception as e:
        print(f"  Latent PCA failed: {e}")

    # Dream strips (multiple)
    for ep_offset in range(6):
        start = np.random.randint(0, len(v_obs) - 15)
        start_obs = v_obs[start]
        # Use real actions from that episode
        dream_actions = [v_action[start + i].tolist() for i in range(12)]
        dream_rollout_strip(
            model, start_obs, dream_actions,
            os.path.join(PLOT_DIR, f"wm_dream_strip_{ep_offset:02d}.png"),
            label=f"Dream Rollout #{ep_offset}  (12-step)",
            device=device,
        )
    print("  Dream strips")

    # Reality vs dream GIFs
    for gif_i in range(3):
        start = np.random.randint(0, len(v_obs) - 30)
        obs_seq_tensor = v_obs[start:start+25]  # (T, 3, 128, 128)
        obs_seq = (obs_seq_tensor.permute(0, 2, 3, 1).numpy() * 255).clip(0, 255).astype(np.uint8)
        action_seq = v_action[start:start+25].tolist()
        reality_vs_dream_gif(
            model, obs_seq, action_seq,
            os.path.join(VIDEO_DIR, f"wm_reality_vs_dream_{gif_i:02d}.gif"),
            device=device,
        )
    print("  Reality-vs-dream GIFs")

    # Action conditioning
    for demo_i in range(3):
        start = np.random.randint(0, len(v_obs))
        action_conditioning_demo(
            model, v_obs[start],
            os.path.join(PLOT_DIR, f"wm_action_conditioning_{demo_i:02d}.png"),
            device=device,
        )
    print("  Action conditioning demos")

    # Loss curves
    hist_path = os.path.join(CHECKPOINT_DIR, "training_history.json")
    if os.path.exists(hist_path):
        with open(hist_path) as f:
            history = json.load(f)
        loss_curves(history, os.path.join(PLOT_DIR, "wm_loss_curves.png"))
        print("  Loss curves")

    print("\nAll visualizations generated.")


if __name__ == "__main__":
    main()
