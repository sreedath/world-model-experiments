"""
Train PPO policy in the frozen VAE world model's latent space.

The policy (MlpPolicy) sees only z[256] - never decoded pixels.
This avoids pixel-drift issues and is 10-50x faster than pixel-based training.

Tracks detailed metrics for visualization:
- Per-episode cumulative rewards
- PPO losses (policy, value, entropy)
- KL divergence, clip fraction, explained variance
- Action distribution snapshots
- Sample dream rollouts at checkpoints
"""
from __future__ import annotations
import json
import os
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from models import WorldModelV4
from dream_env import DreamEnvLatent, LATENT_DIM, ACTION_DIM, MAX_VX, MAX_VY, MAX_OMEGA

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
TRAINING_DATA_PATH = os.path.join(OUTPUT_DIR, "data", "training_data.npz")
WORLD_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "world_model_best.pt")
POLICY_PATH = os.path.join(CHECKPOINT_DIR, "ppo_policy_final")
METRICS_PATH = os.path.join(CHECKPOINT_DIR, "ppo_metrics.json")

TOTAL_TIMESTEPS = 500_000
N_ENVS = 4
DREAM_STEPS = 128
N_STEPS = 128
BATCH_SIZE = 64
N_EPOCHS = 10
LR = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.01
VF_COEF = 0.5
SEED = 42


class MetricsCallback(BaseCallback):
    """Track all metrics for visualization."""

    def __init__(self):
        super().__init__()
        # Per-episode
        self.episode_rewards = []        # cumulative reward per episode
        self.episode_lengths = []
        self.episode_timesteps = []      # timestep at episode end
        self._current_rewards = {}
        self._current_lengths = {}

        # Per-iteration (PPO update)
        self.iter_policy_loss = []
        self.iter_value_loss = []
        self.iter_entropy_loss = []
        self.iter_approx_kl = []
        self.iter_clip_fraction = []
        self.iter_explained_var = []
        self.iter_mean_reward = []
        self.iter_timesteps = []

        # Action distributions (sampled periodically)
        self.action_snapshots = []  # list of {"t": timestep, "actions": (N, 3) array}

    def _on_step(self) -> bool:
        for i in range(len(self.locals.get("dones", []))):
            r = float(self.locals["rewards"][i])
            self._current_rewards[i] = self._current_rewards.get(i, 0.0) + r
            self._current_lengths[i] = self._current_lengths.get(i, 0) + 1
            if self.locals["dones"][i]:
                self.episode_rewards.append(self._current_rewards[i])
                self.episode_lengths.append(self._current_lengths[i])
                self.episode_timesteps.append(self.num_timesteps)
                self._current_rewards[i] = 0.0
                self._current_lengths[i] = 0
        return True

    def _on_rollout_end(self) -> None:
        """After PPO collects n_steps, snapshot action distribution."""
        if self.model.rollout_buffer.actions is not None:
            acts = self.model.rollout_buffer.actions.reshape(-1, ACTION_DIM)
            # Keep only 1k samples to save memory
            if len(acts) > 1000:
                idx = np.random.choice(len(acts), 1000, replace=False)
                acts = acts[idx]
            # Snapshot every ~20 rollouts
            if len(self.action_snapshots) == 0 or (
                self.num_timesteps - self.action_snapshots[-1]["t"] > 20000
            ):
                self.action_snapshots.append({
                    "t": self.num_timesteps,
                    "actions": acts.tolist(),
                })


class TrainingInfoCallback(BaseCallback):
    """Extract PPO training metrics each update."""

    def __init__(self, metrics_cb):
        super().__init__()
        self.metrics_cb = metrics_cb
        self._last_logged = {}

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        # After each rollout, log training metrics from logger
        try:
            lg = self.model.logger.name_to_value
            if "train/policy_gradient_loss" in lg:
                self.metrics_cb.iter_policy_loss.append(float(lg["train/policy_gradient_loss"]))
            if "train/value_loss" in lg:
                self.metrics_cb.iter_value_loss.append(float(lg["train/value_loss"]))
            if "train/entropy_loss" in lg:
                self.metrics_cb.iter_entropy_loss.append(float(lg["train/entropy_loss"]))
            if "train/approx_kl" in lg:
                self.metrics_cb.iter_approx_kl.append(float(lg["train/approx_kl"]))
            if "train/clip_fraction" in lg:
                self.metrics_cb.iter_clip_fraction.append(float(lg["train/clip_fraction"]))
            if "train/explained_variance" in lg:
                self.metrics_cb.iter_explained_var.append(float(lg["train/explained_variance"]))
            self.metrics_cb.iter_timesteps.append(self.num_timesteps)

            # Mean episode reward recently (last 50 episodes)
            if len(self.metrics_cb.episode_rewards) > 0:
                recent = self.metrics_cb.episode_rewards[-50:]
                self.metrics_cb.iter_mean_reward.append(float(np.mean(recent)))
            else:
                self.metrics_cb.iter_mean_reward.append(0.0)
        except Exception:
            pass


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load frozen world model
    wm = WorldModelV4().to(device)
    wm.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=device, weights_only=True))
    wm.eval()
    for p in wm.parameters():
        p.requires_grad = False
    print(f"World model loaded: {sum(p.numel() for p in wm.parameters()):,} params (frozen)")

    # Load anchor images
    print("Loading anchor images...")
    data = np.load(TRAINING_DATA_PATH)
    anchor_images = data["imgs_prev"]
    print(f"  {len(anchor_images)} anchor images")

    def make_env():
        return DreamEnvLatent(wm, anchor_images, max_steps=DREAM_STEPS, device=device)

    env = DummyVecEnv([make_env for _ in range(N_ENVS)])

    # PPO with MlpPolicy (operates on z[256])
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=LR,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_range=CLIP_RANGE,
        ent_coef=ENT_COEF,
        vf_coef=VF_COEF,
        max_grad_norm=0.5,
        verbose=1,
        seed=SEED,
        device=device,
    )

    total_params = sum(p.numel() for p in model.policy.parameters())
    print(f"Policy params: {total_params:,}")

    metrics_cb = MetricsCallback()
    info_cb = TrainingInfoCallback(metrics_cb)

    t0 = time.time()
    print(f"Training PPO for {TOTAL_TIMESTEPS:,} timesteps...")
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[metrics_cb, info_cb],
        progress_bar=False,
    )
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.0f}s ({elapsed/60:.1f} min)")

    # Save policy
    model.save(POLICY_PATH)
    print(f"Saved: {POLICY_PATH}")

    # Save detailed metrics
    metrics = {
        "total_timesteps": TOTAL_TIMESTEPS,
        "elapsed_s": elapsed,
        "total_params": total_params,
        "episode_rewards": metrics_cb.episode_rewards,
        "episode_lengths": metrics_cb.episode_lengths,
        "episode_timesteps": metrics_cb.episode_timesteps,
        "iter_timesteps": metrics_cb.iter_timesteps,
        "iter_policy_loss": metrics_cb.iter_policy_loss,
        "iter_value_loss": metrics_cb.iter_value_loss,
        "iter_entropy_loss": metrics_cb.iter_entropy_loss,
        "iter_approx_kl": metrics_cb.iter_approx_kl,
        "iter_clip_fraction": metrics_cb.iter_clip_fraction,
        "iter_explained_var": metrics_cb.iter_explained_var,
        "iter_mean_reward": metrics_cb.iter_mean_reward,
        "action_snapshots": metrics_cb.action_snapshots,
        "hyperparameters": {
            "total_timesteps": TOTAL_TIMESTEPS,
            "n_envs": N_ENVS,
            "dream_steps": DREAM_STEPS,
            "n_steps": N_STEPS,
            "batch_size": BATCH_SIZE,
            "n_epochs": N_EPOCHS,
            "learning_rate": LR,
            "gamma": GAMMA,
            "gae_lambda": GAE_LAMBDA,
            "clip_range": CLIP_RANGE,
            "ent_coef": ENT_COEF,
            "vf_coef": VF_COEF,
        },
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f)
    print(f"Metrics saved: {METRICS_PATH}")


if __name__ == "__main__":
    main()
