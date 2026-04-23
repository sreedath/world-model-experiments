"""
Gymnasium env wrapping the frozen VAE world model.
Policy operates on latent z [256], not pixels.
Dream rollouts are fast because no encoding/decoding per step.
"""
from __future__ import annotations
from typing import Any
import gymnasium
import numpy as np
import torch

LATENT_DIM = 256
ACTION_DIM = 3
MAX_VX = 1.2
MAX_VY = 1.0
MAX_OMEGA = 1.8


class DreamEnvLatent(gymnasium.Env):
    """
    Gymnasium env in world model latent space.

    Observation: z (LATENT_DIM,) float32
    Action: 3D continuous [-1, 1] normalized -> scaled to (vx, vy, omega)
    Reward: predicted by world model reward head
    """
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, world_model, anchor_images, max_steps=128, device="cuda"):
        super().__init__()
        self.observation_space = gymnasium.spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(LATENT_DIM,), dtype=np.float32,
        )
        self.action_space = gymnasium.spaces.Box(
            low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        )
        self.world_model = world_model
        self.anchor_images = anchor_images
        self.max_steps = max_steps
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._step_count = 0
        self._current_z = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        idx = self.np_random.integers(0, len(self.anchor_images))
        real_img = self.anchor_images[idx]
        img_tensor = (
            torch.from_numpy(real_img.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        ).to(self.device)
        with torch.no_grad():
            self._current_z = self.world_model.encode(img_tensor, deterministic=True)
        self._step_count = 0
        return self._current_z[0].cpu().numpy(), {}

    def step(self, action):
        scaled = np.array([
            action[0] * MAX_VX,
            action[1] * MAX_VY,
            action[2] * MAX_OMEGA,
        ], dtype=np.float32)
        action_tensor = torch.from_numpy(scaled).unsqueeze(0).to(self.device)
        with torch.no_grad():
            z_next = self.world_model.predict_next(self._current_z, action_tensor, deterministic=True)
            reward_pred = self.world_model.predict_reward(z_next, action_tensor)
        self._current_z = z_next
        self._step_count += 1
        obs = z_next[0].cpu().numpy()
        reward = float(reward_pred[0, 0].cpu())
        truncated = self._step_count >= self.max_steps
        return obs, reward, False, truncated, {"step": self._step_count}

    def render(self):
        if self._current_z is None:
            return np.zeros((128, 128, 3), dtype=np.uint8)
        with torch.no_grad():
            decoded = self.world_model.decode(self._current_z)
        return (decoded[0].cpu().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
