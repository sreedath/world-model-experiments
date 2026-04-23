"""
Iter 9: World Model + PPO with position-based analytic reward.

Instead of using the (noisy, gameable) reward head, use the WORLD MODEL'S
POSITION HEAD outputs to compute reward analytically inside the dream env.

The position head was forced to encode track position into z. We can use
its predicted (x, z, heading) to evaluate "is the agent near the tape?
moving forward along the track?" - mirroring the actual env reward.

This:
1. Still uses the world model (encoder + transition + position head + decoder)
2. Eliminates reward head's gameable behavior
3. Grounds reward in interpretable physics
"""
from __future__ import annotations
import json, math, os, time
import numpy as np
import torch
import gymnasium
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from models import WorldModelV4

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
TRAINING_DATA_PATH = os.path.join(OUTPUT_DIR, "data", "training_data.npz")
WORLD_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "world_model_best.pt")
ITER9_POLICY_PATH = os.path.join(CHECKPOINT_DIR, "iter9_policy")
ITER9_METRICS_PATH = os.path.join(CHECKPOINT_DIR, "iter9_metrics.json")

# Track constants for reward
HALF = 5.0
MAX_VX = 1.2
MAX_VY = 1.0
MAX_OMEGA = 1.8
LATENT_DIM = 256

TOTAL_TIMESTEPS = 500_000
DREAM_STEPS = 64  # shorter to limit drift
N_ENVS = 4
N_STEPS = 128


def tape_distance_torch(x, z):
    """Torch version of tape distance."""
    h = HALF
    cx = torch.clamp(x, -h, h)
    cz = torch.clamp(z, -h, h)
    d_top = torch.sqrt((x - cx)**2 + (z - h)**2)
    d_bot = torch.sqrt((x - cx)**2 + (z + h)**2)
    d_left = torch.sqrt((x + h)**2 + (z - cz)**2)
    d_right = torch.sqrt((x - h)**2 + (z - cz)**2)
    return torch.stack([d_top, d_bot, d_left, d_right]).min(dim=0).values


def track_progress_np(x, z):
    """Get progress along track (0-4)."""
    h = HALF
    edges = [
        (max(-h, min(h, x)) - (-h)) / (2*h),
        1.0 + (h - max(-h, min(h, z))) / (2*h),
        2.0 + (h - max(-h, min(h, x))) / (2*h),
        3.0 + (max(-h, min(h, z)) - (-h)) / (2*h),
    ]
    dists = [abs(z-h), abs(x-h), abs(z+h), abs(x+h)]
    return edges[int(np.argmin(dists))] % 4.0


class DreamEnvPosReward(gymnasium.Env):
    """
    Dream env that uses position head for analytic reward computation.
    """
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, world_model, anchor_images, max_steps=DREAM_STEPS, device="cuda"):
        super().__init__()
        self.observation_space = gymnasium.spaces.Box(
            low=-np.inf, high=np.inf, shape=(LATENT_DIM,), dtype=np.float32
        )
        self.action_space = gymnasium.spaces.Box(
            low=np.array([-1, -1, -1], dtype=np.float32),
            high=np.array([1, 1, 1], dtype=np.float32),
        )
        self.world_model = world_model
        self.anchor_images = anchor_images
        self.max_steps = max_steps
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._step = 0
        self._z = None
        self._prev_progress = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        idx = self.np_random.integers(0, len(self.anchor_images))
        img = self.anchor_images[idx]
        img_t = torch.from_numpy(img.copy()).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        with torch.no_grad():
            self._z = self.world_model.encode(img_t, deterministic=True)
            pos = self.world_model.predict_position(self._z)[0]
        self._prev_progress = track_progress_np(float(pos[0]), float(pos[1]))
        self._step = 0
        return self._z[0].cpu().numpy(), {}

    def step(self, action):
        scaled = np.array([action[0]*MAX_VX, action[1]*MAX_VY, action[2]*MAX_OMEGA], dtype=np.float32)
        a_t = torch.from_numpy(scaled).unsqueeze(0).to(self.device)
        with torch.no_grad():
            z_next = self.world_model.predict_next(self._z, a_t, deterministic=True)
            pos = self.world_model.predict_position(z_next)[0]

        x, z, heading = float(pos[0]), float(pos[1]), float(pos[2])
        td_t = tape_distance_torch(pos[0:1], pos[1:2])
        td = float(td_t[0])
        prog = track_progress_np(x, z)

        # ANALYTIC REWARD computed from predicted position:
        reward = 0.0
        # Forward progress along track (positive direction)
        delta = prog - self._prev_progress
        if delta < -2.0: delta += 4.0
        elif delta > 2.0: delta -= 4.0
        reward += 5.0 * delta  # strong signal

        # Centerline proximity
        if td < 0.3:
            reward += 0.1
        elif td > 0.5:
            reward -= 0.5
        if td > 2.0:
            reward -= 1.5

        # Hard backward penalty (vx is in scaled action space)
        if scaled[0] < 0:
            reward -= 1.0 * abs(scaled[0] / MAX_VX)

        self._prev_progress = prog
        self._z = z_next
        self._step += 1
        truncated = self._step >= self.max_steps

        return z_next[0].cpu().numpy(), float(reward), False, truncated, {
            "predicted_x": x, "predicted_z": z, "predicted_td": td,
        }


class MetricsCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.episode_rewards = []
        self.episode_timesteps = []
        self._cur = {}

    def _on_step(self) -> bool:
        for i in range(len(self.locals.get("dones", []))):
            self._cur[i] = self._cur.get(i, 0.0) + float(self.locals["rewards"][i])
            if self.locals["dones"][i]:
                self.episode_rewards.append(self._cur[i])
                self.episode_timesteps.append(self.num_timesteps)
                self._cur[i] = 0.0
        return True


def main():
    torch.manual_seed(42); np.random.seed(42)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading world model...")
    wm = WorldModelV4().to(device)
    wm.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=device, weights_only=True))
    wm.eval()
    for p in wm.parameters(): p.requires_grad = False

    print("Loading anchor images...")
    data = np.load(TRAINING_DATA_PATH)
    anchors = data["imgs_prev"]

    def make_env():
        return DreamEnvPosReward(wm, anchors, max_steps=DREAM_STEPS, device=device)
    env = DummyVecEnv([make_env for _ in range(N_ENVS)])

    model = PPO(
        "MlpPolicy", env,
        learning_rate=3e-4, n_steps=N_STEPS, batch_size=64, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
        verbose=1, seed=42, device=device,
    )

    cb = MetricsCallback()
    t0 = time.time()
    print(f"PPO with position-based reward, {TOTAL_TIMESTEPS:,} timesteps...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[cb], progress_bar=False)
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.0f}s")

    model.save(ITER9_POLICY_PATH)
    with open(ITER9_METRICS_PATH, "w") as f:
        json.dump({
            "elapsed_s": elapsed,
            "total_timesteps": TOTAL_TIMESTEPS,
            "episode_rewards": cb.episode_rewards,
            "episode_timesteps": cb.episode_timesteps,
            "n_episodes": len(cb.episode_rewards),
            "approach": "PPO in dream env with position-head-based analytic reward",
        }, f)
    print(f"Saved to {ITER9_POLICY_PATH}")


if __name__ == "__main__":
    main()
