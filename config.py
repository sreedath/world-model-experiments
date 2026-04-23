"""Config for World Model v4: checkpoint-based rewards with 20 checkpoints."""
import os
import math

# Scene (matching Three.js square track)
SQUARE_SIZE = 10.0
STRIP_W = 0.50
FLOOR_SIZE = 60.0
HALF = SQUARE_SIZE / 2.0
SAFE_RADIUS = 7.5
TAPE_Y = 0.01

FLOOR_COLOR = (71/255, 77/255, 90/255)
TAPE_COLOR = (1.0, 1.0, 1.0)
SKY_COLOR = (107/255, 122/255, 150/255)
CRATE_COLOR = (156/255, 106/255, 58/255)
CONE_COLOR = (238/255, 122/255, 58/255)
PILLAR_COLOR = (112/255, 120/255, 136/255)
CHECKPOINT_COLOR = (1.0, 0.15, 0.2)  # Red dots for checkpoints

FOG_NEAR = 30.0
FOG_FAR = 70.0

# Car
MAX_VX = 1.2
MAX_VY = 1.0
MAX_OMEGA = 1.8
ACCEL = 6.0
WHEEL_R = 0.10
CHASSIS_H = 0.06
CHASSIS_L = 0.80

# Camera
CAM_FOV = 70.0
CAM_NEAR = 0.05
CAM_FAR = 60.0
IMG_SIZE = 128
CAM_LOCAL_Y = WHEEL_R + CHASSIS_H + 0.03 + 0.22
CAM_LOCAL_Z = CHASSIS_L / 2 - 0.10 + 0.04
CAM_LOOKAT_Y = CAM_LOCAL_Y - 0.40
CAM_LOOKAT_Z = CAM_LOCAL_Z + 0.60

# Action
ACTION_DIM = 3
ACTION_KEYS = ["vx", "vy", "omega"]

# 20 CHECKPOINTS evenly spaced around the square
# progress range is 0-4 (0-1 top edge, 1-2 right edge, 2-3 bottom edge, 3-4 left edge)
N_CHECKPOINTS = 20
CHECKPOINT_PROGRESSES = [i * (4.0 / N_CHECKPOINTS) for i in range(N_CHECKPOINTS)]
# That gives checkpoints at progress 0, 0.2, 0.4, ..., 3.8
CHECKPOINT_RADIUS = 0.60  # very forgiving for corner cutting

# Reward design (simple, checkpoint-based)
CHECKPOINT_BONUS = 10.0     # +10 for each new checkpoint crossed in correct sequence
CHECKPOINT_BACKTRACK = -5.0 # -5 if returning to a previous checkpoint (wrong direction)
TIME_PENALTY = -0.05        # -0.05 per step (encourages speed)
OFFTRACK_PENALTY = -1.0     # -1.0 per step while tape_dist > 0.5
OUT_OF_BOUNDS_PENALTY = -5.0
OUT_OF_BOUNDS_MARGIN = 25.0
LAP_BONUS = 50.0            # big bonus when completing a full lap (20 checkpoints)

# Data collection - LONG EPISODES to cover multiple laps and corners
N_COLLECT_EPISODES = 200
STEPS_PER_EPISODE = 1200    # ~3.6 laps per episode at full speed
DT = 0.1
EXPERT_SPEED = 0.55  # slower so corners are handled well

EXPERT_FRACTION = 0.55      # Most data is clean expert
NOISY_FRACTION = 0.25
RANDOM_FRACTION = 0.20
EXPERT_LOOKAHEAD = 0.08  # tighter tape following

NOISY_VX_NOISE = 0.12
NOISY_VY_NOISE = 0.08
NOISY_OMEGA_NOISE = 0.25

SEED = 42

# Decor
CRATE_POSITIONS = [
    (9.0, 0.35, -2.0), (-9.5, 0.35, 4.0), (2.0, 0.35, 9.5),
    (-2.5, 0.35, -10.0), (11.0, 0.35, 8.5), (-11.5, 0.35, -8.0),
    (13.0, 0.35, 2.5), (13.0, 1.05, 2.5),
]
CONE_POSITIONS = [
    (8.5, 0.275, 6.0), (-7.8, 0.275, -7.5), (6.5, 0.275, -9.5),
    (-6.5, 0.275, 9.0), (10.0, 0.275, -5.5), (-10.5, 0.275, 1.5),
]
PILLAR_POSITIONS = [
    (16, 1.1, 16), (-16, 1.1, 16), (16, 1.1, -16),
    (-16, 1.1, -16), (0, 1.1, 18), (0, 1.1, -18),
]

# Paths
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
DATA_DIR = os.path.join(OUTPUT_DIR, "data")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
TRAINING_DATA_PATH = os.path.join(DATA_DIR, "training_data.npz")


def ensure_dirs() -> None:
    for d in [OUTPUT_DIR, DATA_DIR, VIDEO_DIR, PLOT_DIR, CHECKPOINT_DIR]:
        os.makedirs(d, exist_ok=True)
