"""Scripted controllers for data collection."""
from __future__ import annotations
import math
import numpy as np

from config import (
    MAX_VX, MAX_VY, MAX_OMEGA,
    EXPERT_SPEED, EXPERT_LOOKAHEAD,
    NOISY_VX_NOISE, NOISY_VY_NOISE, NOISY_OMEGA_NOISE,
)
from environment import Car, track_progress, track_point, normalize_angle


def expert_controller(car: Car, speed: float = EXPERT_SPEED,
                      lookahead: float = EXPERT_LOOKAHEAD) -> tuple[float, float, float]:
    """Follow the square track clockwise. Uses original tested logic (v3)."""
    prog = track_progress(car.x, car.z)
    target_prog = prog + lookahead
    tx, tz, th = track_point(target_prog)

    angle_err = normalize_angle(th - car.heading)
    dx = tx - car.x
    dz = tz - car.z
    angle_to_target = math.atan2(dx, dz)
    lateral_err = normalize_angle(angle_to_target - car.heading)

    omega = -2.0 * angle_err - 1.5 * lateral_err
    omega = max(-MAX_OMEGA, min(MAX_OMEGA, omega))

    # Slow down when turning hard (handles corners better)
    speed_factor = speed * (1.0 - 0.5 * min(1.0, abs(omega) / MAX_OMEGA))
    vx = speed_factor * MAX_VX
    vy = 0.0
    return float(vx), float(vy), float(omega)


def noisy_controller(car: Car, speed: float = EXPERT_SPEED) -> tuple[float, float, float]:
    vx, vy, omega = expert_controller(car, speed=speed)
    vx += np.random.randn() * NOISY_VX_NOISE * MAX_VX
    vy += np.random.randn() * NOISY_VY_NOISE * MAX_VY
    omega += np.random.randn() * NOISY_OMEGA_NOISE * MAX_OMEGA
    vx = max(-MAX_VX, min(MAX_VX, vx))
    vy = max(-MAX_VY, min(MAX_VY, vy))
    omega = max(-MAX_OMEGA, min(MAX_OMEGA, omega))
    return float(vx), float(vy), float(omega)


def random_controller() -> tuple[float, float, float]:
    vx = np.random.uniform(-MAX_VX, MAX_VX)
    vy = np.random.uniform(-MAX_VY, MAX_VY)
    omega = np.random.uniform(-MAX_OMEGA, MAX_OMEGA)
    return float(vx), float(vy), float(omega)


def get_controller_action(car: Car, strategy: str) -> tuple[float, float, float]:
    if strategy == "expert":
        return expert_controller(car)
    elif strategy == "noisy":
        return noisy_controller(car)
    elif strategy == "random":
        return random_controller()
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
