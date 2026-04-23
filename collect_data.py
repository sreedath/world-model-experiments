"""
Phase 1: High-quality data collection with checkpoint-based rewards.
Long episodes (1200 steps = 3.6 laps). Per-episode GIFs with rich overlays.
Generates quality visualization plots.
"""
from __future__ import annotations
import json
import os
import time
import numpy as np

from config import (
    N_COLLECT_EPISODES, STEPS_PER_EPISODE,
    EXPERT_FRACTION, NOISY_FRACTION, RANDOM_FRACTION,
    DATA_DIR, VIDEO_DIR, PLOT_DIR, TRAINING_DATA_PATH,
    SEED, ACTION_DIM, N_CHECKPOINTS, ensure_dirs,
)
from environment import SquareTrackEnvV4, get_checkpoint_positions
from controllers import get_controller_action
from visualize import (
    make_overlay_frame, save_gif,
    plot_episode_rewards, plot_action_histogram,
    plot_checkpoint_coverage, plot_trajectory_2d,
)


def assign_strategies(n_episodes):
    n_expert = int(n_episodes * EXPERT_FRACTION)
    n_noisy = int(n_episodes * NOISY_FRACTION)
    n_random = n_episodes - n_expert - n_noisy
    strategies = (["expert"] * n_expert + ["noisy"] * n_noisy + ["random"] * n_random)
    np.random.shuffle(strategies)
    return strategies


def collect_data(n_episodes=N_COLLECT_EPISODES, steps_per_episode=STEPS_PER_EPISODE,
                 gif_episodes_per_strategy=3, trajectory_plots_per_strategy=3):
    ensure_dirs()
    np.random.seed(SEED)

    print(f"=== Collecting data: {n_episodes} episodes x {steps_per_episode} steps ===")
    print(f"Each episode covers ~{steps_per_episode * 0.1 * 1.2 / 40:.1f} laps at full speed")

    env = SquareTrackEnvV4()
    strategies = assign_strategies(n_episodes)

    # Storage
    max_trans = n_episodes * steps_per_episode
    imgs_prev = np.zeros((max_trans, 128, 128, 3), dtype=np.uint8)
    imgs_next = np.zeros((max_trans, 128, 128, 3), dtype=np.uint8)
    actions = np.zeros((max_trans, ACTION_DIM), dtype=np.float32)
    rewards = np.zeros(max_trans, dtype=np.float32)
    dones = np.zeros(max_trans, dtype=bool)
    positions = np.zeros((max_trans, 6), dtype=np.float32)
    episode_ids = np.zeros(max_trans, dtype=np.int32)

    idx = 0
    strategy_counts = {"expert": 0, "noisy": 0, "random": 0}
    gif_tracker = {}

    # Stats
    per_episode_cum_rewards = []
    per_episode_laps = []
    per_episode_checkpoints = []
    per_episode_strategies = []
    checkpoint_visit_counts = [0] * N_CHECKPOINTS

    t0 = time.time()

    for ep in range(n_episodes):
        strategy = strategies[ep]
        strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1

        use_random_start = strategy == "random"
        if use_random_start:
            obs = env.reset_random()
        else:
            obs = env.reset(on_tape=True)

        should_save_gif = gif_tracker.get(strategy, 0) < gif_episodes_per_strategy
        should_save_traj = gif_tracker.get(f"{strategy}_traj", 0) < trajectory_plots_per_strategy
        gif_frames = [] if should_save_gif else None
        traj_positions = [] if should_save_traj else None

        ep_start_idx = idx
        cum_reward = 0.0

        for step in range(steps_per_episode):
            vx, vy, omega = get_controller_action(env.car, strategy)
            obs_next, reward, done, info = env.step(vx, vy, omega)
            cum_reward += reward

            imgs_prev[idx] = obs
            imgs_next[idx] = obs_next
            actions[idx] = [vx, vy, omega]
            rewards[idx] = reward
            dones[idx] = done
            positions[idx] = [info["x"], info["z"], info["heading"],
                              info["vx"], info["vy"], info["omega"]]
            episode_ids[idx] = ep
            idx += 1

            # Track checkpoint visits
            if info.get("checkpoint_crossed"):
                cp = info.get("last_checkpoint_idx", -1)
                if 0 <= cp < N_CHECKPOINTS:
                    checkpoint_visit_counts[cp] += 1

            if traj_positions is not None and step % 4 == 0:
                traj_positions.append((info["x"], info["z"]))

            if gif_frames is not None and step % 4 == 0:
                frame = make_overlay_frame(
                    obs_next, episode_id=ep, step=step,
                    action=(vx, vy, omega), reward=reward, cum_reward=cum_reward,
                    info={**info, "strategy": strategy},
                )
                gif_frames.append(frame)

            obs = obs_next
            if done:
                obs = env.reset_random() if use_random_start else env.reset(on_tape=True)

        # Save stats
        per_episode_cum_rewards.append(cum_reward)
        per_episode_laps.append(info.get("total_laps", 0))
        per_episode_checkpoints.append(info.get("checkpoints_collected", 0) + info.get("total_laps", 0) * N_CHECKPOINTS)
        per_episode_strategies.append(strategy)

        # Save GIF
        if gif_frames and len(gif_frames) > 10:
            gc = gif_tracker.get(strategy, 0)
            path = os.path.join(VIDEO_DIR, f"collect_{strategy}_ep{gc:02d}.gif")
            save_gif(gif_frames, path, duration=80)
            gif_tracker[strategy] = gc + 1

        # Save trajectory plot
        if traj_positions and len(traj_positions) > 10:
            gc = gif_tracker.get(f"{strategy}_traj", 0)
            path = os.path.join(PLOT_DIR, f"trajectory_{strategy}_ep{gc:02d}.png")
            plot_trajectory_2d(
                traj_positions, get_checkpoint_positions(), path,
                title=f"{strategy.upper()} Episode  cum_reward={cum_reward:.1f}  "
                      f"laps={info.get('total_laps', 0)}",
            )
            gif_tracker[f"{strategy}_traj"] = gc + 1

        if (ep + 1) % 20 == 0:
            elapsed = time.time() - t0
            print(f"  Ep {ep+1}/{n_episodes} ({elapsed:.0f}s) cum_r={cum_reward:.0f} laps={info.get('total_laps', 0)}")

    imgs_prev = imgs_prev[:idx]
    imgs_next = imgs_next[:idx]
    actions = actions[:idx]
    rewards = rewards[:idx]
    dones = dones[:idx]
    positions = positions[:idx]
    episode_ids = episode_ids[:idx]

    elapsed = time.time() - t0
    print(f"Collected {idx} transitions in {elapsed:.1f}s")
    print(f"Reward range: [{rewards.min():.3f}, {rewards.max():.3f}]")
    print(f"Reward mean: {rewards.mean():.4f}, std: {rewards.std():.4f}")
    print(f"Strategy counts: {strategy_counts}")
    print(f"Total laps: {sum(per_episode_laps)}")
    print(f"Per-strategy cum_reward:")
    for s in ["expert", "noisy", "random"]:
        rs = [r for r, st in zip(per_episode_cum_rewards, per_episode_strategies) if st == s]
        if rs:
            print(f"  {s}: mean={np.mean(rs):.1f}  min={min(rs):.1f}  max={max(rs):.1f}")

    # Save dataset
    np.savez_compressed(
        TRAINING_DATA_PATH,
        imgs_prev=imgs_prev, imgs_next=imgs_next,
        actions=actions, rewards=rewards, dones=dones,
        positions=positions, episode_ids=episode_ids,
    )
    sz_mb = os.path.getsize(TRAINING_DATA_PATH) / (1024 * 1024)
    print(f"Saved to {TRAINING_DATA_PATH} ({sz_mb:.1f} MB)")

    # Plots
    print("Generating quality plots...")
    plot_episode_rewards(
        per_episode_cum_rewards,
        os.path.join(PLOT_DIR, "episode_rewards.png"),
        title="Cumulative Reward per Episode",
    )
    plot_action_histogram(
        actions, os.path.join(PLOT_DIR, "action_distribution.png"),
        title="Action Distribution (all transitions)",
    )
    plot_checkpoint_coverage(
        checkpoint_visit_counts,
        os.path.join(PLOT_DIR, "checkpoint_coverage.png"),
        title="Checkpoint Visits (all episodes)",
    )

    # Per-strategy reward plots
    for s in ["expert", "noisy", "random"]:
        rs = [r for r, st in zip(per_episode_cum_rewards, per_episode_strategies) if st == s]
        if rs:
            plot_episode_rewards(
                rs, os.path.join(PLOT_DIR, f"episode_rewards_{s}.png"),
                title=f"Cumulative Reward per Episode ({s.upper()})",
            )

    # Metadata
    metadata = {
        "n_episodes": n_episodes,
        "steps_per_episode": steps_per_episode,
        "n_transitions": int(idx),
        "strategy_counts": strategy_counts,
        "total_laps": int(sum(per_episode_laps)),
        "reward_mean": float(rewards.mean()),
        "reward_std": float(rewards.std()),
        "reward_min": float(rewards.min()),
        "reward_max": float(rewards.max()),
        "per_strategy_reward_mean": {
            s: float(np.mean([r for r, st in zip(per_episode_cum_rewards, per_episode_strategies) if st == s]))
            for s in ["expert", "noisy", "random"]
            if any(st == s for st in per_episode_strategies)
        },
        "checkpoint_visit_counts": checkpoint_visit_counts,
        "elapsed_s": elapsed,
    }
    with open(os.path.join(DATA_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print("Metadata saved")

    env.release()
    return TRAINING_DATA_PATH


if __name__ == "__main__":
    collect_data()
