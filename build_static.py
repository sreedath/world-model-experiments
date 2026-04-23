"""
Build static site assets for Vercel deployment.

Copies plots, GIFs, and metadata into vercel/public/ then writes a
master index.json that the frontend uses to discover available iterations
and their artifacts.
"""
from __future__ import annotations
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
VERCEL_DIR = ROOT / "vercel"
ITER_DIR = VERCEL_DIR / "iterations"
OUTPUT_DIR = ROOT / "outputs"


def build_iteration(name: str, label: str, description: str,
                    plot_pattern: str | list, video_pattern: str | list,
                    extra_files: list[str] = None,
                    summary_file: str | None = None,
                    exclude_plots: list[str] = None):
    """Copy iteration artifacts into vercel/iterations/<name>/"""
    out = ITER_DIR / name
    (out / "plots").mkdir(parents=True, exist_ok=True)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    exclude_plots = exclude_plots or []

    # Plots: pattern can be string or list
    plot_patterns = [plot_pattern] if isinstance(plot_pattern, str) else plot_pattern
    plots = []
    seen = set()
    for pat in plot_patterns:
        for f in sorted((OUTPUT_DIR / "plots").glob(pat)):
            if f.name in seen or any(f.name.startswith(ex) for ex in exclude_plots):
                continue
            shutil.copy(f, out / "plots" / f.name)
            plots.append(f.name)
            seen.add(f.name)

    # Videos
    video_patterns = [video_pattern] if isinstance(video_pattern, str) else video_pattern
    videos = []
    seen_v = set()
    for pat in video_patterns:
        for f in sorted((OUTPUT_DIR / "videos").glob(pat)):
            if f.name in seen_v:
                continue
            shutil.copy(f, out / "videos" / f.name)
            videos.append(f.name)
            seen_v.add(f.name)

    # Copy extra files
    extra_files = extra_files or []
    for ex in extra_files:
        src = OUTPUT_DIR / ex
        if src.exists():
            shutil.copy(src, out / src.name)

    # Read summary if provided
    summary_data = {}
    if summary_file:
        s = OUTPUT_DIR / "checkpoints" / summary_file
        if s.exists():
            with open(s) as f:
                summary_data = json.load(f)

    # Write iteration metadata
    meta = {
        "name": name,
        "label": label,
        "description": description,
        "plots": plots,
        "videos": videos,
        "summary": summary_data,
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Built {name}: {len(plots)} plots, {len(videos)} videos")
    return name


def main():
    VERCEL_DIR.mkdir(exist_ok=True)
    ITER_DIR.mkdir(exist_ok=True)

    # ===== Training Data =====
    td_dir = ITER_DIR / "training_data"
    (td_dir / "plots").mkdir(parents=True, exist_ok=True)
    (td_dir / "videos").mkdir(parents=True, exist_ok=True)

    # Copy training data plots (non wm_, non ppo_)
    td_plots = []
    for f in sorted((OUTPUT_DIR / "plots").glob("*.png")):
        if not f.name.startswith(("wm_", "ppo_", "iter_")):
            shutil.copy(f, td_dir / "plots" / f.name)
            td_plots.append(f.name)

    td_videos = []
    for f in sorted((OUTPUT_DIR / "videos").glob("collect_*.gif")):
        shutil.copy(f, td_dir / "videos" / f.name)
        td_videos.append(f.name)

    td_meta_src = OUTPUT_DIR / "data" / "metadata.json"
    td_summary = {}
    if td_meta_src.exists():
        with open(td_meta_src) as f:
            td_summary = json.load(f)

    with open(td_dir / "metadata.json", "w") as f:
        json.dump({
            "name": "training_data",
            "label": "Training Data",
            "description": "Programmatically collected driving data with checkpoint-based reward.",
            "plots": td_plots,
            "videos": td_videos,
            "summary": td_summary,
        }, f, indent=2)

    print(f"  Built training_data: {len(td_plots)} plots, {len(td_videos)} videos")

    # ===== World Model =====
    build_iteration(
        "world_model",
        "World Model (VAE v4)",
        "Position-aware VAE world model trained on 240k transitions. 14.9M params.",
        "wm_*.png",
        "wm_*.gif",
        summary_file="architecture.json",
    )

    # ===== Iteration 1: PPO in Dream =====
    build_iteration(
        "iter1_ppo_dream",
        "Iter 1: PPO in Dream",
        "Latent PPO trained 500k timesteps in dream env. Dream reward +10.5 but real-env -482 (reward hacking - policy gamed the world model's reward head, doesn't transfer).",
        "ppo_*.png",
        "ppo_*.gif",
        summary_file="ppo_summary.json",
    )

    # ===== Iteration 2: Behavior Cloning =====
    build_iteration(
        "iter2_behavior_cloning",
        "Iter 2: Behavior Cloning",
        "Supervised CNN policy mapping image to expert action. NO reward function involved - learns directly from 240k expert demonstrations. Real-env: +220 reward, 5 laps completed!",
        "bc_[!v]*.png",
        "bc_real*.gif",
        summary_file="bc_summary.json",
    )

    # ===== Iteration 3: BC v2 (expert-only, longer training) =====
    build_iteration(
        "iter3_bc_expert_only",
        "Iter 3: BC on expert-only data",
        "Same BC architecture but trained 100 epochs on FILTERED data (only episodes with cum_reward > 200). Val MSE 12x better. Real-env: +222 reward, 8 LAPS completed (1 per episode in 600 steps).",
        "bcv2_*.png",
        "bcv2_real*.gif",
        summary_file="bc_v2_summary.json",
        exclude_plots=["bcv2_long"],
    )

    # ===== Iteration 4: BC v2 long evaluation (multiple laps) =====
    build_iteration(
        "iter4_bc_multi_lap",
        "Iter 4: BC Multi-Lap (2000 steps)",
        "Same BC v2 policy evaluated for LONG episodes (2000 steps each). Result: 4 FULL LAPS per episode, every episode. Total 20 laps across 5 episodes. Reward +770 per episode. The policy successfully drives around the track repeatedly.",
        "bcv2_long_*.png",
        "bcv2_long_*.gif",
        summary_file="bcv2_long_summary.json",
    )

    # ===== Iteration 5: BC v3 with speed augmentation =====
    build_iteration(
        "iter5_bc_speed_boost",
        "Iter 5: BC + Speed Augmentation",
        "BC trained with vx scaled 1.4x in expert demonstrations. The policy drives FASTER and completes MORE laps. Result: 30 LAPS across 5 episodes = 6 laps each! Reward +1124 per episode.",
        "bcv3_*.png",
        "bcv3_*.gif",
        summary_file="bc_v3_summary.json",
    )

    # ===== Iteration 6: BC v4 max speed =====
    build_iteration(
        "iter6_bc_max_speed",
        "Iter 6: BC + Max Speed (vx=MAX, omega 1.5x)",
        "BC trained with vx ALWAYS set to MAX_VX during expert demos, plus omega boost 1.5x for tighter cornering. The policy drives at TOP SPEED. Result: 40 LAPS across 5 episodes = 8 LAPS EACH! Reward +1522 per episode. Best result so far.",
        "bcv4_*.png",
        "bcv4_*.gif",
        summary_file="bc_v4_summary.json",
    )

    # ===== Iteration 7: BC v5 adaptive speed =====
    build_iteration(
        "iter7_bc_adaptive_speed",
        "Iter 7: BC + Adaptive Speed",
        "BC with adaptive speed (slow at corners, fast on straights) and omega boost 1.7x. Result: 35 LAPS across 5 episodes = 7 LAPS EACH. Reward +1432 per episode. Slightly worse than iter 6 (val MSE shows overfitting).",
        "bcv5_*.png",
        "bcv5_*.gif",
        summary_file="bc_v5_summary.json",
    )

    # ===== Iteration 8: BC v6 bigger net + early stopping =====
    build_iteration(
        "iter8_bc_bigger_net",
        "Iter 8: BC Bigger Net + Early Stopping",
        "Larger CNN (1.4M params, 4 conv layers, dropout 0.1) trained with weight decay and early stopping (stopped at epoch 45). Same vx=MAX + omega 1.5x as v4. Result: 40 LAPS, +1528 reward.",
        "bcv6_*.png",
        "bcv6_*.gif",
        summary_file="bc_v6_summary.json",
    )

    # ===== Iteration 9: World Model + PPO with position-based reward =====
    build_iteration(
        "iter9_wm_pos_reward",
        "Iter 9: WM + PPO (position-based reward)",
        "PPO in dream env, but reward computed analytically from world model's POSITION HEAD outputs (not the gameable reward head). Still failed: -230 reward, 0 laps. The position head is not accurate enough to provide a clean reward signal in dream rollouts.",
        "iter9_*.png",
        "iter9_*.gif",
        summary_file="iter9_summary.json",
    )

    # ===== Iteration 10: LATENT BC (uses world model encoder) =====
    build_iteration(
        "iter10_latent_bc",
        "Iter 10: Latent BC (USES world model!)",
        "Behavior cloning in WORLD MODEL LATENT SPACE: image -> world_model.encoder -> z[256] -> MLP -> action. The world model's frozen encoder provides the visual representation. Result: +1504 reward, 39 LAPS in 5 episodes (~8 each). FIRST working world-model + policy combination!",
        "iter10_*.png",
        "iter10_*.gif",
        summary_file="iter10_summary.json",
    )

    # ===== Iteration 11: BC-init PPO fine-tune (failed) =====
    build_iteration(
        "iter11_bc_ppo_finetune",
        "Iter 11: PPO fine-tune from forward-bias (failed)",
        "PPO MlpPolicy initialized with forward-driving bias, fine-tuned 200k steps in dream env using world model reward head. Result: -2044 reward, 0 laps. PPO immediately gamed the reward head despite the warm-start. Confirms reward head cannot reliably guide PPO.",
        "iter11_*.png",
        "iter11_*.gif",
        summary_file="iter11_summary.json",
    )

    # ===== Iteration 12: Lookahead BC (encoder + transition + position) =====
    build_iteration(
        "iter12_lookahead_bc",
        "Iter 12: Lookahead BC (encoder + transition + position)",
        "BC policy that sees current z + 5-step transition lookahead + predicted position. Uses MORE of the world model. Result: +1076 reward, 32 LAPS. Slightly worse than iter 10 - lookahead adds noise.",
        "iter12_*.png",
        "iter12_*.gif",
        summary_file="iter12_summary.json",
    )

    # ===== Iteration 13: Position-only BC =====
    build_iteration(
        "iter13_position_only",
        "Iter 13: Position-Only BC (failed)",
        "Tiny MLP using ONLY world model's predicted (x, z, heading) as input. Result: -1888 reward, 0 laps. Position alone (especially heading with MAE 3.3 rad) is not enough information.",
        "iter13_*.png",
        "iter13_*.gif",
        summary_file="iter13_summary.json",
    )

    # ===== Iteration 14: Z + Position (best so far) =====
    build_iteration(
        "iter14_z_plus_pos",
        "Iter 14: Z + Position BC (BEST! 40 laps)",
        "Latent BC with z (256) + predicted position (3) concatenated as input. Uses world model encoder + position head. Result: +1524 reward, 40 LAPS in 5 episodes (~8 each). The combination of z and position outperforms either alone.",
        "iter14_*.png",
        "iter14_*.gif",
        summary_file="iter14_summary.json",
    )

    # ===== Iteration 15: MPC planning with world model =====
    build_iteration(
        "iter15_mpc",
        "Iter 15: MPC (planning with world model)",
        "PURE PLANNING with the world model: at each step, sample 64 candidate action sequences (length 8) from BC prior, roll out in world model, pick the best one (using reward HEAD predictions). Result: +924 reward, 29 LAPS in 5 episodes. Worse than BC because reward head gives noisy planning signal.",
        "iter15_*.png",
        "iter15_*.gif",
        summary_file="iter15_summary.json",
    )

    # ===== Iteration 16: MPC with position-based reward =====
    build_iteration(
        "iter16_mpc_pos_reward",
        "Iter 16: MPC + Position-Based Reward",
        "Same MPC as iter 15 but reward computed analytically from POSITION HEAD outputs (forward progress + on-tape staying). Uses encoder + transition + position head for planning. Result: +1164 reward, 31 LAPS in 5 episodes (~6 each). Better than iter 15 but still worse than plain BC (iter 14: 40 laps).",
        "iter16_*.png",
        "iter16_*.gif",
        summary_file="iter16_summary.json",
    )

    # ===== Master index =====
    iterations = []
    for d in sorted(ITER_DIR.iterdir()):
        if d.is_dir() and (d / "metadata.json").exists():
            with open(d / "metadata.json") as f:
                m = json.load(f)
            iterations.append({
                "name": m["name"],
                "label": m["label"],
                "description": m["description"],
                "n_plots": len(m["plots"]),
                "n_videos": len(m["videos"]),
            })

    with open(VERCEL_DIR / "index.json", "w") as f:
        json.dump({"iterations": iterations}, f, indent=2)

    print(f"\nBuilt {len(iterations)} iterations to {VERCEL_DIR}")


if __name__ == "__main__":
    main()
