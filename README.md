# World Model Experiments

All code, checkpoints, and results from Session 4 of the VLA for Autonomous Driving bootcamp. Seventeen experiments training a neural network to drive a simulated TurboPi car around a square track, comparing four different approaches: raw-pixel behavior cloning, PPO inside a learned world model, latent-space behavior cloning, and model predictive control.

The best policy (iter 14) completes **40 laps across 5 evaluation episodes** using only a behavior-cloning MLP on top of the world model's latent + position features. See [EXPERIMENTS.md](EXPERIMENTS.md) for the full per-iteration walkthrough with the reasoning behind each change.

## What's in this repo

| Path | Contents |
|------|----------|
| `*.py` (repo root) | All training, evaluation, and inference code (~40 Python files) |
| [`outputs/checkpoints/`](outputs/checkpoints/) | 14 pre-trained model checkpoints + per-iteration JSON summaries (~90 MB) |
| [`outputs/data/metadata.json`](outputs/data/metadata.json) | Reference dataset statistics for verifying your regeneration |
| [`outputs/plots/`](outputs/plots/) | Reference plots from the training runs |
| [`website/`](website/) | Three.js browser sim + FastAPI inference server for watching the policies drive live |
| [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb) | Free-tier Colab notebook — clone, install, train, evaluate |
| [`RUNPOD.md`](RUNPOD.md) | Full RunPod walkthrough (pod template, line-by-line commands, troubleshooting) |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Detailed per-iteration explainer |
| [`HEADLESS_DATA.md`](HEADLESS_DATA.md) | How to regenerate the training data headlessly |

## Quickstart (local or any GPU machine)

```bash
git clone https://github.com/sreedath/world-model-experiments.git
cd world-model-experiments
pip install -r requirements.txt

# 1. Generate the training data headlessly (no human driver needed). ~20 min on any GPU.
python collect_data.py

# 2. Train the world model (~30-60 min on RTX 4090).
python train_world_model.py

# 3. Reproduce the best policy (iter 14). ~1 min.
python iter14_z_plus_pos_bc.py

# 4. Evaluate on the real sim. ~2 min.
python eval_iter14.py

# 5. (Optional) Watch it drive live in your browser.
python inference_server.py --port 4569
# open http://localhost:4569/
```

Or, since we ship the trained checkpoints, you can skip steps 1–3 and jump straight to evaluation or the live demo.

## The key teaching point: training data is collected **headlessly**, not by driving

One of the recurring confusions when people see a project like this is "I have to drive the car myself for hours to collect demos." **You do not.** All 240,000 transitions that trained every policy in this repo come from a scripted 15-line heuristic controller running inside an off-screen OpenGL renderer. No display, no keyboard, no human. Run [`collect_data.py`](collect_data.py), come back in 20 minutes, the dataset is on disk.

The pieces that make this work:

- [`controllers.py`](controllers.py) — the "expert" is a simple feedback controller that looks ahead on the track and corrects its heading. Deterministic given a seed.
- [`environment.py`](environment.py) — the simulator uses `moderngl` with an EGL standalone context, which creates a GPU framebuffer with no window and no X server. Works identically on a laptop, RunPod pod, or Colab VM.
- [`collect_data.py`](collect_data.py) — loops 200 episodes × 1200 steps, mixing 55% expert / 25% noisy expert / 20% random behavior so the world model also sees off-track states.

See [`HEADLESS_DATA.md`](HEADLESS_DATA.md) for the detailed regeneration walkthrough.

## What each of the 17 experiments did

The table below is the one-line-per-experiment view. For the in-depth version with reasoning, failure modes, and code pointers, read [EXPERIMENTS.md](EXPERIMENTS.md).

| # | Approach | World model used? | Reward | Laps |
|---|----------|-------------------|-------:|-----:|
| 1 | Train the VAE world model | target of training | — | — |
| 2 | BC v1 — raw-pixel CNN | no | 220 | 5 |
| 3 | BC v2 — expert-only | no | 222 | 8 |
| 4 | PPO in dream (reward head) | full WM simulator | −482 | 0 |
| 5 | BC v3 — action speed × 1.4 | no | 1124 | 30 |
| 6 | BC v4 — max v_x + ω × 1.5 | no | 1522 | 40 |
| 7 | BC v5 — adaptive corner speed | no | 1432 | 35 |
| 8 | BC v6 — bigger CNN | no | 1528 | 40 |
| 9 | PPO in dream (position-reward) | full WM simulator | −230 | 0 |
| 10 | Latent BC (z → a) | encoder only | 1504 | 39 |
| 11 | BC warm-start + PPO in dream | full WM simulator | −2044 | 0 |
| 12 | Lookahead BC (5-step transition) | encoder + transition + pos | 1077 | 32 |
| 13 | Position-only BC | encoder + position head | −1889 | 0 |
| **14** | **z + position BC (best)** | **encoder + position head** | **1524** | **40** |
| 15 | MPC (reward-head reward) | full WM at inference | 924 | 29 |
| 16 | MPC (position-head reward) | full WM at inference | 1165 | 31 |
| 17 | z + pos BC on 600 episodes | encoder + position head | — | not run |

Three headline findings:

1. **PPO-in-dream never worked** (iters 4, 9, 11 — all 0 laps). The world model's reward head was hackable, and even the analytic position reward couldn't stop transition-model drift from misleading the policy.
2. **The world model's value was representational, not generative**. Its encoder and position head fed useful features into simple BC policies (iter 10 → 39 laps, iter 14 → 40 laps), but using its transition + reward head to simulate training data always hurt.
3. **MPC was interesting but inferior.** Iter 16 was the best WM-in-the-loop method (31 laps), but still lost to iter 14's plain BC (40 laps). Planning with an imperfect model added variance without beating a well-tuned supervised policy.

## Hardware requirements

- **Minimum**: any machine with a consumer GPU (RTX 3060 / 4060 / T4) and 16 GB RAM.
- **Recommended**: RTX 4090 on RunPod (~$0.40/hour). Full replication from scratch (data → world model → all 17 iterations) runs in ~2–3 hours.
- **Free option**: Google Colab free tier (T4). Slower but works for training the world model and all BC policies. See [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb).

See [RUNPOD.md](RUNPOD.md) for step-by-step pod setup.

## Results I got

All numbers in the table above came from the evaluation scripts in [`eval_*.py`](). You can reproduce them by running any of those scripts — the checkpoints needed are already in [`checkpoints/`](checkpoints/). Raw JSON summaries are in [`results/`](results/), including the dataset metadata (200 episodes, 240K transitions, 320 total laps at collection time).

## Citation / context

This repository is the companion code for Session 4 of the **VLA for Autonomous Driving** bootcamp by Vizuara AI Labs. Instructor: Dr. Sreedath Panat, PhD (MIT).

## License

MIT.
