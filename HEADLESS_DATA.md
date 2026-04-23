# Training data

**The training data is not shipped with this repo. You regenerate it yourself — it takes about 20 minutes and runs headlessly on any GPU machine with no human input.**

That is the key teaching point. You do not have to drive the car manually to collect training data. A scripted heuristic controller does all the driving inside an off-screen OpenGL renderer, and the full 8 GB / 240,000-transition dataset is on disk by the time you come back.

## How to regenerate

```bash
cd world-model-experiments
python collect_data.py
```

The script will:

1. Launch a headless `moderngl` context (no window, no display server needed).
2. Drive 200 episodes, 1200 steps each, mixing three controller types:
   - **55% expert** — deterministic lookahead feedback controller (`controllers.py:expert_controller`).
   - **25% noisy expert** — expert + Gaussian noise on actions.
   - **20% random** — uniform random actions.
3. Save every transition as `(image_t, action_t, reward_t, image_{t+1}, position_t, episode_id)` into a single NumPy `.npz` file at `outputs/data/training_data.npz`.
4. Save per-episode GIFs and trajectory plots into `outputs/videos/` and `outputs/plots/`.

Expected output:

- `outputs/data/training_data.npz` — ~8 GB, the training set used by every experiment in this repo
- `outputs/data/metadata.json` — collection statistics (already committed in `results/metadata.json` so you can verify your regeneration matches)

## Why three controller types?

The expert never leaves the track. A world model trained only on expert episodes would never see off-track states and could not predict the consequences of bad actions — it would hallucinate the car back onto the tape. The noisy and random episodes deliberately visit failure modes so the world model learns to predict them.

Approximate per-strategy metrics on the reference dataset (see `results/metadata.json`):

| Strategy | Episodes | Mean episode reward |
|----------|---------:|--------------------:|
| expert | 110 | +448 |
| noisy | 50 | +432 |
| random | 40 | −1110 |

## How "headless" works

The simulator creates a GPU OpenGL context without any window or display using EGL:

```python
self.ctx = moderngl.create_standalone_context(backend='egl')
self.fbo = self.ctx.framebuffer(...)
# render scene to the framebuffer
raw = self.fbo.read(components=3)
img = np.frombuffer(raw, dtype=np.uint8).reshape(128, 128, 3)
```

The 128×128 RGB frame exists only in GPU memory and is copied straight into a NumPy array. **No X server, no Wayland, no monitor required.** Works identically on a laptop with a display, a headless cloud VM, a RunPod pod, or a Colab worker.

See `environment.py:HeadlessRenderer` for the implementation.

## Deterministic regeneration

`collect_data.py` sets a fixed seed (`SEED = 42` in `config.py`). With the same seed, the expert controller is deterministic and the noisy / random controllers use seeded NumPy RNGs, so regenerating on any machine should produce a byte-equivalent `.npz` as long as the `moderngl` and `numpy` versions match those in `requirements.txt`.

## Rough runtime

| Machine | Collection time |
|---------|----------------:|
| RTX 4090 (RunPod) | ~15 min |
| RTX 3090 / A100 | ~20 min |
| T4 (Colab free) | ~40 min |
| CPU only | ~3 hours (possible but not recommended) |

The bottleneck is the OpenGL renderer, not compute, so a modest GPU is plenty.
