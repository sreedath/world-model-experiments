# Running on RunPod (step by step)

Total time: ~2.5 hours to reproduce every experiment from scratch. Total cost: ~$1 on an RTX 4090.

You do not need to own a GPU. RunPod rents hourly. Any pod with an NVIDIA GPU will work, but the numbers below assume RTX 4090.

## 1. Create an account

Sign up at [runpod.io](https://www.runpod.io/). Add $10 of credits (enough for 20+ hours of RTX 4090 time).

## 2. Launch a pod

1. Click **Deploy** → **GPU Pods**.
2. Pick **RTX 4090** (the cheapest 24 GB card; ~$0.40/hr).
3. Pod template: **PyTorch 2.1 or later**. The official `runpod/pytorch:2.1.1-py3.10-cuda12.1.1-devel-ubuntu22.04` template works out of the box.
4. Set **Container Disk** to 50 GB (you will generate ~10 GB of training data + a few GB of checkpoints).
5. Set **Volume** to 20 GB persistent if you want the outputs to survive pod restarts.
6. **Expose TCP port** 4569 if you want to run the live-inference demo. Expose HTTP port 7860 if you want Jupyter or a Gradio UI.
7. Click **Deploy**.

After 30 seconds the pod shows a green "Running" badge. Click **Connect → SSH over exposed TCP** to get the ssh command, or use RunPod's web terminal.

## 3. Inside the pod — first time setup

```bash
# Clone the repo
git clone https://github.com/sreedath/world-model-experiments.git
cd world-model-experiments

# Install Python deps (pytorch is already installed on the pytorch template)
pip install -r requirements.txt

# Install EGL dev libraries for headless OpenGL
apt update && apt install -y libegl1 libgl1-mesa-dri libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev

# Quick sanity check — the headless renderer should create a context without error
python -c "import moderngl; ctx = moderngl.create_standalone_context(backend='egl'); print('EGL ok, GPU:', ctx.info['GL_RENDERER'])"
```

Expected output on the sanity check: `EGL ok, GPU: NVIDIA GeForce RTX 4090/PCIe/SSE2` or similar.

If that fails with `Cannot open shared object file libEGL.so.1`, install the NVIDIA EGL wrapper: `apt install -y libglvnd-dev libegl1-mesa`.

## 4. End-to-end replication

Open `tmux` so long-running commands survive ssh disconnects:

```bash
tmux new -s train
```

Inside the tmux session:

```bash
# Step 1 — Collect training data (headless, no driver needed). ~15 min.
python collect_data.py

# Step 2 — Train the VAE world model. ~45 min on RTX 4090.
python train_world_model.py

# Step 3 — Reproduce the best policy (iter 14 z+pos BC). ~1 min.
python iter14_z_plus_pos_bc.py

# Step 4 — Evaluate. ~2 min.
python eval_iter14.py

# Inspect the result
cat outputs/checkpoints/iter14_summary.json
```

Detach from tmux with `Ctrl-b d`. Reattach with `tmux attach -t train`.

### Running the other 16 experiments

All training scripts are independent and read `outputs/data/training_data.npz` + `outputs/checkpoints/world_model_best.pt`. Run any of them:

```bash
# Raw-pixel BC variants (iters 2, 3, 5, 6, 7, 8) — these do NOT need the world model
python train_bc.py           # iter 2
python train_bc_v2.py        # iter 3
python train_bc_v3.py        # iter 5
python train_bc_v4.py        # iter 6
python train_bc_v5.py        # iter 7
python train_bc_v6.py        # iter 8

# PPO in dream environment (needs world model)
python train_policy.py              # iter 4
python iter9_pos_reward_dream.py    # iter 9
python iter11_bc_ppo.py             # iter 11

# Latent BC family (needs world model)
python iter10_latent_bc.py          # iter 10
python iter12_lookahead_bc.py       # iter 12
python iter13_pos_only_bc.py        # iter 13
python iter14_z_plus_pos_bc.py      # iter 14 (best)
python iter17_more_data_bc.py       # iter 17

# MPC (no training — just evaluation with planning)
python iter15_mpc.py                # iter 15
python iter16_mpc_pos.py            # iter 16
```

Each writes its `iter<N>_summary.json` into `outputs/checkpoints/` with the real-sim evaluation reward and lap count.

## 5. Optional — run the live-inference demo

After you have at least one trained policy:

```bash
python inference_server.py --port 4569
```

Now point your **local browser** at your pod's exposed IP:

```
http://<pod-ip>:<exposed-tcp-port>/
```

You can find both values on the RunPod pod page under **Connect → Connect to HTTP Service**. Port 4569 must have been exposed when you launched the pod. Pick a policy from the dropdown, click **Connect**, and watch it drive.

## 6. Downloading your results

When you are done, download everything to your laptop:

```bash
# From your laptop, NOT inside the pod
scp -P <ssh-port> -r root@<pod-ip>:/root/world-model-experiments/outputs ./my-results
```

Or push your checkpoint changes to a fork.

## 7. Stopping the pod (critical — otherwise you keep paying)

RunPod charges per minute the pod is running. When finished:

- **Stop** the pod from the web UI → stops billing for the GPU, keeps the volume (data stays on disk; pays ~$0.02/hour for storage).
- **Terminate** the pod → frees everything including the volume. Only do this if you have already `scp`'d your results out.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `moderngl` fails with "Cannot open shared object file libEGL.so.1" | `apt install -y libegl1 libglvnd-dev libegl1-mesa` |
| `CUDA out of memory` during world model training | Reduce batch size in `config.py`: `BATCH_SIZE = 128` (from 256) |
| `stable-baselines3` complains about Gym vs Gymnasium | `pip install gymnasium "stable-baselines3>=2.3"` (already in `requirements.txt`) |
| SSH "connection refused" | Pod was stopped. Restart it from the RunPod web UI. |
| Pod exposed port doesn't work | Make sure the port was exposed **before** `deploy`. You cannot add new exposed ports to a running pod. |
| `iter17` does not finish / no summary | Known — it requires re-collection of 600 episodes which takes longer. Skip this one unless you want to investigate the "more data" hypothesis. |
| Training data file is huge (8 GB) | Expected. It's 240K 128×128×3 uint8 images. If disk space is tight, collect fewer episodes by editing `N_COLLECT_EPISODES` in `config.py` (but then results will not match). |

## Reference pod settings that are known to work

- **GPU**: RTX 4090 / A5000 / A100 / H100 — all tested
- **Template**: `runpod/pytorch:2.1.1-py3.10-cuda12.1.1-devel-ubuntu22.04`
- **Container disk**: 50 GB
- **Volume**: 20 GB
- **Python**: 3.10
- **CUDA**: 12.1
- **Exposed ports**: 22/tcp (ssh, auto), 4569/tcp (live inference, optional)
