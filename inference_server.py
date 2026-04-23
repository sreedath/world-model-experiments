"""
Live inference server. Hosts all policies (PPO + BC v1-v6) and serves them via WebSocket.

The Three.js browser sim sends camera images, this server runs the selected
policy and returns actions in real time.
"""
from __future__ import annotations
import argparse
import asyncio
import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Paths
HERE = Path(__file__).parent
OUTPUT_DIR = HERE / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

app = FastAPI(title="Session 4 Live Inference")

DEVICE = torch.device("cpu")  # CPU is fine for inference

# ---- Lazy-loaded policies ----
_policies = {}


def load_policy(name: str):
    """Lazy-load a policy by name."""
    if name in _policies:
        return _policies[name]

    if name == "ppo":
        from stable_baselines3 import PPO
        from models import WorldModelV4
        wm = WorldModelV4().to(DEVICE)
        wm_path = CHECKPOINT_DIR / "world_model_best.pt"
        wm.load_state_dict(torch.load(wm_path, map_location=DEVICE, weights_only=True))
        wm.eval()
        ppo = PPO.load(CHECKPOINT_DIR / "ppo_policy_final", device=DEVICE)
        _policies[name] = ("ppo", ppo, wm.encoder)
        return _policies[name]

    if name in ("bc", "bc_v2", "bc_v3", "bc_v4", "bc_v5"):
        from train_bc import BCPolicy
        path_map = {
            "bc": "bc_policy.pt",
            "bc_v2": "bc_policy_v2.pt",
            "bc_v3": "bc_policy_v3.pt",
            "bc_v4": "bc_policy_v4.pt",
            "bc_v5": "bc_policy_v5.pt",
        }
        m = BCPolicy().to(DEVICE)
        m.load_state_dict(torch.load(CHECKPOINT_DIR / path_map[name], map_location=DEVICE, weights_only=True))
        m.eval()
        _policies[name] = ("bc", m, None)
        return _policies[name]

    if name == "bc_v6":
        from train_bc_v6 import BigBCPolicy
        m = BigBCPolicy().to(DEVICE)
        m.load_state_dict(torch.load(CHECKPOINT_DIR / "bc_policy_v6.pt", map_location=DEVICE, weights_only=True))
        m.eval()
        _policies[name] = ("bc", m, None)
        return _policies[name]

    if name == "iter10_latent_bc":
        from iter10_latent_bc import LatentBCPolicy
        from models import WorldModelV4
        wm = WorldModelV4().to(DEVICE)
        wm.load_state_dict(torch.load(CHECKPOINT_DIR / "world_model_best.pt", map_location=DEVICE, weights_only=True))
        wm.eval()
        m = LatentBCPolicy().to(DEVICE)
        m.load_state_dict(torch.load(CHECKPOINT_DIR / "iter10_latent_bc.pt", map_location=DEVICE, weights_only=True))
        m.eval()
        _policies[name] = ("latent_bc", m, wm)
        return _policies[name]

    if name == "iter14_zpos_bc":
        from iter14_z_plus_pos_bc import ZPosPolicy
        from models import WorldModelV4
        wm = WorldModelV4().to(DEVICE)
        wm.load_state_dict(torch.load(CHECKPOINT_DIR / "world_model_best.pt", map_location=DEVICE, weights_only=True))
        wm.eval()
        m = ZPosPolicy().to(DEVICE)
        m.load_state_dict(torch.load(CHECKPOINT_DIR / "iter14_zpos_bc.pt", map_location=DEVICE, weights_only=True))
        m.eval()
        _policies[name] = ("zpos_bc", m, wm)
        return _policies[name]

    raise ValueError(f"Unknown policy: {name}")


def predict(name: str, img_b64: str) -> dict:
    """Decode image, run policy, return action."""
    from config import MAX_VX, MAX_VY, MAX_OMEGA

    img_data = base64.b64decode(img_b64)
    img = Image.open(io.BytesIO(img_data)).convert("RGB").resize((128, 128))
    img_np = np.array(img, dtype=np.uint8)

    kind, model, encoder = load_policy(name)

    if kind == "ppo":
        img_t = torch.from_numpy(img_np.copy()).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0
        with torch.no_grad():
            _, mu, _ = encoder(img_t)
        z = mu[0].numpy()
        action, _ = model.predict(z, deterministic=True)
        return {
            "vx": float(action[0] * MAX_VX),
            "vy": float(action[1] * MAX_VY),
            "omega": float(action[2] * MAX_OMEGA),
        }
    elif kind == "latent_bc":
        # iter 10: image -> WM encoder -> z -> MLP -> action
        wm = encoder  # encoder is actually the full world model here
        img_t = torch.from_numpy(img_np.copy()).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0
        with torch.no_grad():
            _, mu, _ = wm.encoder(img_t)
            a = model(mu)[0].cpu().numpy()
        return {"vx": float(a[0]*MAX_VX), "vy": float(a[1]*MAX_VY), "omega": float(a[2]*MAX_OMEGA)}
    elif kind == "zpos_bc":
        # iter 14: image -> WM encoder -> z + WM position_head -> (x,z,h) -> MLP -> action
        wm = encoder
        img_t = torch.from_numpy(img_np.copy()).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0
        with torch.no_grad():
            _, mu, _ = wm.encoder(img_t)
            pos = wm.predict_position(mu)
            a = model(mu, pos)[0].cpu().numpy()
        return {"vx": float(a[0]*MAX_VX), "vy": float(a[1]*MAX_VY), "omega": float(a[2]*MAX_OMEGA)}
    else:  # bc (pixel-based)
        action = model.predict(img_np)
        return {"vx": float(action[0]), "vy": float(action[1]), "omega": float(action[2])}


# ---- API ----

VERCEL_LIVE_DIR = HERE / "website"


@app.get("/")
async def root():
    # Prefer the vercel-live frontend when it exists (used for local stack).
    # Falls back to the minimal live_inference.html for production Railway deploys.
    if (VERCEL_LIVE_DIR / "index.html").exists():
        return FileResponse(VERCEL_LIVE_DIR / "index.html")
    return FileResponse(HERE / "live_inference.html")


@app.get("/style.css")
async def style():
    if (VERCEL_LIVE_DIR / "style.css").exists():
        return FileResponse(VERCEL_LIVE_DIR / "style.css")
    return FileResponse(HERE / "style.css")


@app.get("/plots/{name:path}")
async def get_vercel_plot(name: str):
    """Serve plot images from vercel-live/plots/ when the local stack is used."""
    path = VERCEL_LIVE_DIR / "plots" / name
    if path.exists():
        return FileResponse(path, media_type="image/png")
    # Fall back to the original outputs/plots location.
    path2 = HERE / "outputs" / "plots" / name
    if path2.exists():
        return FileResponse(path2, media_type="image/png")
    return JSONResponse({"error": "not found"}, status_code=404)


@app.get("/api/health")
async def health():
    return {"status": "ok"}




@app.get("/api/policies")
async def list_policies():
    """List available policies."""
    available = []
    if (CHECKPOINT_DIR / "ppo_policy_final.zip").exists() and (CHECKPOINT_DIR / "world_model_best.pt").exists():
        available.append({"name": "ppo", "label": "Iter 1: PPO in Dream", "warning": "Drives off-track (reward hacking)"})
    if (CHECKPOINT_DIR / "bc_policy.pt").exists():
        available.append({"name": "bc", "label": "Iter 2: BC (basic)", "result": "5 laps in 5 eps"})
    if (CHECKPOINT_DIR / "bc_policy_v2.pt").exists():
        available.append({"name": "bc_v2", "label": "Iter 3: BC expert-only", "result": "8 laps in 8 eps"})
    if (CHECKPOINT_DIR / "bc_policy_v3.pt").exists():
        available.append({"name": "bc_v3", "label": "Iter 5: BC speed 1.4x", "result": "30 laps / 5 eps (6 each)"})
    if (CHECKPOINT_DIR / "bc_policy_v4.pt").exists():
        available.append({"name": "bc_v4", "label": "Iter 6: BC max speed", "result": "40 laps / 5 eps (8 each)"})
    if (CHECKPOINT_DIR / "bc_policy_v5.pt").exists():
        available.append({"name": "bc_v5", "label": "Iter 7: BC adaptive", "result": "35 laps / 5 eps (7 each)"})
    if (CHECKPOINT_DIR / "bc_policy_v6.pt").exists():
        available.append({"name": "bc_v6", "label": "Iter 8: BC bigger net", "result": "40 laps / 5 eps (8 each)"})
    if (CHECKPOINT_DIR / "iter10_latent_bc.pt").exists() and (CHECKPOINT_DIR / "world_model_best.pt").exists():
        available.append({"name": "iter10_latent_bc", "label": "Iter 10: Latent BC (uses WM encoder)", "result": "39 laps / 5 eps"})
    if (CHECKPOINT_DIR / "iter14_zpos_bc.pt").exists() and (CHECKPOINT_DIR / "world_model_best.pt").exists():
        available.append({"name": "iter14_zpos_bc", "label": "Iter 14: Z+Pos BC (BEST - uses WM encoder+position)", "result": "40 laps / 5 eps (8 each)"})
    return {"policies": available}


@app.websocket("/ws")
async def ws_inference(ws: WebSocket):
    """Real-time inference. Receive {policy, image}, return {vx, vy, omega}."""
    await ws.accept()
    print("Live inference client connected")
    try:
        while True:
            data = await ws.receive_json()
            policy_name = data.get("policy", "bc_v4")
            image_b64 = data.get("image", "")
            if not image_b64:
                await ws.send_json({"error": "no image"})
                continue
            try:
                action = predict(policy_name, image_b64)
                await ws.send_json(action)
            except Exception as e:
                await ws.send_json({"error": str(e)})
    except WebSocketDisconnect:
        print("Client disconnected")


if __name__ == "__main__":
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=4569)
    p.add_argument("--host", type=str, default="0.0.0.0")
    args = p.parse_args()
    print(f"Starting live inference server on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
