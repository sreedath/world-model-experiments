"""
FastAPI server for World Model v4 with tabbed UI.
Tabs: Training Data (first), Inference, World Model, Policy, PPO Training.
Currently only Training Data is populated.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from config import DATA_DIR, VIDEO_DIR, PLOT_DIR, OUTPUT_DIR, ensure_dirs

app = FastAPI(title="World Model v4 Demo")

SCRIPT_DIR = Path(__file__).parent


@app.get("/")
async def root():
    return FileResponse(SCRIPT_DIR / "index.html")


@app.get("/style.css")
async def style():
    return FileResponse(SCRIPT_DIR / "style.css")


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/training-data/metadata")
async def training_metadata():
    path = os.path.join(DATA_DIR, "metadata.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"error": "No training data collected yet. Run collect_data.py first."}


@app.get("/api/training-data/videos")
async def list_training_videos():
    ensure_dirs()
    videos = []
    if os.path.exists(VIDEO_DIR):
        for f in sorted(os.listdir(VIDEO_DIR)):
            if f.endswith((".gif", ".mp4")):
                videos.append({
                    "name": f,
                    "size_kb": round(os.path.getsize(os.path.join(VIDEO_DIR, f)) / 1024, 1),
                    "url": f"/api/training-data/videos/{f}",
                })
    return {"videos": videos}


@app.get("/api/training-data/videos/{name}")
async def get_video(name: str):
    path = os.path.join(VIDEO_DIR, name)
    if os.path.exists(path):
        media_type = "image/gif" if name.endswith(".gif") else "video/mp4"
        return FileResponse(path, media_type=media_type)
    return JSONResponse({"error": "not found"}, status_code=404)


@app.get("/api/training-data/plots")
async def list_training_plots():
    ensure_dirs()
    plots = []
    if os.path.exists(PLOT_DIR):
        for f in sorted(os.listdir(PLOT_DIR)):
            if f.endswith(".png"):
                plots.append({
                    "name": f,
                    "url": f"/api/training-data/plots/{f}",
                })
    return {"plots": plots}


@app.get("/api/training-data/plots/{name}")
async def get_plot(name: str):
    path = os.path.join(PLOT_DIR, name)
    if os.path.exists(path):
        return FileResponse(path, media_type="image/png")
    return JSONResponse({"error": "not found"}, status_code=404)


# --- World Model endpoints ---

@app.get("/api/world-model/architecture")
async def world_model_architecture():
    path = os.path.join(os.path.dirname(__file__), "outputs", "checkpoints", "architecture.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"error": "No world model trained yet."}


@app.get("/api/world-model/training-history")
async def world_model_training_history():
    path = os.path.join(os.path.dirname(__file__), "outputs", "checkpoints", "training_history.json")
    if os.path.exists(path):
        with open(path) as f:
            history = json.load(f)
        return {"n_epochs": len(history), "final": history[-1] if history else None}
    return {"error": "No training history available."}


@app.get("/api/world-model/visualizations")
async def world_model_viz():
    """List all world model viz images/GIFs."""
    ensure_dirs()
    viz = {"plots": [], "videos": []}
    if os.path.exists(PLOT_DIR):
        for f in sorted(os.listdir(PLOT_DIR)):
            if f.startswith("wm_") and f.endswith(".png"):
                viz["plots"].append({"name": f, "url": f"/api/training-data/plots/{f}"})
    if os.path.exists(VIDEO_DIR):
        for f in sorted(os.listdir(VIDEO_DIR)):
            if f.startswith("wm_") and f.endswith(".gif"):
                viz["videos"].append({"name": f, "url": f"/api/training-data/videos/{f}"})
    return viz


# --- Policy endpoints ---

@app.get("/api/policy/summary")
async def policy_summary():
    path = os.path.join(os.path.dirname(__file__), "outputs", "checkpoints", "ppo_summary.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"error": "No policy trained yet."}


@app.get("/api/policy/visualizations")
async def policy_viz():
    """List all policy viz images/GIFs."""
    ensure_dirs()
    viz = {"plots": [], "videos": []}
    if os.path.exists(PLOT_DIR):
        for f in sorted(os.listdir(PLOT_DIR)):
            if f.startswith("ppo_") and f.endswith(".png"):
                viz["plots"].append({"name": f, "url": f"/api/training-data/plots/{f}"})
    if os.path.exists(VIDEO_DIR):
        for f in sorted(os.listdir(VIDEO_DIR)):
            if f.startswith("ppo_") and f.endswith(".gif"):
                viz["videos"].append({"name": f, "url": f"/api/training-data/videos/{f}"})
    return viz


if __name__ == "__main__":
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=4568)
    p.add_argument("--host", type=str, default="0.0.0.0")
    args = p.parse_args()
    print(f"Starting v4 demo server on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
