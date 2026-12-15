"""Local inference service. Run from the repository root with uvicorn api.main:app."""

import io
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import librosa
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import SAMPLE_RATE, TARGET_LEN, extract_melspectrogram, extract_mfcc
from model_cnn import load_checkpoint
from utils import load_config

LIMIT = 15 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    app.state.key = os.getenv("VDD_API_KEY")
    if not app.state.key or not app.state.key.isascii():
        raise RuntimeError(
            "Set VDD_API_KEY to a private ASCII value before starting the demo"
        )
    kind = os.getenv("MODEL_TYPE", "cnn")
    if kind not in ("rf", "cnn"):
        raise ValueError("MODEL_TYPE must be rf or cnn")
    config = load_config(os.getenv("VDD_CONFIG", str(ROOT / "config.yaml")))["audio"]
    model = None
    if kind == "cnn":
        path = Path(os.getenv("CNN_MODEL_PATH", "models/cnn_model2.pt"))
        if path.is_file():
            model, meta = load_checkpoint(path)
            config = meta.get("audio_cfg", config)
    else:
        path = Path(os.getenv("RF_MODEL_PATH", "models/baseline_rf.joblib"))
        if path.is_file():
            model = joblib.load(path)
            if (
                list(model.classes_) != [0, 1]
                or model.n_features_in_ != config["n_mfcc"]
            ):
                raise ValueError("RF labels or MFCC dimensions do not match")
    app.state.kind, app.state.model, app.state.config = kind, model, config
    yield
    app.state.model = None


app = FastAPI(title="Voice classification lab", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(ROOT / "demo/index.html")


@app.get("/health")
def health():
    return {
        "status": "ok" if app.state.model is not None else "model_not_loaded",
        "model_type": app.state.kind,
    }


def decode(data):
    with sf.SoundFile(io.BytesIO(data)) as clip:
        if (
            clip.format not in ("WAV", "FLAC")
            or clip.channels > 2
            or not 8000 <= clip.samplerate <= 96000
        ):
            raise ValueError("Unsupported format")
        samples = clip.read(clip.samplerate * 3, dtype="float32", always_2d=True).mean(
            axis=1
        )
        if samples.size == 0 or not np.isfinite(samples).all():
            raise ValueError("Invalid signal")
        samples = librosa.resample(
            samples, orig_sr=clip.samplerate, target_sr=SAMPLE_RATE
        )
    return librosa.util.fix_length(samples, size=TARGET_LEN)


@app.post("/analyze")
def analyze(file: UploadFile, x_api_key: str = Header(default="")):
    if not x_api_key.isascii() or not secrets.compare_digest(x_api_key, app.state.key):
        raise HTTPException(401, "Check your local API key.")
    if app.state.model is None:
        raise HTTPException(
            503, "Train or select a checkpoint and restart the local server."
        )
    data = file.file.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise HTTPException(413, "Maximum clip size is 15 MiB.")
    start = time.perf_counter()
    try:
        audio = decode(data)
    except (ValueError, RuntimeError, OSError):
        raise HTTPException(
            400, "Select a valid mono or stereo WAV or FLAC file (8–96 kHz)."
        )
    cfg = app.state.config
    if app.state.kind == "rf":
        features = extract_mfcc(audio, n_mfcc=cfg["n_mfcc"])
        score = float(app.state.model.predict_proba(features[None, :])[0, 1])
    else:
        mel = extract_melspectrogram(
            audio, n_mels=cfg["n_mels"], fixed_frames=cfg["mel_time_frames"]
        )
        with torch.inference_mode():
            logits = app.state.model(torch.tensor(mel, dtype=torch.float32)[None, None])
            score = float(torch.softmax(logits, dim=1)[0, 1])
    return {
        "label": "FAKE" if score >= 0.5 else "REAL",
        "fake_score": score,
        "model_type": app.state.kind,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
    }
