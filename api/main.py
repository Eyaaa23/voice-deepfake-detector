"""
api/main.py
-----------
Step 10 of the guide: wrap the trained model(s) in a small web API.

Run it (from the project root, with the venv active):
    uvicorn api.main:app --reload

Then open http://127.0.0.1:8000/docs for the interactive Swagger UI,
or test from PowerShell:
    curl.exe -X POST "http://127.0.0.1:8000/analyze" ^
        -H "x-api-key: dev-local-key" ^
        -F "file=@test_clip.wav"

Model choice: set MODEL_TYPE=cnn (default) or MODEL_TYPE=rf as an
environment variable to pick which trained model backs the endpoint.

Hardening included (Step 10.4):
  - simple API key header check (X-API-Key)
  - file size limit
  - basic content-type / extension check
  - no raw audio is ever written to disk or logged - processed in memory only
"""
import io
import logging
import os
import sys
import time

import joblib
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from features import load_and_standardize, extract_mfcc, extract_melspectrogram  # noqa: E402
from model_cnn import load_checkpoint  # noqa: E402

# ---------------------------------------------------------------------
# config (env vars so you never hardcode secrets in the repo)
# ---------------------------------------------------------------------
API_KEY = os.environ.get("VDD_API_KEY", "dev-local-key")  # change this for anything real
MODEL_TYPE = os.environ.get("MODEL_TYPE", "cnn")  # "cnn" or "rf"
RF_MODEL_PATH = os.environ.get("RF_MODEL_PATH", "models/baseline_rf.joblib")
CNN_MODEL_PATH = os.environ.get("CNN_MODEL_PATH", "models/cnn.pt")
MAX_FILE_BYTES = int(os.environ.get("MAX_FILE_BYTES", 15 * 1024 * 1024))  # 15 MB
SAMPLE_RATE = 16000

ALLOWED_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voice-deepfake-api")

app = FastAPI(title="Voice Deepfake / Audio Fraud Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_state = {"clf": None, "cnn": None, "device": "cuda" if torch.cuda.is_available() else "cpu"}

@app.on_event("startup")
def load_model():
    if MODEL_TYPE == "rf":
        if not os.path.exists(RF_MODEL_PATH):
            logger.warning(f"RF model not found at {RF_MODEL_PATH} - /analyze will fail until it exists")
        else:
            _state["clf"] = joblib.load(RF_MODEL_PATH)
            logger.info(f"loaded RandomForest baseline from {RF_MODEL_PATH}")
    else:
        if not os.path.exists(CNN_MODEL_PATH):
            logger.warning(f"CNN model not found at {CNN_MODEL_PATH} - /analyze will fail until it exists")
        else:
            model, _ = load_checkpoint(CNN_MODEL_PATH, device=_state["device"])
            model.to(_state["device"])
            _state["cnn"] = model
            logger.info(f"loaded CNN from {CNN_MODEL_PATH} on {_state['device']}")


def check_api_key(x_api_key: str = Header(default=None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key header")


class AnalyzeResponse(BaseModel):
    label: str
    confidence: float
    model_type: str
    latency_ms: float


@app.get("/health")
def health():
    ready = _state["clf"] is not None or _state["cnn"] is not None
    return {"status": "ok" if ready else "model_not_loaded", "model_type": MODEL_TYPE}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...), x_api_key: str = Header(default=None)):
    check_api_key(x_api_key)

    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"unsupported file type: {ext or 'unknown'}")

    audio_bytes = await file.read()
    if len(audio_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="file too large")
    if len(audio_bytes) == 0:
        raise HTTPException(status_code=400, detail="empty file")

    t0 = time.time()
    try:
        audio = load_and_standardize(audio_bytes, sr=SAMPLE_RATE)
    except Exception:
        raise HTTPException(status_code=400, detail="could not decode audio - is this a valid audio file?")

    if MODEL_TYPE == "rf":
        if _state["clf"] is None:
            raise HTTPException(status_code=503, detail="RandomForest model not loaded on server")
        feat = extract_mfcc(audio, sr=SAMPLE_RATE).reshape(1, -1)
        prob_fake = float(_state["clf"].predict_proba(feat)[0][1])
    else:
        if _state["cnn"] is None:
            raise HTTPException(status_code=503, detail="CNN model not loaded on server")
        mel = extract_melspectrogram(audio, sr=SAMPLE_RATE)
        x = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(_state["device"])
        with torch.no_grad():
            logits = _state["cnn"](x)
            prob_fake = float(torch.softmax(logits, dim=1)[0, 1].item())

    label = "FAKE" if prob_fake > 0.5 else "REAL"
    latency_ms = (time.time() - t0) * 1000

    # log only metadata - never the raw audio content (Step 10.4 / 12.3)
    logger.info(f"analyze filename={file.filename} label={label} "
                f"confidence={prob_fake:.3f} latency_ms={latency_ms:.1f}")

    return AnalyzeResponse(label=label, confidence=round(prob_fake, 3),
                            model_type=MODEL_TYPE, latency_ms=round(latency_ms, 1))
