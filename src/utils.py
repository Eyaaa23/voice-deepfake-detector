"""Configuration and path helpers."""

import os
import sys

import yaml


def load_config(path="config.yaml"):
    if not os.path.exists(path):
        # allow scripts run from src/ or api/ to still find the root config
        candidate = os.path.join(os.path.dirname(__file__), "..", path)
        if os.path.exists(candidate):
            path = candidate
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg["audio"]["clip_seconds"] != 3 or cfg["audio"]["sample_rate"] != 16000:
        raise ValueError("The models use three seconds at 16 kHz")
    return cfg


def resolve(root, *parts):
    """Join a dataset root with sub-paths from config.yaml, OS-agnostic."""
    return os.path.normpath(os.path.join(root, *parts))


def log(msg):
    print(f"[voice-deepfake-detector] {msg}", flush=True)


def die(msg):
    log(f"ERROR: {msg}")
    sys.exit(1)


def validate_manifest(df):
    """Reject invalid labels and file overlap before selecting a split."""
    if df.empty or not df["label"].isin([0, 1]).all():
        raise ValueError("Manifest requires binary labels and at least one clip")
    if not df["split"].isin(["train", "val", "test"]).all():
        raise ValueError("Invalid split")
    paths = df["filepath"].map(os.path.realpath)
    if paths.duplicated().any():
        raise ValueError("Duplicate clip path in manifest")
