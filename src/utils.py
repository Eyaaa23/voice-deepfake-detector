"""
utils.py
--------
Small shared helpers: loading config.yaml, resolving dataset paths,
and consistent logging so every script prints in the same style.
"""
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
        return yaml.safe_load(f)


def resolve(root, *parts):
    """Join a dataset root with sub-paths from config.yaml, OS-agnostic."""
    return os.path.normpath(os.path.join(root, *parts))


def log(msg):
    print(f"[voice-deepfake-detector] {msg}", flush=True)


def die(msg):
    log(f"ERROR: {msg}")
    sys.exit(1)
