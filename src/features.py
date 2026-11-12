"""
features.py
------------
Everything related to turning a raw audio file into numbers a model
can learn from: loading, standardizing length, MFCCs, mel-spectrograms.

This is Step 5 of the build guide, pulled into a reusable module so
every script (baseline trainer, CNN trainer, evaluator, API) uses the
exact same preprocessing - which is critical, because if training and
inference preprocess audio differently, the model's predictions become
meaningless.
"""
import io
import os
import hashlib
import subprocess
import tempfile

import numpy as np
import librosa


# ---- defaults (overridable via load_config in utils.py) --------------
SAMPLE_RATE = 16000
CLIP_SECONDS = 3
TARGET_LEN = SAMPLE_RATE * CLIP_SECONDS
N_MFCC = 20
N_MELS = 128
MEL_TIME_FRAMES = 130  # fixed width so every spectrogram is the same shape


def _load_audio(path_or_bytes, sr=SAMPLE_RATE):
    """Load audio using librosa first, then fall back to FFmpeg."""

    try:
        if isinstance(path_or_bytes, (bytes, bytearray)):
            audio, _ = librosa.load(
                io.BytesIO(path_or_bytes),
                sr=sr,
                mono=True
            )
        else:
            audio, _ = librosa.load(
                path_or_bytes,
                sr=sr,
                mono=True
            )

        return audio

    except Exception:
        pass

    # FFmpeg fallback
    if isinstance(path_or_bytes, (bytes, bytearray)):
        input_data = bytes(path_or_bytes)
        input_path = None
    else:
        input_data = None
        input_path = str(path_or_bytes)

    if input_path is None:
        command = [
            "ffmpeg",
            "-v", "error",
            "-i", "pipe:0",
            "-f", "f32le",
            "-ac", "1",
            "-ar", str(sr),
            "pipe:1",
        ]
    else:
        command = [
            "ffmpeg",
            "-v", "error",
            "-i", input_path,
            "-f", "f32le",
            "-ac", "1",
            "-ar", str(sr),
            "pipe:1",
        ]

    result = subprocess.run(
        command,
        input=input_data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )

    audio = np.frombuffer(result.stdout, dtype=np.float32)

    return audio


def load_and_standardize(path_or_bytes, sr=SAMPLE_RATE, target_len=TARGET_LEN):
    """Load an audio file (path or raw bytes), resample, and force it to
    a fixed length by trimming or zero-padding."""

    audio = _load_audio(path_or_bytes, sr=sr)

    if len(audio) > target_len:
        audio = audio[:target_len]
    else:
        audio = np.pad(audio, (0, target_len - len(audio)))

    return audio


def extract_mfcc(audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC):
    """Collapse a clip into a fixed-size vector of n_mfcc numbers by
    averaging the MFCCs over time. Used by the baseline RandomForest."""
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfccs, axis=1)  # shape: (n_mfcc,)


def extract_melspectrogram(audio, sr=SAMPLE_RATE, n_mels=N_MELS,
                            fixed_frames=MEL_TIME_FRAMES):
    """Return a fixed-size (n_mels, fixed_frames) log-mel-spectrogram
    "image" used by the CNN."""
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # pad or crop the time axis so every example has identical shape
    t = mel_db.shape[1]
    if t < fixed_frames:
        mel_db = np.pad(
            mel_db,
            ((0, 0), (0, fixed_frames - t)),
            mode="constant",
            constant_values=mel_db.min()
        )
    else:
        mel_db = mel_db[:, :fixed_frames]

    return mel_db  # shape: (n_mels, fixed_frames)


def _cache_key(path):
    """Stable short hash of a file path, used to name cached feature files."""
    return hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:16]


def cached_extract(path, feature_type, cache_dir=None, **kwargs):
    """Extract a feature (mfcc or mel) for a file, caching the result to
    disk as .npy so repeated runs (e.g. across experiments) don't have
    to re-decode and re-transform audio every time. Safe to skip by
    passing cache_dir=None."""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(
            cache_dir,
            f"{feature_type}_{_cache_key(path)}.npy"
        )

        if os.path.exists(cache_path):
            return np.load(cache_path)

    audio = load_and_standardize(
        path,
        **{
            k: v
            for k, v in kwargs.items()
            if k in ("sr", "target_len")
        }
    )

    if feature_type == "mfcc":
        feat = extract_mfcc(
            audio,
            **{
                k: v
                for k, v in kwargs.items()
                if k in ("sr", "n_mfcc")
            }
        )

    elif feature_type == "mel":
        feat = extract_melspectrogram(
            audio,
            **{
                k: v
                for k, v in kwargs.items()
                if k in ("sr", "n_mels", "fixed_frames")
            }
        )

    else:
        raise ValueError(f"Unknown feature_type: {feature_type}")

    if cache_dir:
        np.save(cache_path, feat)

    return feat