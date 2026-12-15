"""Run with python -m unittest discover -s tests -v from the project root."""

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from api.main import app, decode
from build_manifests import parse_label
from dataset_torch import SpectrogramDataset
from evaluate import full_report
from features import cached_extract, load_and_standardize
from model_cnn import DeepfakeCNN, save_checkpoint


def clip():
    buf = io.BytesIO()
    sf.write(buf, np.sin(np.arange(8000) * 0.1), 8000, format="WAV")
    return buf.getvalue()


class PipelineTests(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(parse_label("bona-fide"), 0)
        self.assertEqual(parse_label("spoof"), 1)
        with self.assertRaises(ValueError):
            parse_label("unknown")

    def test_imbalance(self):
        metrics = full_report([0] + [1] * 6, [0.5] * 7)
        self.assertAlmostEqual(metrics["accuracy"], 6 / 7)
        self.assertEqual(metrics["balanced_accuracy"], 0.5)
        self.assertEqual(metrics["predicted_fake_fraction"], 1)
        self.assertEqual(metrics["auc"], 0.5)

    def test_single_class(self):
        metrics = full_report([0], [0.1])
        self.assertIsNone(metrics["auc"])
        self.assertEqual(metrics["confusion_matrix"]["matrix"], [[1, 0], [0, 0]])

    def test_overlapping_clips(self):
        csv = io.StringIO("filepath,label,split\na.wav,0,train\n./a.wav,0,test\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            SpectrogramDataset(csv, split="train")

    def test_validation_required(self):
        csv = io.StringIO("filepath,label,split\na.wav,0,test\n")
        with self.assertRaises(ValueError):
            SpectrogramDataset(csv, split="val")

    def test_audio_parity_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.wav"
            path.write_bytes(clip())
            np.testing.assert_allclose(
                decode(clip()), load_and_standardize(str(path)), atol=1e-5
            )
            for width in (12, 20):
                self.assertEqual(
                    cached_extract(str(path), "mfcc", tmp, n_mfcc=width).shape, (width,)
                )

    def test_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            env = {
                "VDD_API_KEY": "test-only",
                "CNN_MODEL_PATH": str(path),
                "MODEL_TYPE": "cnn",
            }
            files = {"file": ("sample.wav", clip())}
            headers = {"X-API-Key": env["VDD_API_KEY"]}
            with patch.dict(os.environ, env), TestClient(app) as client:
                self.assertEqual(client.post("/analyze", files=files).status_code, 401)
                self.assertEqual(
                    client.post("/analyze", files=files, headers=headers).status_code,
                    503,
                )
            save_checkpoint(DeepfakeCNN(), path)
            with patch.dict(os.environ, env), TestClient(app) as client:
                self.assertEqual(client.get("/").status_code, 200)
                response = client.post("/analyze", files=files, headers=headers)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertTrue(0 <= response.json()["fake_score"] <= 1)
                bad = {"file": ("invalid.wav", b"invalid")}
                self.assertEqual(
                    client.post("/analyze", files=bad, headers=headers).status_code, 400
                )
