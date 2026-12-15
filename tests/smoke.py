"""Exercise manifest creation, training, evaluation and serving on generated tones."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.main import app


def smoke(work):
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    dataset = config["datasets"]["asvspoof2019"]
    dataset["root"] = str(work)
    config["training"]["baseline"]["n_estimators"] = 5
    for j, split in enumerate(("train", "dev", "eval")):
        folder = work / dataset[split + "_audio_dir"]
        folder.mkdir(parents=True)
        protocol = work / dataset[split + "_protocol"]
        protocol.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(4):
            name = f"{split}_{i}"
            tone = 0.3 * np.sin(
                np.arange(16000) * (0.1 + i % 2 * 0.3 + i * 0.001 + j * 0.002)
            )
            clip = folder / (name + ".flac")
            sf.write(clip, tone, 16000)
            label = "spoof" if i % 2 else "bonafide"
            rows.append(f"speaker {name} - - {label}\n")
        protocol.write_text("".join(rows))
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src/run_all_experiments.py"),
            "--datasets",
            "asvspoof2019",
            "--epochs",
            "1",
        ],
        check=True,
        cwd=work,
    )
    result = pd.read_csv(work / "reports/runs/model_comparison.csv")
    assert list(result.model) == ["baseline", "model1", "model2"]
    assert all(result.n_samples == 4)
    for kind in ("rf", "cnn"):
        env = {
            "MODEL_TYPE": kind,
            "VDD_API_KEY": "local-test",
            "CNN_MODEL_PATH": str(work / "models/cnn_model2.pt"),
            "RF_MODEL_PATH": str(work / "models/baseline_rf.joblib"),
            "VDD_CONFIG": str(work / "config.yaml"),
        }
        with patch.dict(os.environ, env), TestClient(app) as client:
            response = client.post(
                "/analyze",
                headers={"X-API-Key": "local-test"},
                files={"file": ("tone.flac", clip.read_bytes())},
            )
            assert response.status_code == 200, response.text
            assert response.json()["model_type"] == kind
    print("PASS: 12 generated tones, three training runs, two API backends")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp))
