"""Evaluate a fixed checkpoint and export metrics and a confusion matrix."""

import argparse
import json
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

from utils import validate_manifest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset_torch import SpectrogramDataset
from features import cached_extract
from model_cnn import load_checkpoint
from utils import load_config, log


def equal_error_rate(y_true, y_scores):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2)


def get_scores_rf(model_path, manifest, split, audio_cfg):
    clf = joblib.load(model_path)
    df = pd.read_csv(manifest)
    validate_manifest(df)
    df = df[df["split"] == split]

    X, y = [], []

    for _, row in tqdm(
        df.iterrows(), total=len(df), desc=f"Extracting MFCCs ({split})", unit="file"
    ):
        feat = cached_extract(
            row["filepath"],
            "mfcc",
            cache_dir="features_cache/mfcc",
            sr=audio_cfg["sample_rate"],
            n_mfcc=audio_cfg["n_mfcc"],
        )
        X.append(feat)
        y.append(int(row["label"]))

    X = np.array(X)
    probs = clf.predict_proba(X)[:, 1]

    return np.array(y), probs


def get_scores_cnn(model_path, manifest, split, audio_cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, _ = load_checkpoint(model_path, device=device)
    model.to(device)

    ds = SpectrogramDataset(
        manifest,
        split=split,
        sr=audio_cfg["sample_rate"],
        n_mels=audio_cfg["n_mels"],
        fixed_frames=audio_cfg["mel_time_frames"],
    )

    y, probs = [], []

    with torch.no_grad():
        for i in tqdm(range(len(ds)), desc=f"Evaluating CNN ({split})", unit="file"):
            x, label = ds[i]

            x = x.unsqueeze(0).to(device)

            logits = model(x)

            prob_fake = torch.softmax(logits, dim=1)[0, 1].item()

            y.append(int(label))
            probs.append(prob_fake)

    return np.array(y), np.array(probs)


def full_report(y_true, probs, threshold=0.5):
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    if not 0 <= threshold <= 1 or not y_true.size or y_true.shape != probs.shape:
        raise ValueError("Check threshold and sample counts")
    if not np.isin(y_true, [0, 1]).all() or not ((0 <= probs) & (probs <= 1)).all():
        raise ValueError("Expected binary labels and finite scores in [0, 1]")
    preds = (probs >= threshold).astype(int)
    report = {
        "n_samples": len(y_true),
        "threshold": threshold,
        "predicted_fake_fraction": float(preds.mean()),
        "balanced_accuracy": float(
            np.mean([np.mean(preds[y_true == k] == k) for k in (0, 1)])
        )
        if len(set(y_true)) == 2
        else None,
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision_fake": float(precision_score(y_true, preds, zero_division=0)),
        "recall_fake": float(recall_score(y_true, preds, zero_division=0)),
        "f1_fake": float(f1_score(y_true, preds, zero_division=0)),
        "auc": float(roc_auc_score(y_true, probs)) if len(set(y_true)) > 1 else None,
        "eer": equal_error_rate(y_true, probs) if len(set(y_true)) > 1 else None,
        "confusion_matrix": {
            "labels": ["real", "fake"],
            "matrix": confusion_matrix(y_true, preds, labels=[0, 1]).tolist(),
        },
    }
    return report


def save_confusion_plot(report, out_png):
    cm = np.array(report["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["real", "fake"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["real", "fake"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    ax.set_title("Confusion matrix")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-type", required=True, choices=["rf", "cnn"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="decision threshold on P(fake); lower it to catch more fraud "
        "at the cost of more false alarms",
    )
    parser.add_argument("--out", default="reports/report.json")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    audio_cfg = cfg["audio"]

    log(f"scoring {args.model_type} model on {args.manifest} [{args.split}] ...")
    if args.model_type == "rf":
        y_true, probs = get_scores_rf(args.model, args.manifest, args.split, audio_cfg)
    else:
        y_true, probs = get_scores_cnn(args.model, args.manifest, args.split, audio_cfg)

    report = full_report(y_true, probs, threshold=args.threshold)
    report["model"] = args.model
    report["model_type"] = args.model_type
    report["manifest"] = args.manifest
    report["split"] = args.split

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    png_path = os.path.splitext(args.out)[0] + "_confusion.png"
    save_confusion_plot(report, png_path)

    log(
        f"accuracy={report['accuracy']:.3f}  f1_fake={report['f1_fake']:.3f}  "
        f"auc={report['auc']}  eer={report['eer']}"
    )
    log(f"full report -> {args.out}")
    log(f"confusion matrix plot -> {png_path}")


if __name__ == "__main__":
    main()
