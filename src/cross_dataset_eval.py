"""Evaluate a fixed checkpoint on independent manifests."""

import argparse
import tempfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from evaluate import full_report, get_scores_cnn, get_scores_rf
from utils import load_config, validate_manifest


def score(path, model, kind, audio, split="test", maximum=None):
    df = pd.read_csv(path)
    validate_manifest(df)
    df = df.loc[df["split"] == split]
    if df.empty:
        raise ValueError(f"No {split} clips in {path}")
    if maximum is not None and maximum < len(df):
        df, _ = train_test_split(
            df,
            train_size=maximum,
            random_state=42,
            stratify=df.label if len(df) - maximum >= 2 else None,
        )
    scorer = {"rf": get_scores_rf, "cnn": get_scores_cnn}[kind]
    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "sample.csv"
        df.to_csv(sample, index=False)
        result = full_report(*scorer(model, sample, split, audio))
    result.pop("confusion_matrix")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-type", required=True, choices=["rf", "cnn"])
    parser.add_argument("--manifests", nargs="+", required=True, help="name:path pairs")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", default="reports/cross_dataset.csv", type=Path)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 2:
        parser.error("Use at least two samples")
    audio = load_config(args.config)["audio"]
    rows = []
    for pair in args.manifests:
        name, path = pair.split(":", 1)
        metrics = score(
            path, args.model, args.model_type, audio, args.split, args.max_samples
        )
        rows.append({"dataset": name, **metrics})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
