"""
cross_dataset_eval.py
----------------------
Step 9.1 of the guide, and the single most important evaluation in
this whole project: take a model trained on ONE dataset and test it,
without retraining, on the OTHER datasets. Report all numbers side by
side. A big drop from the "home" dataset to the others is expected and
is the honest, interesting finding for your report.

Usage
-----
    python src/cross_dataset_eval.py --model models/cnn.pt --model-type cnn \
        --manifests asvspoof2019:manifests/asvspoof2019.csv \
                    wavefake:manifests/wavefake.csv \
                    in_the_wild:manifests/in_the_wild.csv \
        --out reports/cross_dataset_cnn.csv

Optional:
    --max-samples 5000

If --max-samples is provided, a stratified sample is taken so that
both labels are represented proportionally.
"""

import argparse
import os
from tqdm import tqdm

import pandas as pd

from evaluate import get_scores_rf, get_scores_cnn, full_report
from utils import load_config, log


def make_stratified_sample(manifest_path, max_samples, split="test"):
    """Return a temporary manifest containing a stratified sample."""

    df = pd.read_csv(manifest_path)

    # Evaluate only the requested split.
    if "split" in df.columns:
        df = df[df["split"] == split].copy()

    if max_samples is None or len(df) <= max_samples:
        temp_path = manifest_path.replace(
            ".csv",
            f"_{split}_eval.csv"
        )
        df.to_csv(temp_path, index=False)
        return temp_path

    # Keep the original label proportions.
    sampled_parts = []

    for label, group in df.groupby("label"):
        n = round(len(group) / len(df) * max_samples)
        n = min(n, len(group))

        sampled_parts.append(
            group.sample(
                n=n,
                random_state=42
            )
        )

    sampled_df = pd.concat(
        sampled_parts,
        ignore_index=True
    )

    # Make sure we have exactly max_samples.
    if len(sampled_df) > max_samples:
        sampled_df = sampled_df.sample(
            n=max_samples,
            random_state=42
        )

    elif len(sampled_df) < max_samples:
        remaining = df.drop(sampled_df.index, errors="ignore")

        extra = remaining.sample(
            n=max_samples - len(sampled_df),
            random_state=42
        )

        sampled_df = pd.concat(
            [sampled_df, extra],
            ignore_index=True
        )

    temp_path = manifest_path.replace(
        ".csv",
        f"_{split}_sampled.csv"
    )

    sampled_df.to_csv(
        temp_path,
        index=False
    )

    log(
        f"using stratified {split} sample: "
        f"{len(sampled_df)} / {len(df)} samples -> "
        f"{temp_path}"
    )

    return temp_path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--model-type",
        required=True,
        choices=["rf", "cnn"]
    )
    parser.add_argument(
        "--manifests",
        nargs="+",
        required=True,
        help="one or more name:path/to/manifest.csv pairs"
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", default="reports/cross_dataset.csv")
    parser.add_argument("--config", default="config.yaml")

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="maximum number of samples per dataset"
    )

    args = parser.parse_args()

    cfg = load_config(args.config)
    audio_cfg = cfg["audio"]

    score_fn = (
        get_scores_rf
        if args.model_type == "rf"
        else get_scores_cnn
    )

    rows = []

    for pair in tqdm(
        args.manifests,
        desc="Datasets",
        unit="dataset"
    ):
        name, path = pair.split(":", 1)

        log(f"evaluating on {name} ({path}) ...")

        eval_path = make_stratified_sample(
            path,
            args.max_samples,
            args.split
        )

        y_true, probs = score_fn(
            args.model,
            eval_path,
            args.split,
            audio_cfg
        )

        report = full_report(y_true, probs)

        rows.append({
            "dataset": name,
            "n_samples": report["n_samples"],
            "accuracy": report["accuracy"],
            "precision_fake": report["precision_fake"],
            "recall_fake": report["recall_fake"],
            "f1_fake": report["f1_fake"],
            "auc": report["auc"],
            "eer": report["eer"],
        })

    out_df = pd.DataFrame(rows)

    os.makedirs(
        os.path.dirname(args.out) or ".",
        exist_ok=True
    )

    out_df.to_csv(args.out, index=False)

    print("\n=== Cross-dataset generalization ===")
    print(out_df.to_string(index=False))

    log(f"saved -> {args.out}")

    log(
        "Paste this table into REPORT.md - the drop between the "
        "training dataset's row and the others is the honest finding "
        "to discuss."
    )


if __name__ == "__main__":
    main()