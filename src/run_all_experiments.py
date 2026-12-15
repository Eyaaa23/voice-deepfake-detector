"""Train the baseline and both CNNs using the same commands as individual runs."""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def run(script, *args):
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name(script)), *args], check=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["asvspoof2019", "asvspoof2021", "wavefake", "in_the_wild"],
    )
    parser.add_argument("--skip-manifests", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/runs"))
    args = parser.parse_args()
    if "asvspoof2019" not in args.datasets:
        parser.error("Include asvspoof2019 for training")
    if args.epochs is not None and args.epochs < 1:
        parser.error("Use a positive epoch count")
    config = ["--config", args.config]
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    home = "manifests/asvspoof2019.csv"
    pairs = []
    for name in args.datasets:
        if not args.skip_manifests:
            run("build_manifests.py", *config, "--dataset", name)
        pairs.append(f"{name}:manifests/{name}.csv")
    epochs = ["--epochs", str(args.epochs)] if args.epochs else []
    results = []
    for label, kind, model, flags in [
        ("baseline", "rf", "models/baseline_rf.joblib", []),
        ("model1", "cnn", "models/cnn_model1.pt", epochs),
        ("model2", "cnn", "models/cnn_model2.pt", [*epochs, "--augment"]),
    ]:
        trainer = "train_baseline.py" if kind == "rf" else "train_cnn.py"
        run(trainer, *config, "--manifest", home, "--out", model, *flags)
        csv = out / f"cross_dataset_{label}.csv"
        run(
            "cross_dataset_eval.py",
            *config,
            "--model",
            model,
            "--model-type",
            kind,
            "--manifests",
            *pairs,
            "--out",
            str(csv),
        )
        results.append(pd.read_csv(csv).assign(model=label))
    pd.concat(results, ignore_index=True).to_csv(
        out / "model_comparison.csv", index=False
    )


if __name__ == "__main__":
    main()
