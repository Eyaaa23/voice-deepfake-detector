"""
run_all_experiments.py
------------------------
Runs your project's full experimental plan, start to finish, in order:

  Experiment 1 - Baseline
      ASVspoof 2019 LA -> Random Forest (MFCC) -> CNN (mel-spectrogram)
      Evaluated on the ASVspoof 2019 dev/test split.

  Experiment 2 - Generalization
      The SAME frozen baseline CNN, tested cold (no retraining) on
      ASVspoof 2021 DF, WaveFake, and In-The-Wild.
      Records accuracy, precision, recall, F1, AUC, EER, confusion matrix.

  Experiment 3 - Improve it
      A second CNN trained the same way but WITH augmentation
      (src/augment.py: waveform noise/pitch/speed + SpecAugment).

  Experiment 4 - Compare Model 1 vs Model 2
      Re-runs the exact same cross-dataset test on the improved model,
      then prints and saves a side-by-side comparison table plus the
      one number that actually matters: how much the cross-dataset
      generalization GAP shrank between the two models.

This script is a thin orchestrator: it calls the same functions used by
build_manifests.py / train_baseline.py / train_cnn.py / evaluate.py /
cross_dataset_eval.py directly (no subprocesses), so a failure in one
experiment prints a clear message instead of a silent non-zero exit code.

Usage
-----
    python src/run_all_experiments.py
    python src/run_all_experiments.py --epochs 15 --skip-manifests
    python src/run_all_experiments.py --datasets asvspoof2019 wavefake

Requires config.yaml to already point at your real dataset folders, and
(unless --skip-manifests is passed) will build all four manifests first.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from utils import load_config, log, die  # noqa: E402
import build_manifests as bm             # noqa: E402
from train_baseline import build_feature_matrix  # noqa: E402
from evaluate import get_scores_rf, get_scores_cnn, full_report  # noqa: E402


def run_build_manifests(cfg, datasets):
    log("=" * 70)
    log("STEP 0 - building manifests")
    log("=" * 70)
    builders = {
        "asvspoof2019": bm.build_asvspoof2019,
        "asvspoof2021": bm.build_asvspoof2021,
        "wavefake": bm.build_wavefake,
        "in_the_wild": bm.build_in_the_wild,
    }
    for name in datasets:
        log(f"building manifest for {name} ...")
        try:
            builders[name](cfg)
        except SystemExit:
            die(f"could not build manifest for {name} - check config.yaml paths and re-run "
                f"with --skip-manifests once manifests/{name}.csv exists")


def train_rf(cfg, manifest_path, out_path):
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report

    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    if len(val_df) == 0:
        from sklearn.model_selection import train_test_split
        train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42,
                                             stratify=train_df["label"])

    audio_cfg = cfg["audio"]
    rf_cfg = cfg["training"]["baseline"]
    log(f"  extracting MFCCs for {len(train_df)} train / {len(val_df)} val clips ...")
    X_tr, y_tr = build_feature_matrix(train_df, "features_cache/mfcc", audio_cfg)
    X_val, y_val = build_feature_matrix(val_df, "features_cache/mfcc", audio_cfg)

    clf = RandomForestClassifier(n_estimators=rf_cfg["n_estimators"],
                                  random_state=rf_cfg["random_state"], n_jobs=-1)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_val)
    print(classification_report(y_val, preds, target_names=["real", "fake"]))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    joblib.dump(clf, out_path)
    log(f"  saved -> {out_path}")


def train_cnn(cfg, manifest_path, out_path, epochs, augment):
    import torch
    from torch.utils.data import DataLoader
    from dataset_torch import SpectrogramDataset
    from model_cnn import DeepfakeCNN, save_checkpoint
    from train_cnn import run_epoch

    audio_cfg = cfg["audio"]
    cnn_cfg = cfg["training"]["cnn"]
    batch_size = cnn_cfg["batch_size"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"  device: {device} | epochs: {epochs} | augment: {augment}")

    common = dict(sr=audio_cfg["sample_rate"], n_mels=audio_cfg["n_mels"],
                  fixed_frames=audio_cfg["mel_time_frames"])
    train_ds = SpectrogramDataset(manifest_path, split="train", train_augment=augment, **common)
    try:
        val_ds = SpectrogramDataset(manifest_path, split="val", **common)
    except ValueError:
        val_ds = SpectrogramDataset(manifest_path, split="test", **common)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = DeepfakeCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cnn_cfg["lr"])
    criterion = torch.nn.CrossEntropyLoss()

    best_val_acc = 0.0
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, optimizer, criterion, device, train=False)
        log(f"  epoch {epoch:2d}/{epochs} | train acc {tr_acc:.3f} | val acc {val_acc:.3f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, out_path, extra={"audio_cfg": audio_cfg, "val_acc": val_acc})
    log(f"  best val acc {best_val_acc:.3f} -> saved to {out_path}")


def evaluate_in_distribution(cfg, model_path, model_type, manifest_path, label):
    log(f"  evaluating {label} on its own held-out test split ...")
    score_fn = get_scores_rf if model_type == "rf" else get_scores_cnn
    y_true, probs = score_fn(model_path, manifest_path, "test", cfg["audio"])
    report = full_report(y_true, probs)
    log(f"  {label}: accuracy={report['accuracy']:.3f} f1_fake={report['f1_fake']:.3f} "
        f"auc={report['auc']} eer={report['eer']}")
    return report


def cross_dataset(cfg, model_path, model_type, manifests, label):
    log(f"  running cross-dataset test for {label} (no retraining) ...")
    score_fn = get_scores_rf if model_type == "rf" else get_scores_cnn
    rows = []
    for name, path in manifests.items():
        y_true, probs = score_fn(model_path, path, "test", cfg["audio"])
        report = full_report(y_true, probs)
        rows.append({"dataset": name, "accuracy": report["accuracy"],
                      "precision_fake": report["precision_fake"],
                      "recall_fake": report["recall_fake"], "f1_fake": report["f1_fake"],
                      "auc": report["auc"], "eer": report["eer"]})
        log(f"    {name:15s} acc={report['accuracy']:.3f}  f1={report['f1_fake']:.3f}  "
            f"eer={report['eer']}")
    return pd.DataFrame(rows)


def generalization_gap(df, home_dataset="asvspoof2019"):
    """The single number that matters most: in-distribution accuracy minus
    the average accuracy across every held-out dataset. A SMALLER gap means
    better generalization, even if in-distribution accuracy itself is a
    little lower."""
    home = df.loc[df["dataset"] == home_dataset, "accuracy"]
    others = df.loc[df["dataset"] != home_dataset, "accuracy"]
    if len(home) == 0 or len(others) == 0:
        return None
    return float(home.iloc[0] - others.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+",
                         default=["asvspoof2019", "asvspoof2021", "wavefake", "in_the_wild"])
    parser.add_argument("--skip-manifests", action="store_true",
                         help="skip Step 0 and reuse existing manifests/*.csv")
    parser.add_argument("--epochs", type=int, default=None, help="overrides config.yaml training.cnn.epochs")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()

    cfg = load_config(args.config)
    epochs = args.epochs or cfg["training"]["cnn"]["epochs"]
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    home = "asvspoof2019"
    if home not in args.datasets:
        die(f"'{home}' must be included in --datasets - it's the training/home dataset")
    held_out = [d for d in args.datasets if d != home]

    if not args.skip_manifests:
        run_build_manifests(cfg, args.datasets)
    else:
        log("skipping manifest build (--skip-manifests) - using existing manifests/*.csv")

    home_manifest = f"manifests/{home}.csv"
    held_out_manifests = {d: f"manifests/{d}.csv" for d in held_out}

    # ---------------- Experiment 1: Baseline ----------------
    log("=" * 70)
    log("EXPERIMENT 1 - Baseline: Random Forest, then CNN, on ASVspoof 2019 LA")
    log("=" * 70)
    train_rf(cfg, home_manifest, "models/baseline_rf.joblib")
    log("training baseline CNN (no augmentation) ...")
    train_cnn(cfg, home_manifest, "models/cnn_model1.pt", epochs=epochs, augment=False)
    evaluate_in_distribution(cfg, "models/cnn_model1.pt", "cnn", home_manifest, "Model 1 (baseline CNN)")

    # ---------------- Experiment 2: Generalization ----------------
    log("=" * 70)
    log("EXPERIMENT 2 - Generalization: freeze Model 1, test cold on held-out datasets")
    log("=" * 70)
    all_manifests_model1 = {home: home_manifest, **held_out_manifests}
    df_model1 = cross_dataset(cfg, "models/cnn_model1.pt", "cnn", all_manifests_model1, "Model 1")
    df_model1.to_csv(f"{args.out_dir}/cross_dataset_model1.csv", index=False)
    gap1 = generalization_gap(df_model1, home)
    log(f"Model 1 generalization gap (home accuracy - avg held-out accuracy): {gap1:.3f}")

    # ---------------- Experiment 3: Improve it ----------------
    log("=" * 70)
    log("EXPERIMENT 3 - Improve it: same CNN, now WITH augmentation (src/augment.py)")
    log("=" * 70)
    train_cnn(cfg, home_manifest, "models/cnn_model2.pt", epochs=epochs, augment=True)
    evaluate_in_distribution(cfg, "models/cnn_model2.pt", "cnn", home_manifest, "Model 2 (augmented CNN)")

    # ---------------- Experiment 4: Compare Model 1 vs Model 2 ----------------
    log("=" * 70)
    log("EXPERIMENT 4 - Compare Model 1 vs Model 2 on the SAME held-out datasets")
    log("=" * 70)
    all_manifests_model2 = {home: home_manifest, **held_out_manifests}
    df_model2 = cross_dataset(cfg, "models/cnn_model2.pt", "cnn", all_manifests_model2, "Model 2")
    df_model2.to_csv(f"{args.out_dir}/cross_dataset_model2.csv", index=False)
    gap2 = generalization_gap(df_model2, home)
    log(f"Model 2 generalization gap: {gap2:.3f}")

    comparison = pd.DataFrame({
        "dataset": df_model1["dataset"],
        "model1_accuracy": df_model1["accuracy"].values,
        "model2_accuracy": df_model2["accuracy"].values,
        "model1_f1_fake": df_model1["f1_fake"].values,
        "model2_f1_fake": df_model2["f1_fake"].values,
    })
    comparison_path = f"{args.out_dir}/model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    print("\n" + "=" * 70)
    print("FINAL COMPARISON - Model 1 (baseline) vs Model 2 (augmented)")
    print("=" * 70)
    print(comparison.to_string(index=False))
    print()
    print(f"Model 1 generalization gap: {gap1:.3f}   (home accuracy - avg held-out accuracy)")
    print(f"Model 2 generalization gap: {gap2:.3f}")
    if gap1 is not None and gap2 is not None:
        if gap2 < gap1:
            print(f"\n-> Model 2 REDUCED the cross-dataset generalization gap by {gap1 - gap2:.3f}.")
            print("   This is the headline result for your report: the improvement made the model")
            print("   MORE ROBUST to unseen data, which matters more than a higher in-distribution")
            print("   accuracy number alone.")
        else:
            print(f"\n-> Model 2 did NOT reduce the gap (it grew by {gap2 - gap1:.3f}).")
            print("   That's still a valid, reportable finding - it means this particular change")
            print("   didn't address the actual weakness. Try a different item from the")
            print("   'possible improvements' list in augment.py / Step 9 of the guide.")

    log(f"\nAll reports saved under {args.out_dir}/:")
    log("  cross_dataset_model1.csv, cross_dataset_model2.csv, model_comparison.csv")
    log("Paste the comparison table and the gap numbers straight into REPORT_template.md.")


if __name__ == "__main__":
    main()
