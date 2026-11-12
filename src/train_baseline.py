"""
train_baseline.py
------------------
Step 6 of the guide: a fast RandomForest baseline trained on averaged
MFCC features. Get a working end-to-end pipeline before touching the CNN.

Usage
-----
    python src/train_baseline.py --manifest manifests/asvspoof2019.csv \
        --out models/baseline_rf.joblib
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

from features import cached_extract
from utils import load_config, log


def build_feature_matrix(df, cache_dir, cfg_audio):
    X, y = [], []

    for _, row in df.iterrows():
        feat = cached_extract(
            row["filepath"],
            "mfcc",
            cache_dir=cache_dir,
            sr=cfg_audio["sample_rate"],
            n_mfcc=cfg_audio["n_mfcc"]
        )
        X.append(feat)
        y.append(int(row["label"]))

    return np.array(X), np.array(y)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="manifest CSV built by build_manifests.py"
    )
    parser.add_argument(
        "--out",
        default="models/baseline_rf.joblib"
    )
    parser.add_argument(
        "--config",
        default="config.yaml"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    audio_cfg = cfg["audio"]
    rf_cfg = cfg["training"]["baseline"]

    df = pd.read_csv(args.manifest)

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]

    if len(val_df) == 0:
        # fall back to carving a validation slice out of train (Step 6.2)
        from sklearn.model_selection import train_test_split

        train_df, val_df = train_test_split(
            train_df,
            test_size=0.2,
            random_state=rf_cfg["random_state"],
            stratify=train_df["label"]
        )

    log(f"train: {len(train_df)} clips | val: {len(val_df)} clips")

    log("extracting MFCC features for train...")
    X_tr, y_tr = build_feature_matrix(
        train_df,
        "features_cache/mfcc",
        audio_cfg
    )

    log("extracting MFCC features for val...")
    X_val, y_val = build_feature_matrix(
        val_df,
        "features_cache/mfcc",
        audio_cfg
    )

    clf = RandomForestClassifier(
        n_estimators=rf_cfg["n_estimators"],
        random_state=rf_cfg["random_state"],
        class_weight="balanced",
        n_jobs=-1
    )

    log(
        "training RandomForest (class_weight='balanced' "
        "to counter class imbalance)..."
    )

    clf.fit(X_tr, y_tr)

    preds = clf.predict(X_val)

    print(
        classification_report(
            y_val,
            preds,
            target_names=["real", "fake"]
        )
    )

    import os

    os.makedirs(
        os.path.dirname(args.out) or ".",
        exist_ok=True
    )

    joblib.dump(clf, args.out)

    log(f"saved model -> {args.out}")


if __name__ == "__main__":
    main()
