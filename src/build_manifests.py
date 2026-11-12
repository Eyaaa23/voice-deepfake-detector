"""
build_manifests.py
-------------------
Step 4 of the guide, made concrete for the three datasets you have:
ASVspoof 2019/2021, WaveFake, and In-The-Wild.

Each dataset ships its "which file is real / which is fake" information
in a different format (protocol .txt files, folder-per-generator, a
meta.csv, ...). This script reads each dataset's native format and
writes out a single, unified manifest CSV with columns:

    filepath,label,dataset,split

label: 0 = real/bonafide, 1 = fake/spoof
split: train / val / test

Downstream scripts (train_baseline.py, train_cnn.py, evaluate.py,
cross_dataset_eval.py) only ever read these manifest CSVs - they don't
need to know anything about each dataset's original layout.

Usage
-----
    python src/build_manifests.py --dataset asvspoof2019
    python src/build_manifests.py --dataset wavefake
    python src/build_manifests.py --dataset in_the_wild
    python src/build_manifests.py --dataset all
"""
import argparse
import csv
import os
import random

import pandas as pd

from utils import load_config, resolve, log, die


def _write_manifest(rows, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label", "dataset", "split"])
        writer.writerows(rows)
    log(f"wrote {len(rows)} rows -> {out_path}")


# ---------------------------------------------------------------------
# ASVspoof 2019 (has official train/dev/eval protocol files)
# ---------------------------------------------------------------------
def build_asvspoof2019(cfg):
    d = cfg["datasets"]["asvspoof2019"]
    root = d["root"]
    ext = d.get("audio_ext", ".flac")

    def parse_split(protocol_rel, audio_dir_rel, split_name):
        protocol_path = resolve(root, protocol_rel)
        audio_dir = resolve(root, audio_dir_rel)
        if not os.path.exists(protocol_path):
            log(f"  ! protocol not found, skipping {split_name}: {protocol_path}")
            return []
        rows = []
        with open(protocol_path, "r", encoding="utf-8") as f:
            for line in f:
                tokens = line.strip().split()
                if len(tokens) < 2:
                    continue
                # official format: SPEAKER_ID AUDIO_FILE_NAME - SYSTEM_ID KEY
                fname = tokens[1]
                key = tokens[-1].lower()  # "bonafide" or "spoof"
                label = 0 if key == "bonafide" else 1
                fpath = resolve(audio_dir, fname + ext)
                if os.path.exists(fpath):
                    rows.append([fpath, label, "asvspoof2019", split_name])
        return rows

    train_rows = parse_split(d["train_protocol"], d["train_audio_dir"], "train")
    val_rows = parse_split(d["dev_protocol"], d["dev_audio_dir"], "val")
    test_rows = parse_split(d["eval_protocol"], d["eval_audio_dir"], "test")

    all_rows = train_rows + val_rows + test_rows
    if not all_rows:
        die("No ASVspoof2019 files found. Check config.yaml paths under datasets.asvspoof2019.")
    _write_manifest(all_rows, "manifests/asvspoof2019.csv")


# ---------------------------------------------------------------------
# ASVspoof 2021 (eval-only, protocol format has extra columns)
# ---------------------------------------------------------------------
def build_asvspoof2021(cfg):
    d = cfg["datasets"]["asvspoof2021"]
    root = d["root"]
    ext = d.get("audio_ext", ".flac")
    protocol_path = resolve(root, d["eval_protocol"])

    # eval_audio_dir can be a single string OR a list of paths - the DF eval
    # set ships as 4 separate zip parts (part00-part03), each with its own
    # flac/ folder, so a single audio_dir often isn't enough.
    raw_audio_dirs = d["eval_audio_dir"]
    if isinstance(raw_audio_dirs, str):
        raw_audio_dirs = [raw_audio_dirs]
    audio_dirs = [resolve(root, p) for p in raw_audio_dirs]

    if not os.path.exists(protocol_path):
        die(f"ASVspoof2021 protocol not found: {protocol_path}")

    missing_dirs = [p for p in audio_dirs if not os.path.isdir(p)]
    if missing_dirs:
        log(f"  ! warning: these eval_audio_dir entries don't exist and will be skipped:")
        for p in missing_dirs:
            log(f"      {p}")
    audio_dirs = [p for p in audio_dirs if os.path.isdir(p)]
    if not audio_dirs:
        die("None of the configured eval_audio_dir paths exist for asvspoof2021.")

    rows = []
    not_found = 0
    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            if len(tokens) < 2:
                continue
            fname = tokens[1]
            label_token = next((t for t in tokens if t.lower() in ("bonafide", "spoof")), None)
            if label_token is None:
                continue
            label = 0 if label_token.lower() == "bonafide" else 1

            # search across every configured audio dir until the file turns up
            fpath = None
            for d_audio in audio_dirs:
                candidate = resolve(d_audio, fname + ext)
                if os.path.exists(candidate):
                    fpath = candidate
                    break
            if fpath:
                rows.append([fpath, label, "asvspoof2021", "test"])
            else:
                not_found += 1

    if not_found:
        log(f"  ! {not_found} protocol entries had no matching audio file across all "
            f"{len(audio_dirs)} configured directories (fine if you only downloaded some parts)")

    if not rows:
        die("No ASVspoof2021 files found. Check config.yaml paths under datasets.asvspoof2021.")
    _write_manifest(rows, "manifests/asvspoof2021.csv")


# ---------------------------------------------------------------------
# WaveFake (real dir + several generator folders of fakes)
# ---------------------------------------------------------------------
def build_wavefake(cfg):
    d = cfg["datasets"]["wavefake"]
    root = d["root"]
    ext = d.get("audio_ext", ".wav")
    rng = random.Random(cfg["split"]["random_state"])

    real_dir = resolve(root, d["real_dir"])
    real_files = _list_audio(real_dir, ext)

    fake_files = []
    for fake_dir_rel in d["fake_dirs"]:
        fake_dir = resolve(root, fake_dir_rel)
        fake_files.extend(_list_audio(fake_dir, ext))

    if not real_files or not fake_files:
        die("WaveFake real/fake folders came up empty. Check config.yaml datasets.wavefake paths.")

    rows = ([[f, 0, "wavefake", None] for f in real_files] +
            [[f, 1, "wavefake", None] for f in fake_files])
    rows = _assign_splits(rows, cfg["split"], rng)
    _write_manifest(rows, "manifests/wavefake.csv")


# ---------------------------------------------------------------------
# In-The-Wild (meta.csv with file, speaker, label columns)
# ---------------------------------------------------------------------
def build_in_the_wild(cfg):
    d = cfg["datasets"]["in_the_wild"]
    root = d["root"]
    ext = d.get("audio_ext", ".wav")
    meta_path = resolve(root, d["meta_csv"])
    audio_dir = resolve(root, d["audio_dir"])
    rng = random.Random(cfg["split"]["random_state"])

    if not os.path.exists(meta_path):
        die(f"In-The-Wild meta.csv not found: {meta_path}")

    df = pd.read_csv(meta_path)
    # be forgiving about column naming across mirrors of this dataset
    file_col = next(c for c in df.columns if c.lower() in ("file", "filename", "path"))
    label_col = next(c for c in df.columns if "label" in c.lower())

    def norm_label(v):
        v = str(v).strip().lower()
        return 0 if v in ("bonafide", "bona-fide", "real", "genuine") else 1

    rows = []
    for _, r in df.iterrows():
        fname = str(r[file_col])
        if not fname.lower().endswith(ext):
            fname = fname + ext
        fpath = resolve(audio_dir, fname)
        if os.path.exists(fpath):
            rows.append([fpath, norm_label(r[label_col]), "in_the_wild", None])

    if not rows:
        die("No In-The-Wild files matched. Check config.yaml datasets.in_the_wild paths and meta.csv columns.")

    rows = _assign_splits(rows, cfg["split"], rng)
    _write_manifest(rows, "manifests/in_the_wild.csv")


# ---------------------------------------------------------------------
# Generic real/fake folder scanner (for your own recordings, Step 4)
# ---------------------------------------------------------------------
def build_generic(real_dir, fake_dir, dataset_name, cfg):
    rng = random.Random(cfg["split"]["random_state"])
    real_files = _list_audio(real_dir, ".wav") + _list_audio(real_dir, ".flac")
    fake_files = _list_audio(fake_dir, ".wav") + _list_audio(fake_dir, ".flac")
    rows = ([[f, 0, dataset_name, None] for f in real_files] +
            [[f, 1, dataset_name, None] for f in fake_files])
    rows = _assign_splits(rows, cfg["split"], rng)
    _write_manifest(rows, f"manifests/{dataset_name}.csv")


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------
def _list_audio(folder, ext):
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(ext)]


def _assign_splits(rows, split_cfg, rng):
    """For datasets without an official train/dev/eval split, do a
    random stratified-by-label 70/15/15 split (Step 4.3)."""
    reals = [r for r in rows if r[1] == 0]
    fakes = [r for r in rows if r[1] == 1]
    rng.shuffle(reals)
    rng.shuffle(fakes)

    def split_list(lst):
        n = len(lst)
        n_train = int(n * split_cfg["train"])
        n_val = int(n * split_cfg["val"])
        return lst[:n_train], lst[n_train:n_train + n_val], lst[n_train + n_val:]

    r_tr, r_val, r_te = split_list(reals)
    f_tr, f_val, f_te = split_list(fakes)

    out = []
    for r in r_tr + f_tr:
        r[3] = "train"; out.append(r)
    for r in r_val + f_val:
        r[3] = "val"; out.append(r)
    for r in r_te + f_te:
        r[3] = "test"; out.append(r)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True,
                         choices=["asvspoof2019", "asvspoof2021", "wavefake",
                                  "in_the_wild", "all"])
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    builders = {
        "asvspoof2019": build_asvspoof2019,
        "asvspoof2021": build_asvspoof2021,
        "wavefake": build_wavefake,
        "in_the_wild": build_in_the_wild,
    }

    targets = builders.keys() if args.dataset == "all" else [args.dataset]
    for name in targets:
        log(f"building manifest for {name} ...")
        try:
            builders[name](cfg)
        except SystemExit:
            raise
        except Exception as e:
            log(f"  ! failed to build {name}: {e}")


if __name__ == "__main__":
    main()
