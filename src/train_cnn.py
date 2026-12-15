"""Select a CNN checkpoint using validation accuracy."""

import argparse
import os
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_torch import SpectrogramDataset
from model_cnn import DeepfakeCNN, save_checkpoint
from utils import load_config, log


def run_epoch(model, loader, optimizer, criterion, device, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()

    description = "Training" if train else "Validation"

    with context:
        for xb, yb in tqdm(loader, desc=description, unit="batch", leave=True):
            xb, yb = xb.to(device), yb.to(device)

            if train:
                optimizer.zero_grad()

            out = model(xb)
            loss = criterion(out, yb)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * xb.size(0)
            correct += (out.argmax(dim=1) == yb).sum().item()
            total += xb.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="apply waveform + SpecAugment augmentation on the train split",
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    args.out = args.out or (
        "models/cnn_model2.pt" if args.augment else "models/cnn_model1.pt"
    )
    cfg = load_config(args.config)
    audio_cfg = cfg["audio"]
    cnn_cfg = cfg["training"]["cnn"]
    import numpy as np

    seed = cnn_cfg.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    epochs = args.epochs if args.epochs is not None else cnn_cfg["epochs"]
    if epochs < 1:
        parser.error("epochs must be positive")
    batch_size = args.batch_size or cnn_cfg["batch_size"]
    lr = args.lr or cnn_cfg["lr"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"using device: {device}")

    common_kwargs = dict(
        sr=audio_cfg["sample_rate"],
        n_mels=audio_cfg["n_mels"],
        fixed_frames=audio_cfg["mel_time_frames"],
    )

    train_ds = SpectrogramDataset(
        args.manifest, split="train", train_augment=args.augment, **common_kwargs
    )
    val_ds = SpectrogramDataset(args.manifest, split="val", **common_kwargs)
    if set(train_ds.df.label) != {0, 1}:
        raise ValueError("Training requires both classes")
    if set(train_ds.df.filepath) & set(val_ds.df.filepath):
        raise ValueError("Train and validation clips overlap")
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = DeepfakeCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    best_val_acc = -1.0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(
            model, train_loader, optimizer, criterion, device, train=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, optimizer, criterion, device, train=False
        )
        dt = time.time() - t0
        log(
            f"epoch {epoch:2d}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.3f} "
            f"| val loss {val_loss:.4f} acc {val_acc:.3f} | {dt:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model,
                args.out,
                extra={
                    "audio_cfg": audio_cfg,
                    "val_acc": val_acc,
                    "epoch": epoch,
                },
            )
            log(f"  -> new best val acc {val_acc:.3f}, saved to {args.out}")

    log(f"done. best val acc: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()
