"""
dataset_torch.py
-----------------
A torch.utils.data.Dataset that reads one of our manifest CSVs
(filepath,label,dataset,split) and yields (spectrogram_tensor, label)
pairs for the CNN, with optional on-the-fly augmentation for the
training split.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from features import load_and_standardize, extract_melspectrogram, cached_extract
from augment import augment_waveform, spec_augment


class SpectrogramDataset(Dataset):
    def __init__(self, manifest_csv, split=None, cache_dir="features_cache/mel",
                 train_augment=False, sr=16000, n_mels=128, fixed_frames=130):
        df = pd.read_csv(manifest_csv)
        if split is not None:
            df = df[df["split"] == split].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"No rows found in {manifest_csv} for split={split!r}")
        self.df = df
        self.cache_dir = cache_dir
        self.train_augment = train_augment
        self.sr = sr
        self.n_mels = n_mels
        self.fixed_frames = fixed_frames

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path, label = row["filepath"], int(row["label"])

        if self.train_augment:
            # augmentation changes the waveform, so we can't use the
            # plain feature cache here - extract fresh each time.
            audio = load_and_standardize(path, sr=self.sr)
            audio = augment_waveform(audio, sr=self.sr)
            mel = extract_melspectrogram(audio, sr=self.sr, n_mels=self.n_mels,
                                          fixed_frames=self.fixed_frames)
            if np.random.rand() < 0.5:
                mel = spec_augment(mel)
        else:
            mel = cached_extract(path, "mel", cache_dir=self.cache_dir,
                                  sr=self.sr, n_mels=self.n_mels,
                                  fixed_frames=self.fixed_frames)

        x = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)  # add channel dim
        y = torch.tensor(label, dtype=torch.long)
        return x, y
