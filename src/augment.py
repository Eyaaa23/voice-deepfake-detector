"""
augment.py
----------
Step 9.2 of the guide. Random augmentations applied during training
only (never at evaluation/inference time) to reduce the gap between
"works on the training dataset" and "works on real, unseen audio".
"""
import numpy as np
import librosa

from features import SAMPLE_RATE


def augment_waveform(audio, sr=SAMPLE_RATE, rng=None):
    """Randomly apply one waveform-level augmentation."""
    rng = rng or np.random
    choice = rng.choice(["noise", "pitch", "speed", "none"])

    if choice == "noise":
        noise = rng.normal(0, 0.005, audio.shape)
        audio = audio + noise
    elif choice == "pitch":
        steps = rng.uniform(-2, 2)
        audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=steps)
    elif choice == "speed":
        rate = rng.uniform(0.9, 1.1)
        stretched = librosa.effects.time_stretch(audio, rate=rate)
        # time_stretch changes length; re-standardize back to original length
        if len(stretched) > len(audio):
            audio = stretched[:len(audio)]
        else:
            audio = np.pad(stretched, (0, len(audio) - len(stretched)))
    # "none" -> return unchanged
    return audio.astype(np.float32)


def spec_augment(mel_db, freq_mask_pct=0.15, time_mask_pct=0.15, rng=None):
    """SpecAugment-style masking directly on a mel-spectrogram: blank out
    a random band of frequencies and a random band of time, forcing the
    CNN to not over-rely on any single narrow region of the spectrogram."""
    rng = rng or np.random
    mel_db = mel_db.copy()
    n_mels, n_frames = mel_db.shape
    fill = mel_db.min()

    f_width = int(n_mels * freq_mask_pct * rng.uniform(0, 1))
    if f_width > 0:
        f0 = rng.randint(0, max(1, n_mels - f_width))
        mel_db[f0:f0 + f_width, :] = fill

    t_width = int(n_frames * time_mask_pct * rng.uniform(0, 1))
    if t_width > 0:
        t0 = rng.randint(0, max(1, n_frames - t_width))
        mel_db[:, t0:t0 + t_width] = fill

    return mel_db
