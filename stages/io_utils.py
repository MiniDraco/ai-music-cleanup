"""Audio I/O + resampling helpers. Numpy shape convention is (n_samples, n_channels)."""
from __future__ import annotations

from math import gcd

import numpy as np
import soundfile as sf


def load_audio(path: str, target_sr: int) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, always_2d=True, dtype="float32")
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if sr != target_sr:
        data = resample(data, sr, target_sr)
        sr = target_sr
    return data, sr


def save_wav(path: str, data: np.ndarray, sr: int, subtype: str = "PCM_24") -> None:
    sf.write(path, data, sr, subtype=subtype)


def resample(audio: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return audio
    from scipy.signal import resample_poly
    g = gcd(sr_from, sr_to)
    return resample_poly(audio, sr_to // g, sr_from // g, axis=0).astype("float32")


def to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    return audio.mean(axis=1).astype("float32")


def to_stereo(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return np.stack([audio, audio], axis=1).astype("float32")
    if audio.shape[1] == 1:
        return np.repeat(audio, 2, axis=1).astype("float32")
    return audio.astype("float32")
