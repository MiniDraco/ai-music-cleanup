"""LUFS normalization + true-peak limiting (ITU-R BS.1770-4 via pyloudnorm)."""
from __future__ import annotations

import numpy as np


def normalize_lufs(audio: np.ndarray, sr: int, target_lufs: float = -14.0) -> np.ndarray:
    import pyloudnorm as pyln
    meter = pyln.Meter(sr)
    measured = meter.integrated_loudness(audio)
    if not np.isfinite(measured):
        return audio.astype("float32")
    out = pyln.normalize.loudness(audio, measured, target_lufs)
    return out.astype("float32")


def true_peak_limit(audio: np.ndarray, sr: int, ceiling_db: float = -1.0) -> np.ndarray:
    from pedalboard import Pedalboard, Limiter
    limiter = Pedalboard([Limiter(threshold_db=ceiling_db, release_ms=100.0)])
    return limiter(audio, sample_rate=sr)


def finalize(audio: np.ndarray, sr: int, target_lufs: float = -14.0, ceiling_db: float = -1.0) -> np.ndarray:
    return true_peak_limit(normalize_lufs(audio, sr, target_lufs), sr, ceiling_db)
