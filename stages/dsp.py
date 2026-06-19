"""CPU-side DSP: filters, mix-bus chain, stereo widener.

All Pedalboard effects take `(n_samples, n_channels)` float32 numpy arrays;
soxr/JUCE handles internal sample-rate conversion for us where needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfiltfilt


def low_pass(audio: np.ndarray, sr: int, cutoff_hz: float = 16000.0, order: int = 8) -> np.ndarray:
    sos = butter(N=order, Wn=cutoff_hz, btype="low", fs=sr, output="sos")
    return sosfiltfilt(sos, audio, axis=0).astype("float32")


def high_pass(audio: np.ndarray, sr: int, cutoff_hz: float = 30.0, order: int = 4) -> np.ndarray:
    sos = butter(N=order, Wn=cutoff_hz, btype="high", fs=sr, output="sos")
    return sosfiltfilt(sos, audio, axis=0).astype("float32")


def harmonic_exciter(
    audio: np.ndarray,
    sr: int,
    band_hz: float = 6000.0,
    drive_db: float = 8.0,
    mix_db: float = -10.0,
) -> np.ndarray:
    """Fallback "fake bandwidth extension" for when AudioSR is unavailable.

    Pipeline: high-pass at band_hz -> saturate to generate harmonics ->
    mix back into the dry signal at mix_db. This is the classic Aphex
    Aural Exciter / iZotope Exciter trick. It can't synthesize content
    above the source's bandwidth (unlike AudioSR), but it produces
    audible upper-mid "air" and "presence" from existing high content.
    """
    from pedalboard import Pedalboard, Distortion

    sos_hp = butter(N=4, Wn=band_hz, btype="high", fs=sr, output="sos")
    highs = sosfiltfilt(sos_hp, audio, axis=0).astype("float32")
    excited = Pedalboard([Distortion(drive_db=drive_db)])(highs, sample_rate=sr)
    mix_lin = 10.0 ** (mix_db / 20.0)
    return (audio + excited * mix_lin).astype("float32")


def ms_widen_highs(audio: np.ndarray, sr: int, factor: float = 1.25, crossover_hz: float = 4000.0) -> np.ndarray:
    """Widen only the content above crossover_hz via mid/side. factor=1.0 is no-op."""
    if audio.ndim != 2 or audio.shape[1] != 2 or factor == 1.0:
        return audio
    sos_hp = butter(4, crossover_hz, btype="high", fs=sr, output="sos")
    sos_lp = butter(4, crossover_hz, btype="low", fs=sr, output="sos")
    highs = sosfiltfilt(sos_hp, audio, axis=0)
    lows = sosfiltfilt(sos_lp, audio, axis=0)

    mid = (highs[:, 0] + highs[:, 1]) * 0.5
    side = (highs[:, 0] - highs[:, 1]) * 0.5 * factor
    widened = np.stack([mid + side, mid - side], axis=1)
    return (lows + widened).astype("float32")


@dataclass
class MixBusSettings:
    de_harsh_hz: float = 3000.0
    de_harsh_gain_db: float = -2.0
    de_harsh_q: float = 1.5
    comp_threshold_db: float = -18.0
    comp_ratio: float = 2.0
    comp_attack_ms: float = 10.0
    comp_release_ms: float = 120.0
    air_shelf_hz: float = 10000.0
    air_shelf_gain_db: float = 1.5
    air_shelf_q: float = 0.7
    saturation_drive_db: float = 0.0  # 0 == bypass
    widen_factor: float = 1.0          # 1.0 == bypass


def mix_bus_chain(audio: np.ndarray, sr: int, settings: MixBusSettings | None = None) -> np.ndarray:
    """High-pass → de-harsh → compressor → air shelf → optional saturation, then optional widener."""
    from pedalboard import (
        Pedalboard, HighpassFilter, PeakFilter, HighShelfFilter, Compressor, Distortion,
    )
    s = settings or MixBusSettings()
    plugins = [
        HighpassFilter(cutoff_frequency_hz=20.0),
        PeakFilter(cutoff_frequency_hz=s.de_harsh_hz, gain_db=s.de_harsh_gain_db, q=s.de_harsh_q),
        Compressor(
            threshold_db=s.comp_threshold_db,
            ratio=s.comp_ratio,
            attack_ms=s.comp_attack_ms,
            release_ms=s.comp_release_ms,
        ),
        HighShelfFilter(cutoff_frequency_hz=s.air_shelf_hz, gain_db=s.air_shelf_gain_db, q=s.air_shelf_q),
    ]
    if s.saturation_drive_db > 0:
        plugins.append(Distortion(drive_db=s.saturation_drive_db))
    out = Pedalboard(plugins)(audio, sample_rate=sr)
    if s.widen_factor != 1.0:
        out = ms_widen_highs(out, sr, factor=s.widen_factor)
    return out


# ---------- Per-stem chains (used when stem cleanup is enabled) ----------

def vocal_chain(audio: np.ndarray, sr: int) -> np.ndarray:
    """De-ess + light compression for the vocal stem."""
    from pedalboard import Pedalboard, PeakFilter, Compressor
    board = Pedalboard([
        PeakFilter(cutoff_frequency_hz=6500.0, gain_db=-3.5, q=2.5),  # de-ess
        Compressor(threshold_db=-16.0, ratio=2.5, attack_ms=5.0, release_ms=80.0),
    ])
    return board(audio, sample_rate=sr)


def drum_chain(audio: np.ndarray, sr: int) -> np.ndarray:
    """Transient sharpening via fast-attack compression."""
    from pedalboard import Pedalboard, Compressor
    board = Pedalboard([
        Compressor(threshold_db=-22.0, ratio=1.8, attack_ms=1.0, release_ms=60.0),
    ])
    return board(audio, sample_rate=sr)


def bass_chain(audio: np.ndarray, sr: int) -> np.ndarray:
    """Sub low-cut + gentle saturation for warmth."""
    from pedalboard import Pedalboard, HighpassFilter, Distortion
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=30.0),
        Distortion(drive_db=2.0),
    ])
    return board(audio, sample_rate=sr)


def other_chain(audio: np.ndarray, sr: int) -> np.ndarray:
    """Mostly pass-through; spectral de-noise lives in its own stage."""
    return audio
