"""Demucs v4 htdemucs_ft — state-of-the-art stem separation (Meta, MIT).

Pip:    pip install -U demucs

API:
    import demucs.api
    sep = demucs.api.Separator(model="htdemucs_ft", shifts=2, device="cuda")
    origin, stems = sep.separate_audio_file(path)
    # stems: dict[str, torch.Tensor]   keys = {"vocals","drums","bass","other"}
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from vram import device, free

log = logging.getLogger("ai-music-cleanup.demucs")

DEMUCS_SR = 44100


class DemucsSeparator:
    def __init__(self, model_name: str = "htdemucs_ft", shifts: int = 2, segment: float | None = None,
                 device_str: str | None = None):
        self.model_name = model_name
        self.shifts = shifts
        self.segment = segment
        self.device = device_str or device()
        self._sep = None

    def _ensure_loaded(self) -> None:
        if self._sep is not None:
            return
        try:
            import demucs.api  # noqa: F401
        except ImportError as e:
            raise ImportError("demucs not installed. Fix: pip install -U demucs") from e
        import demucs.api
        log.info("Loading Demucs %s (shifts=%d) on %s …", self.model_name, self.shifts, self.device)
        kwargs = {"model": self.model_name, "shifts": self.shifts, "device": self.device}
        if self.segment is not None:
            kwargs["segment"] = self.segment
        self._sep = demucs.api.Separator(**kwargs)

    def separate(self, input_path: str) -> tuple[dict[str, np.ndarray], int]:
        """Returns ({stem_name: (n_samples, 2) float32}, sample_rate)."""
        self._ensure_loaded()
        assert self._sep is not None
        _origin, stems = self._sep.separate_audio_file(Path(input_path))
        out: dict[str, np.ndarray] = {}
        for name, tensor in stems.items():
            # tensor: (channels, samples) torch.Tensor on device
            arr = tensor.detach().cpu().numpy().astype("float32").T  # -> (samples, channels)
            if arr.ndim == 1:
                arr = np.stack([arr, arr], axis=1)
            elif arr.shape[1] == 1:
                arr = np.repeat(arr, 2, axis=1)
            out[name] = arr
        sr = getattr(self._sep, "samplerate", DEMUCS_SR)
        return out, sr

    def unload(self) -> None:
        self._sep = None
        free()


def recombine(stems: dict[str, np.ndarray]) -> np.ndarray:
    """Sum stems back to a stereo mix."""
    arrays = list(stems.values())
    if not arrays:
        raise ValueError("no stems to recombine")
    # Align to the shortest length (safety; demucs returns equal-length stems).
    min_len = min(a.shape[0] for a in arrays)
    return np.sum(np.stack([a[:min_len] for a in arrays], axis=0), axis=0).astype("float32")
