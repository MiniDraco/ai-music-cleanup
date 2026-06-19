"""DeepFilterNet 3 — speech denoiser. Apply ONLY to the vocal stem.

Pip:    pip install deepfilternet
"""
from __future__ import annotations

import logging

import numpy as np

from vram import device, free
from .io_utils import resample

log = logging.getLogger("ai-music-cleanup.dfn")


class DFNDenoiser:
    def __init__(self, device_str: str | None = None):
        self.device = device_str or device()
        self._model = None
        self._state = None
        self._enhance = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from df.enhance import enhance, init_df
        except ImportError as e:
            raise ImportError("deepfilternet not installed. Fix: pip install deepfilternet") from e
        log.info("Loading DeepFilterNet 3 …")
        self._model, self._state, _ = init_df()
        self._enhance = enhance

    def denoise(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """audio: (n_samples, 2) float32. Returns same shape, same sr."""
        self._ensure_loaded()
        assert self._enhance is not None and self._state is not None
        import torch

        df_sr = self._state.sr()
        work = resample(audio, sr, df_sr) if sr != df_sr else audio
        # df.enhance expects (channels, samples)
        tensor = torch.from_numpy(work.T).float()
        enhanced = self._enhance(self._model, self._state, tensor)
        out = enhanced.detach().cpu().numpy().T.astype("float32")
        return resample(out, df_sr, sr) if sr != df_sr else out

    def unload(self) -> None:
        self._model = None
        self._state = None
        self._enhance = None
        free()
