"""AudioSR (haoheliu/versatile_audio_super_resolution) wrapper.

Pip:    pip install audiosr
Repo:   https://github.com/haoheliu/versatile_audio_super_resolution

Public API (per upstream README):
    from audiosr import build_model, super_resolution
    model = build_model(model_name="basic", device="cuda")
    waveform = super_resolution(model, input_path, seed=42,
                                guidance_scale=3.5, ddim_steps=50,
                                latent_t_per_second=12.8)

`super_resolution` returns a (n_channels, n_samples) numpy array at 48 kHz.
It accepts a file path, so we write a temp WAV in and read the result back.
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np

from vram import device, free
from .io_utils import save_wav

log = logging.getLogger("ai-music-cleanup.audiosr")

AUDIOSR_SR = 48000  # AudioSR output sample rate


class AudioSRUpsampler:
    def __init__(
        self,
        model_name: str = "basic",     # "basic" or "speech"
        ddim_steps: int = 50,
        guidance_scale: float = 3.5,
        seed: int = 42,
        device_str: str | None = None,
    ):
        self.model_name = model_name
        self.ddim_steps = ddim_steps
        self.guidance_scale = guidance_scale
        self.seed = seed
        self.device = device_str or device()
        self._model = None
        self._sr_fn = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from audiosr import build_model, super_resolution
        except ImportError as e:
            raise ImportError(
                "AudioSR not installed. Fix: pip install audiosr"
            ) from e
        log.info("Loading AudioSR (%s) on %s …", self.model_name, self.device)
        self._model = build_model(model_name=self.model_name, device=self.device)
        self._sr_fn = super_resolution

    def upsample(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """audio: (n_samples, 2) float32. Returns (n_samples, 2) float32 at 48 kHz."""
        self._ensure_loaded()
        assert self._sr_fn is not None

        # AudioSR takes a path. Write a temp file at the working sample rate.
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "in.wav"
            save_wav(str(in_path), audio, sr, subtype="PCM_24")
            out = self._sr_fn(
                self._model,
                str(in_path),
                seed=self.seed,
                guidance_scale=self.guidance_scale,
                ddim_steps=self.ddim_steps,
                latent_t_per_second=12.8,
            )
        # Returned shape varies across versions; normalize to (n_samples, 2).
        arr = np.asarray(out, dtype="float32")
        if arr.ndim == 3:        # (1, C, T)
            arr = arr[0]
        if arr.ndim == 2 and arr.shape[0] in (1, 2) and arr.shape[0] < arr.shape[1]:
            arr = arr.T          # (C, T) -> (T, C)
        if arr.ndim == 1:        # (T,) -> (T, 2)
            arr = np.stack([arr, arr], axis=1)
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        return arr.astype("float32")

    def unload(self) -> None:
        self._model = None
        self._sr_fn = None
        free()
