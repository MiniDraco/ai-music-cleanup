"""Apollo (JusperLee/Apollo) — MP3/codec restoration in the 5–16 kHz band.

Apollo is a small CC-BY-SA-4.0 model trained on MP3 24–128 kbps reconstruction.
It's a near-perfect fit for Suno's lossy-MP3-export failure mode.

Install (one-time):
    pip install look2hear        # ML toolkit Apollo ships under, OR
    pip install git+https://github.com/JusperLee/Apollo.git

The exact import / loader path has shifted between Apollo releases; this
wrapper tries the documented entrypoints in order. If none work, it raises
with a clear message so the caller can decide to skip the stage.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from vram import device, free

log = logging.getLogger("ai-music-cleanup.apollo")

APOLLO_SR = 44100  # Apollo's training sample rate


class ApolloRestorer:
    """Lazy-load Apollo on first use. Call .unload() to free VRAM."""

    DEFAULT_HF_REPO = "JusperLee/Apollo"

    def __init__(self, hf_repo: str = DEFAULT_HF_REPO, device_str: str | None = None):
        self.hf_repo = hf_repo
        self.device = device_str or device()
        self._model = None
        self._torch = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            self._torch = torch
        except ImportError as e:
            raise ImportError("PyTorch is required for Apollo.") from e

        # Apollo's official inference uses look2hear.models.BaseModel.from_pretrain.
        # The HF Hub repo "JusperLee/Apollo" hosts the checkpoint + config.
        load_errors: list[str] = []
        try:
            from look2hear.models import BaseModel  # type: ignore
            log.info("Loading Apollo from %s …", self.hf_repo)
            self._model = BaseModel.from_pretrain(self.hf_repo).to(self.device).eval()
            return
        except ImportError as e:
            load_errors.append(f"look2hear import: {e}")
        except Exception as e:
            load_errors.append(f"from_pretrain: {e}")

        # Fallback: a local checkpoint path the user supplies via env var.
        import os
        ckpt_path = os.environ.get("APOLLO_CKPT")
        if ckpt_path and Path(ckpt_path).exists():
            try:
                from look2hear.models import BaseModel  # type: ignore
                log.info("Loading Apollo from local checkpoint %s …", ckpt_path)
                self._model = BaseModel.from_pretrained(ckpt_path).to(self.device).eval()
                return
            except Exception as e:
                load_errors.append(f"local ckpt: {e}")

        raise ImportError(
            "Apollo not installed / not loadable. Tried:\n  - "
            + "\n  - ".join(load_errors)
            + "\nFix: pip install look2hear  (or git+https://github.com/JusperLee/Apollo.git),"
            " or set APOLLO_CKPT=/path/to/apollo.ckpt"
        )

    def restore(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """audio: (n_samples, 2) float32. Returns same shape, float32."""
        self._ensure_loaded()
        torch = self._torch
        assert self._model is not None and torch is not None

        from .io_utils import resample
        # Apollo expects 44.1 kHz internally
        work = resample(audio, sr, APOLLO_SR) if sr != APOLLO_SR else audio
        # (n_samples, n_channels) -> (1, n_channels, n_samples)
        tensor = torch.from_numpy(work.T).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            out = self._model(tensor)
        if isinstance(out, (list, tuple)):
            out = out[0]
        out_np = out.squeeze(0).cpu().numpy().T.astype("float32")
        return resample(out_np, APOLLO_SR, sr) if sr != APOLLO_SR else out_np

    def unload(self) -> None:
        self._model = None
        self._torch = None
        free()
