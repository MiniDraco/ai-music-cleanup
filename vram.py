"""VRAM lifecycle helpers — sequential loads, aggressive unloads.

The whole pipeline is built around the assumption that we never hold more than
one heavy model in GPU memory at a time. Stage classes do their own
construction; this module just gives them a uniform "clear the table" call.
"""
from __future__ import annotations

import gc
import logging

log = logging.getLogger("ai-music-cleanup")


def device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def free() -> None:
    """Best-effort free of CUDA caches + Python garbage."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def vram_report(tag: str = "") -> None:
    try:
        import torch
        if not torch.cuda.is_available():
            return
        used = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        log.info("[vram %s] allocated=%.2f GB reserved=%.2f GB", tag, used, reserved)
    except ImportError:
        pass
