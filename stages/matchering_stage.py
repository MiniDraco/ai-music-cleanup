"""Matchering 2.0 — reference-matched mastering. CPU-only, no VRAM cost."""
from __future__ import annotations

import logging

log = logging.getLogger("ai-music-cleanup.matchering")


def match(target_path: str, reference_path: str, out_path: str, subtype: str = "PCM_24") -> str:
    """Match target to reference, write a 24-bit WAV to out_path.

    Matchering requires the reference to be at least ~15 s (we recommend 30 s).
    Raises on failure; callers should fall back to no-master if they want resilience.
    """
    import matchering as mg
    result = mg.pcm24(out_path) if subtype == "PCM_24" else mg.pcm16(out_path)
    mg.log(warning_handler=lambda m: log.warning(m), info_handler=lambda m: log.info(m))
    mg.process(target=target_path, reference=reference_path, results=[result])
    return out_path
