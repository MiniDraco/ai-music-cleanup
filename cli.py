"""
Command-line interface.

Examples:
    python cli.py song.mp3
    python cli.py song.mp3 --preset pop --use-stems
    python cli.py song.mp3 --reference references/edm.wav --lufs -10 -o out.wav
    python cli.py *.mp3 --preset hiphop --batch-out ./cleaned
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import presets
from pipeline import clean_track, clean_tracks


def _progress(frac: float, desc: str) -> None:
    bar = "#" * int(frac * 30)
    sys.stderr.write(f"\r[{bar:<30}] {int(frac*100):3d}%  {desc:<60}")
    sys.stderr.flush()
    if frac >= 1.0:
        sys.stderr.write("\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ai-music-cleanup", description="Suno / ACE-Step cleanup pipeline.")
    p.add_argument("inputs", nargs="+", help="One or more input audio files.")
    p.add_argument("-o", "--output", help="Output path (single-file mode only).")
    p.add_argument("--batch-out", help="Output directory for batch mode.")
    p.add_argument("--preset", choices=presets.names(), default="neutral", help="Genre preset.")
    p.add_argument("--reference", help="Override reference WAV for Matchering.")
    p.add_argument("--lufs", type=float, help="Override target LUFS.")
    p.add_argument("--use-stems", action="store_true", help="Run Demucs + per-stem cleanup.")
    p.add_argument("--ddim-steps", type=int, default=50, help="AudioSR DDIM steps (lower = faster).")
    p.add_argument("--seed", type=int, default=42, help="AudioSR seed.")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.getLogger().setLevel(logging.DEBUG if args.verbose else logging.INFO)

    inputs = [str(Path(x).resolve()) for x in args.inputs]
    if not inputs:
        p.error("no inputs")

    if len(inputs) == 1:
        out = clean_track(
            inputs[0],
            output_path=args.output,
            preset_name=args.preset,
            reference_path=args.reference,
            target_lufs=args.lufs,
            use_stems=args.use_stems,
            audiosr_ddim_steps=args.ddim_steps,
            audiosr_seed=args.seed,
            progress=_progress,
        )
        print(out)
    else:
        outs = clean_tracks(
            inputs,
            preset_name=args.preset,
            reference_path=args.reference,
            target_lufs=args.lufs,
            use_stems=args.use_stems,
            output_dir=args.batch_out,
            progress=_progress,
        )
        for o in outs:
            print(o)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
