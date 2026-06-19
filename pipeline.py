"""
AI Music Cleanup Pipeline — full orchestrator.

Stages (each one is OK / SKIP / FAIL / NOOP / OFF tracked):
    1. Apollo                — MP3 / codec restoration on the full mix
    2. (optional) Demucs     — split into vocals/drums/bass/other
    3. (optional) per-stem   — DFN on vocals, Pedalboard on drums/bass; recombine
    4. 16 kHz low-pass       — match AudioSR training distribution
    5. AudioSR               — neural bandwidth extension on the full mix
    6. Mix-bus chain         — high-pass / de-harsh / comp / air shelf / widener
    7. Matchering            — reference-matched mastering (skipped if no ref)
    8. LUFS + true-peak      — −14 LUFS default, −1 dBTP ceiling

A "PIPELINE SUMMARY" banner prints at the end so silent fall-throughs are
impossible to miss. OK = stage modified audio; NOOP = ran but produced
identical samples (stub/passthrough); SKIP = dep not installed; FAIL = ran
but raised; OFF = intentionally disabled.

Use `clean_track(path, ...)` for one file or `clean_tracks([...])` for a batch.
"""
from __future__ import annotations

import logging
import os
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from presets import Preset, get as get_preset
from stages import dsp
from stages.io_utils import load_audio, save_wav

log = logging.getLogger("ai-music-cleanup")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")


SR_WORK = 48000           # internal working sample rate
OUTPUT_SUBTYPE = "PCM_24"
NOOP_EPS = 1e-5           # max-abs-diff below which we call a stage a no-op

ProgressFn = Callable[[float, str], None]


def _noop_progress(frac: float, desc: str) -> None:  # pragma: no cover
    log.info("[%3d%%] %s", int(frac * 100), desc)


# ---------- Stage outcome tracking ----------

@dataclass
class StageOutcome:
    name: str
    status: str   # "OK" | "SKIP" | "FAIL" | "NOOP" | "OFF"
    detail: str = ""


@dataclass
class StageReport:
    outcomes: list[StageOutcome] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.outcomes.append(StageOutcome(name, status, detail))

    def any_audible_change(self) -> bool:
        """True if at least one stage actually modified the audio."""
        return any(o.status == "OK" for o in self.outcomes)

    def log_summary(self) -> None:
        lines = ["", "=" * 60, "PIPELINE SUMMARY", "-" * 60]
        for o in self.outcomes:
            icon = {
                "OK":   "[ OK  ]",
                "NOOP": "[NOOP ]",
                "SKIP": "[SKIP ]",
                "FAIL": "[FAIL ]",
                "OFF":  "[ off ]",
            }.get(o.status, f"[{o.status:>4}]")
            line = f"  {icon}  {o.name}"
            if o.detail:
                line += f"   -- {o.detail}"
            lines.append(line)
        lines.append("-" * 60)
        if not self.any_audible_change():
            lines.append("  WARNING: NO STAGE PRODUCED AUDIBLE CHANGE.")
            lines.append("  Your output WAV is effectively the input. Check SKIP/")
            lines.append("  NOOP/FAIL rows above to see which dep is missing or broken.")
        lines.append("=" * 60)
        for ln in lines:
            log.info(ln)


def _is_noop(before: np.ndarray, after: np.ndarray, eps: float = NOOP_EPS) -> bool:
    if not isinstance(after, np.ndarray) or not isinstance(before, np.ndarray):
        return False
    if before.shape != after.shape:
        return False
    try:
        return bool(np.max(np.abs(before - after)) < eps)
    except Exception:
        return False


def _categorize(exc: BaseException) -> str:
    """ImportError / ModuleNotFoundError = SKIP; everything else = FAIL."""
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return "SKIP"
    return "FAIL"


# ---------- Per-stem cleanup ----------

def _cleanup_stems(stems: dict[str, np.ndarray], sr: int, progress: ProgressFn,
                   base_frac: float, span_frac: float, report: StageReport) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    keys = list(stems.keys())
    n = max(len(keys), 1)
    for i, name in enumerate(keys):
        progress(base_frac + (i / n) * span_frac, f"per-stem: {name}")
        s = stems[name]
        if name == "vocals":
            before = s
            try:
                from stages.deepfilternet_stage import DFNDenoiser
                dfn = DFNDenoiser()
                s = dfn.denoise(s, sr)
                dfn.unload()
                if _is_noop(before, s):
                    report.add("DFN (vocals)", "NOOP")
                else:
                    report.add("DFN (vocals)", "OK")
            except Exception as e:
                report.add("DFN (vocals)", _categorize(e), f"{type(e).__name__}: {e}")
                s = before
            s = dsp.vocal_chain(s, sr)
        elif name == "drums":
            s = dsp.drum_chain(s, sr)
        elif name == "bass":
            s = dsp.bass_chain(s, sr)
        else:
            s = dsp.other_chain(s, sr)
        out[name] = s
    return out


# ---------- Orchestrator ----------

def clean_track(
    input_path: str,
    *,
    output_path: str | None = None,
    preset_name: str = "neutral",
    reference_path: str | None = None,
    target_lufs: float | None = None,
    use_stems: bool = False,
    audiosr_ddim_steps: int = 50,
    audiosr_seed: int = 42,
    progress: ProgressFn | None = None,
    references_dir: str | None = None,
    report: StageReport | None = None,
) -> str:
    """Run the full pipeline on a single file. Returns the output path.

    Pass an empty `report` to read back per-stage outcomes. Otherwise a
    PIPELINE SUMMARY banner is logged at the end either way.
    """
    progress = progress or _noop_progress
    report = report if report is not None else StageReport()
    preset: Preset = get_preset(preset_name)
    lufs = target_lufs if target_lufs is not None else preset.target_lufs

    ref = reference_path
    if ref is None and preset.reference_filename:
        rd = Path(references_dir) if references_dir else Path(__file__).parent / "references"
        candidate = rd / preset.reference_filename
        if candidate.exists():
            ref = str(candidate)

    progress(0.00, "loading audio")
    audio, sr = load_audio(input_path, target_sr=SR_WORK)

    # ---- 1. Apollo --------------------------------------------------
    progress(0.05, "Apollo (MP3 restoration)")
    before = audio
    try:
        from stages.apollo import ApolloRestorer
        apollo = ApolloRestorer()
        audio = apollo.restore(audio, sr)
        apollo.unload()
        if _is_noop(before, audio):
            report.add("Apollo", "NOOP", "stage returned identical audio")
        else:
            report.add("Apollo", "OK")
    except Exception as e:
        audio = before
        report.add("Apollo", _categorize(e), f"{type(e).__name__}: {e}")
        log.warning("Apollo failed: %s", e)
        log.debug(traceback.format_exc())

    # ---- 2 + 3. Optional Demucs + per-stem --------------------------
    if use_stems:
        progress(0.20, "Demucs (stem separation)")
        try:
            from stages.demucs_stage import DemucsSeparator, recombine
            with tempfile.TemporaryDirectory() as td:
                tmp_in = Path(td) / "for_demucs.wav"
                save_wav(str(tmp_in), audio, sr)
                sep = DemucsSeparator()
                stems, stem_sr = sep.separate(str(tmp_in))
                sep.unload()
            report.add("Demucs", "OK", f"{len(stems)} stems @ {stem_sr} Hz")
            stems = _cleanup_stems(stems, stem_sr, progress, 0.35, 0.20, report)
            audio = recombine(stems)
            sr = stem_sr
            from stages.io_utils import resample
            if sr != SR_WORK:
                audio = resample(audio, sr, SR_WORK)
                sr = SR_WORK
        except Exception as e:
            report.add("Demucs", _categorize(e), f"{type(e).__name__}: {e}")
            log.warning("Demucs failed: %s", e)
            log.debug(traceback.format_exc())
    else:
        report.add("Demucs", "OFF", "use_stems=False")

    # ---- 4 + 5. Low-pass + AudioSR (only if audiosr is importable) --
    # The 16 kHz low-pass exists ONLY to match AudioSR's training
    # distribution. If we can't run AudioSR, the low-pass would just
    # strip content nothing puts back — so we skip both together.
    audiosr_ok = False
    try:
        import audiosr as _audiosr_probe  # noqa: F401
        audiosr_importable = True
    except Exception:
        audiosr_importable = False

    if audiosr_importable:
        progress(0.60, "16 kHz low-pass (AudioSR pre-conditioner)")
        before = audio
        audio = dsp.low_pass(audio, sr, cutoff_hz=16000.0)
        report.add("low-pass 16k", "NOOP" if _is_noop(before, audio) else "OK")

        progress(0.62, "AudioSR (bandwidth extension)")
        before = audio
        try:
            from stages.audiosr_stage import AudioSRUpsampler, AUDIOSR_SR
            sr_up = AudioSRUpsampler(ddim_steps=audiosr_ddim_steps, seed=audiosr_seed)
            audio = sr_up.upsample(audio, sr)
            sr_up.unload()
            sr = AUDIOSR_SR
            if _is_noop(before, audio):
                report.add("AudioSR", "NOOP", "stage returned identical audio")
            else:
                report.add("AudioSR", "OK", f"out sr={sr}")
                audiosr_ok = True
        except Exception as e:
            audio = before
            report.add("AudioSR", _categorize(e), f"{type(e).__name__}: {e}")
            log.warning("AudioSR failed: %s", e)
            log.debug(traceback.format_exc())
    else:
        report.add("low-pass 16k", "OFF", "skipped — AudioSR unavailable, low-pass would only remove content")
        report.add("AudioSR", "SKIP", "audiosr module not importable")

    # ---- 5b. Harmonic exciter (fallback when AudioSR didn't run) ----
    # Generates upper-mid harmonics from existing high content. Not as
    # good as AudioSR but produces audible "air" and "presence" so the
    # output is meaningfully brighter than the input.
    if not audiosr_ok:
        progress(0.82, "harmonic exciter (AudioSR fallback)")
        before = audio
        try:
            audio = dsp.harmonic_exciter(audio, sr, band_hz=6000.0, drive_db=8.0, mix_db=-10.0)
            report.add("exciter (fallback)", "NOOP" if _is_noop(before, audio) else "OK",
                       "AudioSR unavailable; using harmonic-saturation fallback")
        except Exception as e:
            audio = before
            report.add("exciter (fallback)", "FAIL", f"{type(e).__name__}: {e}")
    else:
        report.add("exciter (fallback)", "OFF", "AudioSR ran, no fallback needed")

    # ---- 6. Mix-bus chain -------------------------------------------
    progress(0.88, "mix-bus chain")
    before = audio
    audio = dsp.mix_bus_chain(audio, sr, settings=preset.mix_bus)
    report.add("mix-bus chain", "NOOP" if _is_noop(before, audio) else "OK",
               f"preset={preset.name}")

    # ---- 7. Matchering ----------------------------------------------
    out_dir = Path(tempfile.gettempdir()) / "ai-music-cleanup"
    out_dir.mkdir(parents=True, exist_ok=True)
    pre_master = out_dir / "pre_master.wav"
    save_wav(str(pre_master), audio, sr)

    if ref and os.path.exists(ref):
        progress(0.92, f"Matchering against {Path(ref).name}")
        before = audio
        try:
            from stages.matchering_stage import match
            mastered_path = str(out_dir / "mastered.wav")
            match(str(pre_master), ref, mastered_path)
            audio, sr = load_audio(mastered_path, target_sr=SR_WORK)
            report.add("Matchering", "NOOP" if _is_noop(before, audio) else "OK",
                       f"ref={Path(ref).name}")
        except Exception as e:
            audio = before
            report.add("Matchering", _categorize(e), f"{type(e).__name__}: {e}")
            log.warning("Matchering failed: %s", e)
            log.debug(traceback.format_exc())
    else:
        report.add("Matchering", "OFF", "no reference WAV provided")

    # ---- 8. Loudness + true-peak ------------------------------------
    progress(0.97, f"loudness ({lufs} LUFS) + true-peak limit")
    before = audio
    try:
        from stages.loudness import finalize
        audio = finalize(audio, sr, target_lufs=lufs, ceiling_db=-1.0)
        report.add("loudness", "NOOP" if _is_noop(before, audio) else "OK",
                   f"target={lufs} LUFS")
    except Exception as e:
        audio = before
        report.add("loudness", _categorize(e), f"{type(e).__name__}: {e}")
        log.warning("loudness failed: %s", e)

    final = output_path or str(out_dir / f"{Path(input_path).stem}.cleaned.wav")
    save_wav(final, audio, sr, subtype=OUTPUT_SUBTYPE)
    progress(1.0, "done")

    report.log_summary()
    return final


def clean_tracks(
    input_paths: Iterable[str],
    *,
    preset_name: str = "neutral",
    reference_path: str | None = None,
    target_lufs: float | None = None,
    use_stems: bool = False,
    progress: ProgressFn | None = None,
    output_dir: str | None = None,
) -> list[str]:
    """Batch-process multiple files. Returns list of output paths."""
    paths = list(input_paths)
    n = max(len(paths), 1)
    out_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir()) / "ai-music-cleanup" / "batch"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[str] = []
    for i, p in enumerate(paths):
        def stage_progress(frac, desc, _i=i):
            if progress:
                progress((_i + frac) / n, f"[{_i + 1}/{n}] {desc}")
        out_path = str(out_dir / f"{Path(p).stem}.cleaned.wav")
        results.append(clean_track(
            p,
            output_path=out_path,
            preset_name=preset_name,
            reference_path=reference_path,
            target_lufs=target_lufs,
            use_stems=use_stems,
            progress=stage_progress,
        ))
    return results
