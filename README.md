# AI Music Cleanup

Local one-click cleanup pipeline for Suno v5.5 / ACE-Step 1.5 tracks on an RTX 3060 (12 GB).
See [PLAN.md](PLAN.md) for full research and rationale.

## Signal chain

```
Apollo (MP3 restoration)
   └─► [optional] Demucs (vocals / drums / bass / other)
          └─► per-stem cleanup (DFN on vocals, Pedalboard on drums/bass) → recombine
   └─► 16 kHz low-pass (AudioSR pre-conditioner)
   └─► AudioSR (neural bandwidth extension)
   └─► Pedalboard mix-bus chain (HPF → de-harsh → comp → air shelf → optional widener/saturation)
   └─► Matchering (reference-matched mastering — uses preset's reference)
   └─► pyloudnorm (LUFS) + Pedalboard Limiter (true-peak)
```

Each model loads, runs, and unloads sequentially so 12 GB VRAM is enough. If any
stage's library isn't installed, that stage is **skipped gracefully** instead of
crashing the run.

## Layout

| File | Purpose |
|---|---|
| `app.py` | Gradio UI: single-track tab (with A/B preview) + batch tab |
| `cli.py` | Command-line entry point |
| `pipeline.py` | Orchestrator (`clean_track`, `clean_tracks`) |
| `presets.py` | Genre presets registry |
| `vram.py` | GPU lifecycle helpers |
| `stages/` | One module per heavy model (Apollo, AudioSR, Demucs, DFN, dsp, matchering, loudness) |
| `references/` | Drop genre reference WAVs here (`pop.wav`, `hiphop.wav`, …) |
| `PLAN.md` | Full research report |

## Setup (Windows, RTX 3060 12 GB)

Recommended — the zero-assumption installer:
```powershell
.\install.bat
```
It checks for Python 3.10–3.12, creates a `.venv`, installs PyTorch (CUDA 12.1),
all deps, optional Apollo, runs an import smoke test, reports GPU visibility,
and copies the test MP3 into `test_inputs\`. Fails loudly at the first broken
step instead of silently continuing.

Manual (if you already have a conda env you want to use):
```powershell
conda create -n music-cleanup python=3.10 -y
conda activate music-cleanup
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install look2hear            # optional: Apollo. Pipeline skips if missing.
```

## Run

```powershell
.\run.bat                        # launches Gradio UI
.\test.bat                       # CLI smoke run on the copied test MP3
.\test.bat --preset pop --use-stems   # any extra args pass through to cli.py
```
Gradio opens at `http://localhost:7860` (LAN: `http://<host-ip>:7860`). Flip
`share=False` to `share=True` in [app.py](app.py) for a 72-hour public tunnel.

**CLI:**
```powershell
python cli.py song.mp3 --preset pop
python cli.py song.mp3 --reference references/edm.wav --lufs -10 -o out.wav
python cli.py *.mp3 --preset hiphop --batch-out ./cleaned
python cli.py song.mp3 --use-stems --ddim-steps 25  # faster, slightly lower quality
```

## Presets

| name | reference | target LUFS | character |
|---|---|---|---|
| `neutral` | none | −14 | pipeline default, no genre bias |
| `pop` | `pop.wav` | −10 | bright, glued, wide highs |
| `hiphop` | `hiphop.wav` | −9 | strong low end, slight saturation |
| `edm` | `edm.wav` | −8 | loud, wide, airy, heavy bus comp |
| `rock` | `rock.wav` | −10 | tame harshness, gentle saturation |
| `metal` | `metal.wav` | −8 | aggressive de-harsh, dense saturation |
| `acoustic` | `acoustic.wav` | −14 | preserve dynamics, open highs |

Drop matching WAVs in `references/` (30 s loud-section snippets work best). If a
preset's reference is missing, Matchering is skipped and the pipeline still
produces a master via the Pedalboard mix-bus + loudness stages.

## Status

- [x] Project scaffold, Gradio UI, CLI, batch mode, A/B preview, progress bars
- [x] Mix-bus chain, low-pass pre-conditioner, LUFS + true-peak finalizer
- [x] Matchering with per-preset references and graceful fallback
- [x] Demucs + per-stem cleanup (vocals via DeepFilterNet 3 + de-ess)
- [x] AudioSR integration (verify `audiosr` API on first run)
- [x] Apollo integration via `look2hear.models.BaseModel` (verify on first run)
- [ ] Genre reference WAVs — user-supplied
- [ ] Optional: VoiceFixer / noisereduce stages (commented in requirements)
- [ ] Optional: VST3 chain loaded via Pedalboard for power users

## Notes / known gotchas

- AudioSR is non-deterministic by default. Set `--seed` (CLI) or fix the seed in
  [stages/audiosr_stage.py](stages/audiosr_stage.py) for reproducible runs.
- AudioSR was not trained on MP3 directly — that's why we run Apollo *first*
  and a 16 kHz low-pass right before AudioSR, so it sees clean low-passed audio.
- Matchering needs ≥15 s of reference (≥30 s recommended).
- Pedalboard is GPL v3; Matchering is GPL v3; DeepFilterNet is MIT/Apache.
  Verify before redistributing closed-source.
- Quality is bounded by the source — these models *hallucinate* plausible highs,
  not real ones. Always A/B against the original.
