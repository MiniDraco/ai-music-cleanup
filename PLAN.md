# Building a Studio-Quality AI Music Cleanup Pipeline for Suno v5.5 / ACE-Step 1.5 on an RTX 3060 12GB

## TL;DR
- **Build the pipeline around three open-source models in this order — Apollo (MP3/codec restoration) → Demucs htdemucs_ft (stem separation for per-stem fixes) → AudioSR (neural bandwidth extension on the recombined mix) — then finish with Pedalboard for tonal/dynamic processing, Matchering for reference-matched mastering, and pyloudnorm for −14 LUFS / −1 dBTP loudness compliance.** This directly attacks the "tinny / harsh / slight distortion" complaint because Apollo and AudioSR were literally designed to rebuild high frequencies destroyed by lossy codecs and AI generation, not just EQ them.
- **Wrap it in a single Gradio app** (`gr.Interface(fn=clean, inputs=gr.Audio(type='filepath'), outputs=gr.Audio())`) with `demo.launch(share=True)` for a one-step "drop file in, get cleaned file out" UI a non-technical user can use locally or via a temporary share link.
- **Everything fits in 12 GB VRAM if you run the heavy diffusion stage (AudioSR) sequentially and unload between models.** Expect roughly 5–15 minutes of GPU time per 3-minute song on an RTX 3060 with quality-first settings — acceptable given the user's "quality over speed, low volume of runs" priority.

## Key Findings

### 1. The artifacts in Suno v5.5 and ACE-Step 1.5 output are real and well-characterized
Suno tracks are exported as **lossy MP3** (and even Pro WAVs are decoded from the same lossy latent representation), so two distinct families of damage stack on top of each other:

| Artifact | Frequency range | Cause | Audible as |
|---|---|---|---|
| Codec/bandwidth loss | typically rolled off above ~16 kHz, sometimes 14 kHz | MP3 encoding + AI VAE compression | "tinny", "boxed-in", lack of "air" |
| Metallic shimmer / aliasing | 4–10 kHz | Neural vocoder artifacts; VAE upsampling | "AI sheen", "swimmy" or "watery" highs |
| Harsh upper-mid glare | 2–5 kHz | Over-emphasis from generator + lossy encode | "harshness", listener fatigue, sibilant esses |
| Smeared transients | broadband, especially drums | Diffusion/latent generation | Soft, weak kick/snare attack |
| Mono-leaning / narrow stereo | wide | Generator collapses stereo on some genres | "small" sound |
| Over-compressed dynamics | full band | Training data is loudness-war masters | No breath, fatiguing |
| Stem bleed (Pro plan stems) | full band | Imperfect generator-side separation | Ghost vocals in drum stem etc. |

The ACE-Step team itself documents these on the v1.5 release page: "Vocal Quality: Coarse vocal synthesis lacking nuance" and "Continuity Artifacts: Unnatural transitions in repainting/extend operations." In their technical paper they note their 1D-VAE experiments "exhibited persistent high-frequency artifacts in the generated vocals, particularly in later training stages" — confirming the "tinny" defect is structural, not a prompt problem.

Community sources (Reddit r/SunoAI threads aggregated by RoEx, Neural Analog's "Fix Suno hiss" page, howtopromptsuno.com's "UnSuno" guide) consistently describe the same symptoms: "metallic tone, AI shimmer, squeaky quality, high-pitched sound, weak transients, and a boxed-in midrange" (Neural Analog).

### 2. The community workflow that actually works
Distilled from Adobe Audition's "UnSuno" preset, RoEx, Neural Analog, the AI-music Reddit/YouTube tutorials, and pro mastering blogs, the consensus signal chain is:
1. **Restore first, master second.** Neural Analog: "If the track already has hiss, metallic tone, or smeared highs, normal mastering usually makes it worse… restore the damaged parts first, then master the cleaner file."
2. **Stem-split if you want surgical fixes** (de-ess vocals only, transient-shape drums only) — but recombine before final mastering.
3. **De-noise / de-hiss → de-harsh dynamic EQ (2–5 kHz) → de-ess → gentle high-shelf or exciter to replace the lost "air" → multiband compression → stereo widening on highs → limiter to target LUFS.**
4. **Reference-match to a commercial track in the same genre** instead of guessing EQ curves — this is what Matchering automates.

Tools the community names (iZotope RX/Ozone, FabFilter Pro-Q3/Pro-MB, Waves) all have open-source counterparts the pipeline below uses.

### 3. Stem separation as a cleanup step: yes, but selectively
**Demucs v4 htdemucs_ft** (Meta, MIT licence) is the unambiguous open-source winner. Per Meta's own README for the model: "when using sparse attention kernels to extend its receptive field and per source fine-tuning, we achieve state-of-the-art 9.20 dB of SDR" on MUSDB18-HQ — versus Spleeter's ~5.9 dB. On a 12 GB 3060 it runs comfortably (Demucs docs recommend "4GB+ VRAM"); `htdemucs_ft` takes "4 times more time but might be a bit better" than base `htdemucs`.

Why use it in the cleanup chain even if you didn't separate in Suno:
- Different stems benefit from different bandwidth-extension behaviour (vocals like VoiceFixer, drums and bass like Apollo).
- Lets you tame harshness on vocals only without dulling cymbals.
- Lets you fix Suno Pro's stem bleed (drum stem has ghost vocals) by re-separating the bleeding stem.

Caveat: separation introduces its own artifacts (phasey "hollow" sounds on wide stereo). If the track sounds OK as a stereo bounce, skip separation and run Apollo + AudioSR on the full mix.

### 4. The right open-source tool for every stage

| Stage | Best tool | Licence | GPU | Notes |
|---|---|---|---|---|
| MP3/codec artifact restoration | **Apollo** (JusperLee/Apollo) | CC BY-SA 4.0 | <2 GB VRAM | Trained exactly on MP3 at 24–128 kbps — perfect match for Suno output. ~66 MB checkpoint, faster than real-time on a 3060. |
| Stem separation | **Demucs htdemucs_ft** | MIT | ~4–6 GB VRAM | `pip install -U demucs`; CLI: `demucs -n htdemucs_ft --shifts 2 song.wav` |
| Neural bandwidth extension (whole mix or "other" stem) | **AudioSR** (`pip install audiosr`) | (per haoheliu repo) | ~6 GB VRAM minimum | Diffusion-based, 50 DDIM steps default, 5.12 s chunks at 48 kHz. **Gotcha: README explicitly states "The model was not trained to handle other causes of high-frequency loss, such as MP3 compression… To mitigate this issue, you can perform a low-pass filtering on the audio before feeding it into AudioSR."** |
| Vocal-specific restoration (optional, on vocal stem) | **VoiceFixer** (or VoiceFixer 2) | MIT (VF2) | ~2 GB | Mode 0 default; handles noise, reverb, low-resolution and clipping in one pass. Speech-focused, so apply only to isolated vocal stems. |
| Speech de-noising (vocals) | **DeepFilterNet 3** | MIT/Apache | <1 GB | `pip install deepfilternet`; real-time on CPU even. Requires 48 kHz input. Speech-only — apply to vocal stem only. |
| Spectral-gating de-noise (hiss) | **noisereduce** v3 | MIT | optional torch GPU | Per the project's docstring, the default `n_fft=1024` is "well adapted for music signals". Good for residual hiss; aggressive settings cause warbling. |
| EQ, dynamic EQ, de-ess, compression, saturation, stereo widening | **pedalboard** (Spotify) | GPL v3 | CPU (JUCE) | Built-in Compressor, Limiter, HighShelfFilter, LowShelfFilter, PeakFilter, NoiseGate, Distortion, Chorus, Reverb; also loads any VST3. |
| Reference-matched mastering ("one-button" final polish) | **Matchering 2.0** | GPL v3 | CPU | `pip install matchering`; needs a "wet" reference track in the same genre. Matches RMS, frequency response, peak amplitude and stereo width to the reference. |
| LUFS normalization / loudness compliance | **pyloudnorm** | MIT | CPU | ITU-R BS.1770-4 LUFS measurement and gain to target. Use to land at −14 LUFS integrated, −1 dBTP. |
| I/O, resampling, MP3 decode | **soundfile + ffmpeg** | LGPL / BSD | CPU | Standard. |
| Front-end | **Gradio** | Apache-2.0 | — | `gr.Interface` with `gr.Audio(type='filepath')` → drop file, get file. |

Tools to deprioritize: **resemble-enhance** (speech-only and aggressively de-reverbs music), **VoiceRestore** ("Current model is optimized for speech; may not perform optimally on music"), **Spleeter** (superseded by Demucs).

### 5. Recommended one-step signal chain (the actual pipeline)
```
INPUT  ──► decode MP3 → 44.1/48 kHz float32 stereo
   │
   ├─► (1) APOLLO (codec/MP3 restoration on FULL mix)
   │       — rebuilds mid/high frequencies damaged by Suno's lossy export
   │
   ├─► (2) DEMUCS htdemucs_ft  ──► {vocals, drums, bass, other}
   │
   ├─► (3) Per-stem cleanup
   │        vocals : DeepFilterNet 3 → (optional VoiceFixer mode 0) → de-ess via Pedalboard
   │        drums  : transient shaping via Pedalboard Compressor (low ratio, fast attack)
   │        bass   : low-cut at 30 Hz + gentle saturation
   │        other  : noisereduce (light) for residual hiss
   │
   ├─► (4) Recombine stems → stereo bus
   │
   ├─► (5) AUDIOSR on the recombined mix
   │        — apply a 16 kHz low-pass FIRST (matches AudioSR's training distribution),
   │          then AudioSR rebuilds 16–24 kHz "air"
   │
   ├─► (6) Pedalboard mix-bus chain (CPU):
   │        HighPassFilter(20 Hz) → dynamic de-harsh PeakFilter at ~3 kHz
   │        → multiband Compressor → HighShelfFilter (+1–2 dB @ 10 kHz, gentle)
   │        → stereo widener on highs only (mid/side via numpy)
   │
   ├─► (7) MATCHERING (reference = a commercial track in same genre)
   │        — final tonal/RMS/peak/stereo match in one shot
   │
   ├─► (8) pyloudnorm.normalize.loudness → −14 LUFS integrated
   │        + Pedalboard Limiter(threshold=-1 dB) for true-peak ceiling
   │
   └─► OUTPUT  WAV 24-bit 48 kHz  +  MP3 320 kbps
```

The reason this order works:
- **Apollo first** so AudioSR sees content that already has plausible mid-band energy (Apollo's strength is the 5–16 kHz band and it was trained on MP3 specifically).
- **Demucs after Apollo** so each stem is cleaner before stem-specific processing.
- **AudioSR last among the restoration models**, on the recombined mix, because (a) it's diffusion-slow and you only want to pay that cost once, and (b) AudioSR's training assumed a clean low-pass — applying it AFTER Apollo + a low-pass at 16 kHz matches its training distribution and avoids the "metallic line at 10 kHz" failure mode users have reported.
- **Tonal/dynamic processing only after restoration**, per Neural Analog's explicit warning that "many mastering services rely on multiband compression to boost or compress existing frequencies, so mastering without restoration can amplify artifacts."
- **Matchering and LUFS last** because they're loudness/EQ-matching operations that depend on the final spectrum.

### 6. Frontend: Gradio is the right answer

| Option | Verdict |
|---|---|
| **Gradio** | **Recommended.** ~20 lines of Python; built-in drag-drop audio I/O; `share=True` creates a public URL automatically (72-hour expiry); runs in the same Python process so models stay warm in VRAM. |
| Streamlit | Reruns the script on every interaction by default — bad for keeping multi-GB models in VRAM. |
| Flask | Most flexible but you write the HTML/JS yourself — not worth it for a one-page drag-drop. |
| PyInstaller .exe | Bundling a CUDA PyTorch environment into one .exe is fragile; not recommended. |

### 7. RTX 3060 12 GB practical setup
- **PyTorch + CUDA**: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`. Python 3.10 or 3.11.
- **VRAM budget (running sequentially, unloading between models with `del model; torch.cuda.empty_cache()`):**
  - Apollo: ~1–2 GB
  - Demucs htdemucs_ft: ~4–6 GB at default chunking; if pressed, pass `--segment 7`.
  - VoiceFixer / DeepFilterNet: 1–2 GB each
  - AudioSR: 6 GB minimum; processes in 5.12 s chunks so song length doesn't blow up VRAM.
  - Pedalboard / Matchering / pyloudnorm: CPU only.
- **Time per 3-minute song (quality-first, RTX 3060):** Apollo ~30 s, Demucs htdemucs_ft with shifts=2 ~1–2 min, AudioSR ~8–15 min, rest <30 s. **Realistic total: 8–18 min per track.**
- **Disk:** ~5–6 GB of model checkpoints total.

## Staged Rollout

1. **Week 1 — MVP.** Apollo + low-pass 16 kHz + AudioSR + Matchering + pyloudnorm + Pedalboard + Gradio. The simplest thing that directly addresses the "tinny" complaint.
2. **Week 2 — Add Demucs and per-stem cleanup** only if MVP still leaves vocals harsh or drums weak. Add DeepFilterNet on the vocal stem and Pedalboard de-essing.
3. **Week 3 — Genre presets.** Gradio dropdown that picks the right Matchering reference and adjusts the Pedalboard chain per genre.
4. **Week 4 — Polish.** A/B preview player, progress bar (`gr.Progress`), batch upload.

## Known Gotchas
1. **AudioSR + MP3 mismatch.** Run Apollo first, then a 16 kHz low-pass before AudioSR so it sees its training distribution.
2. **Demucs stem bleed.** For karaoke export, run a second pass with a karaoke-specific Roformer model.
3. **Matchering needs ≥30 s reference** in the same style.
4. **Pedalboard is GPL v3** — fine for personal use / open source; check before shipping closed-source.
5. **Loudness target.** Master to −10 LUFS integrated with −1 dBTP true peak; Spotify will normalise cleanly.

## Caveats
- Quality is bounded by the source — Apollo/AudioSR *hallucinate* plausible highs, not real ones.
- AudioSR is non-deterministic by default; set a seed for reproducibility.
- Suno's stems are post-hoc separated and have bleed — re-separate with Demucs for clean stems.
- Pedalboard / Matchering / DeepFilterNet are GPL/LGPL — verify license compatibility before redistributing.
- None of this fixes melodic, lyrical, or compositional weaknesses — only the audio-quality layer.
