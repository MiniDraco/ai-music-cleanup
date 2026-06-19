"""
Gradio front-end: single track (with A/B preview) + batch tab.

Run:
    python app.py
"""
from __future__ import annotations

from pathlib import Path

import gradio as gr

import presets
from pipeline import clean_track, clean_tracks


REFERENCES_DIR = Path(__file__).parent / "references"


def _list_references() -> list[str]:
    if not REFERENCES_DIR.exists():
        return []
    return sorted(
        str(p) for p in REFERENCES_DIR.iterdir()
        if p.suffix.lower() in {".wav", ".flac", ".mp3"}
    )


def _wrap_progress(p: gr.Progress):
    def fn(frac: float, desc: str) -> None:
        p(frac, desc=desc)
    return fn


def run_single(input_audio, preset_name, reference_override, target_lufs, use_stems, ddim_steps,
               progress=gr.Progress()):
    if not input_audio:
        raise gr.Error("Drop an audio file first.")
    ref = reference_override if reference_override and reference_override != "(use preset)" else None
    out = clean_track(
        input_audio,
        preset_name=preset_name,
        reference_path=ref,
        target_lufs=float(target_lufs),
        use_stems=bool(use_stems),
        audiosr_ddim_steps=int(ddim_steps),
        progress=_wrap_progress(progress),
    )
    return out, input_audio  # cleaned, original (for A/B)


def run_batch(files, preset_name, reference_override, target_lufs, use_stems, progress=gr.Progress()):
    if not files:
        raise gr.Error("Add at least one audio file.")
    ref = reference_override if reference_override and reference_override != "(use preset)" else None
    paths = [f.name if hasattr(f, "name") else f for f in files]
    outs = clean_tracks(
        paths,
        preset_name=preset_name,
        reference_path=ref,
        target_lufs=float(target_lufs),
        use_stems=bool(use_stems),
        progress=_wrap_progress(progress),
    )
    return outs


references = ["(use preset)"] + _list_references()
preset_names = presets.names()


with gr.Blocks(title="AI Music Cleanup", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# AI Music Cleanup\n"
        "Apollo → (optional Demucs + per-stem) → low-pass → AudioSR → mix-bus → Matchering → −14 LUFS.\n"
        "Drop a Suno / ACE-Step track, pick a genre preset, hit **Clean**."
    )

    with gr.Tabs():
        # ---------- Single track ----------
        with gr.Tab("Single track"):
            with gr.Row():
                with gr.Column():
                    in_audio = gr.Audio(type="filepath", label="Input audio (MP3/WAV/FLAC)")
                    preset_dd = gr.Dropdown(
                        choices=preset_names, value="neutral", label="Preset",
                        info="Each preset sets reference, mix-bus EQ/comp, and LUFS target.",
                    )
                    ref_dd = gr.Dropdown(
                        choices=references, value="(use preset)",
                        label="Override reference WAV",
                    )
                    lufs = gr.Slider(-20, -6, value=-14, step=0.5, label="Target LUFS (overrides preset)")
                    use_stems = gr.Checkbox(value=False, label="Use Demucs + per-stem cleanup (slower)")
                    ddim = gr.Slider(10, 100, value=50, step=5, label="AudioSR DDIM steps (lower = faster)")
                    go = gr.Button("Clean", variant="primary")
                with gr.Column():
                    out_audio = gr.Audio(type="filepath", label="Cleaned master", interactive=False)
                    orig_audio = gr.Audio(type="filepath", label="Original (A/B compare)", interactive=False)
            go.click(
                run_single,
                inputs=[in_audio, preset_dd, ref_dd, lufs, use_stems, ddim],
                outputs=[out_audio, orig_audio],
            )

        # ---------- Batch ----------
        with gr.Tab("Batch"):
            with gr.Row():
                with gr.Column():
                    files = gr.File(file_count="multiple", label="Drop multiple audio files",
                                    file_types=[".mp3", ".wav", ".flac", ".ogg", ".m4a"])
                    preset_dd_b = gr.Dropdown(choices=preset_names, value="neutral", label="Preset")
                    ref_dd_b = gr.Dropdown(choices=references, value="(use preset)", label="Override reference")
                    lufs_b = gr.Slider(-20, -6, value=-14, step=0.5, label="Target LUFS")
                    use_stems_b = gr.Checkbox(value=False, label="Use Demucs + per-stem cleanup")
                    go_b = gr.Button("Clean batch", variant="primary")
                with gr.Column():
                    out_files = gr.File(file_count="multiple", label="Cleaned outputs", interactive=False)
            go_b.click(
                run_batch,
                inputs=[files, preset_dd_b, ref_dd_b, lufs_b, use_stems_b],
                outputs=out_files,
            )

    gr.Markdown(
        "Drop genre reference WAVs in `./references/` (filenames must match the preset, "
        "e.g. `pop.wav`, `metal.wav`). 30 s loud-section snippets work best."
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # flip to True for a 72-hour public tunnel
    )
