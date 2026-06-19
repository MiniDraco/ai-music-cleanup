"""Genre presets: per-genre Matchering reference + mix-bus tweaks + LUFS target.

The reference file lives in ./references/<filename>. If the file is missing the
pipeline skips Matchering and falls back to a generic master.

Settings are conservative defaults. Tweak by ear, don't trust them blindly.
"""
from __future__ import annotations

from dataclasses import dataclass

from stages.dsp import MixBusSettings


@dataclass(frozen=True)
class Preset:
    name: str
    reference_filename: str | None
    mix_bus: MixBusSettings
    target_lufs: float
    description: str


PRESETS: dict[str, Preset] = {
    "neutral": Preset(
        name="neutral",
        reference_filename=None,
        mix_bus=MixBusSettings(
            de_harsh_gain_db=-2.5,    # was -2.0
            de_harsh_q=2.0,            # was 1.5 — tighter notch
            comp_threshold_db=-16.0,   # was -18.0
            comp_ratio=2.5,            # was 2.0
            air_shelf_gain_db=3.0,     # was 1.5 — clearly audible "air"
            air_shelf_q=0.6,           # was 0.7 — slightly wider
            saturation_drive_db=2.0,   # was 0.0 — small glue saturation
            widen_factor=1.15,         # was 1.0 — light stereo widening
        ),
        target_lufs=-14.0,
        description="Pipeline default. Audibly brighter + glued than input.",
    ),
    "pop": Preset(
        name="pop",
        reference_filename="pop.wav",
        mix_bus=MixBusSettings(
            de_harsh_gain_db=-2.5,
            air_shelf_gain_db=2.0,
            comp_ratio=2.5,
            widen_factor=1.20,
        ),
        target_lufs=-10.0,
        description="Modern radio pop — bright, glued, wide highs.",
    ),
    "hiphop": Preset(
        name="hiphop",
        reference_filename="hiphop.wav",
        mix_bus=MixBusSettings(
            de_harsh_gain_db=-1.5,
            air_shelf_gain_db=1.0,
            comp_ratio=2.0,
            saturation_drive_db=1.5,
        ),
        target_lufs=-9.0,
        description="Hip-hop — strong low end, controlled mids, slight saturation.",
    ),
    "edm": Preset(
        name="edm",
        reference_filename="edm.wav",
        mix_bus=MixBusSettings(
            de_harsh_gain_db=-2.0,
            air_shelf_gain_db=2.5,
            comp_threshold_db=-16.0,
            comp_ratio=3.0,
            widen_factor=1.35,
        ),
        target_lufs=-8.0,
        description="EDM — loud, wide, airy. Heavy bus compression.",
    ),
    "rock": Preset(
        name="rock",
        reference_filename="rock.wav",
        mix_bus=MixBusSettings(
            de_harsh_gain_db=-3.0,
            air_shelf_gain_db=1.0,
            comp_ratio=2.0,
            saturation_drive_db=2.0,
        ),
        target_lufs=-10.0,
        description="Indie / classic rock — tame harshness, gentle saturation.",
    ),
    "metal": Preset(
        name="metal",
        reference_filename="metal.wav",
        mix_bus=MixBusSettings(
            de_harsh_gain_db=-3.5,
            air_shelf_gain_db=0.5,
            comp_threshold_db=-14.0,
            comp_ratio=3.0,
            saturation_drive_db=3.0,
        ),
        target_lufs=-8.0,
        description="Metal — aggressive de-harsh, dense saturation, hot master.",
    ),
    "acoustic": Preset(
        name="acoustic",
        reference_filename="acoustic.wav",
        mix_bus=MixBusSettings(
            de_harsh_gain_db=-1.5,
            air_shelf_gain_db=2.0,
            comp_threshold_db=-20.0,
            comp_ratio=1.8,
        ),
        target_lufs=-14.0,
        description="Acoustic / folk — preserve dynamics, open highs.",
    ),
}


def get(name: str) -> Preset:
    return PRESETS.get(name, PRESETS["neutral"])


def names() -> list[str]:
    return list(PRESETS.keys())
