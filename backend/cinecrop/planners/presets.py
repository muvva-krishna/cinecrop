"""Opinionated fixed-parameter Preset Modes and Podcast Clipping Styles."""

from __future__ import annotations

from typing import Any

from cinecrop.schemas import PlannerConfig

PRESET_DEFINITIONS: list[dict[str, Any]] = [
    {
        "id": "podcast_smart",
        "name": "Podcast Smart Cut",
        "tagline": "Auto speaker focus + debate split-screen",
        "description": (
            "Follows whoever is actively speaking with smooth cinematic framing, and automatically "
            "switches to 2-person split-screen during debates or rapid back-and-forth."
        ),
        "params": {
            "director_mode": "auto_director",
            "enable_split_screen": True,
            "zoom_style": "smooth_cinematic",
            "max_zoom": 1.25,
            "subject_priority": "human_only",
            "dominance_bias": 0.65,
            "split_tendency": 0.58,
            "wide_fallback": True,
            "split_active_border": True,
        },
    },
    {
        "id": "speaker_focus",
        "name": "Speaker Focus",
        "tagline": "Full-screen single speaker + punch-in zoom",
        "description": (
            "Always stays full-screen on the active speaker with smooth panning and crisp "
            "emphasis punch-ins on vocal peaks. Never splits the screen."
        ),
        "params": {
            "director_mode": "pan_zoom_only",
            "enable_split_screen": False,
            "zoom_style": "creator_punch_in",
            "max_zoom": 1.28,
            "subject_priority": "human_only",
            "dominance_bias": 0.72,
            "split_tendency": 0.0,
            "wide_fallback": False,
            "split_active_border": False,
        },
    },
    {
        "id": "split_cohost",
        "name": "Split-Screen Co-Host",
        "tagline": "Always-on 2-panel podcast layout",
        "description": (
            "Stacks the top 2 speakers vertically (top & bottom) with an active-speaker border "
            "so viewers always see both hosts at all times."
        ),
        "params": {
            "director_mode": "split_screen_only",
            "enable_split_screen": True,
            "zoom_style": "off",
            "max_zoom": 1.0,
            "subject_priority": "human_only",
            "dominance_bias": 0.50,
            "split_tendency": 1.0,
            "wide_fallback": False,
            "split_active_border": True,
        },
    },
    {
        "id": "product_demo",
        "name": "Product & Demo",
        "tagline": "Presenter + held object framing",
        "description": (
            "Tracks hands and foreground objects while ignoring background furniture, framing both "
            "the presenter and the item being demonstrated."
        ),
        "params": {
            "director_mode": "auto_director",
            "enable_split_screen": True,
            "zoom_style": "smooth_cinematic",
            "max_zoom": 1.22,
            "subject_priority": "auto_hoi",
            "dominance_bias": 0.60,
            "split_tendency": 0.55,
            "wide_fallback": False,
            "split_active_border": True,
        },
    },
]

PRESET_BY_ID: dict[str, dict[str, Any]] = {p["id"]: p for p in PRESET_DEFINITIONS}

CLIP_MODE_DEFINITIONS: list[dict[str, str]] = [
    {
        "id": "full",
        "name": "Full Video",
        "description": "Reframe the entire uploaded video from start to finish.",
    },
    {
        "id": "remove_silence",
        "name": "Remove Silence",
        "description": "Automatically cut dead-air pauses (>0.65s) for snappy, high-retention Reels.",
    },
    {
        "id": "best_moments",
        "name": "Best Viral Moments",
        "description": "Find the top engaging debate and high-energy clips ready for 1-click export.",
    },
    {
        "id": "custom_trim",
        "name": "Custom Trim",
        "description": "Render only your chosen Start and End timestamps.",
    },
]


def resolve_preset_config(cfg: PlannerConfig) -> PlannerConfig:
    """Return a PlannerConfig with locked preset parameters applied if preset_mode is set."""
    if cfg.preset_mode is None or cfg.preset_mode not in PRESET_BY_ID:
        return cfg
    params = PRESET_BY_ID[cfg.preset_mode]["params"]
    return cfg.model_copy(update=params)
