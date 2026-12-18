"""Structured Coordination Layers on Frozen Decision Models."""

from __future__ import annotations

from .config import (
    DEFAULT_MODEL_ID,
    FALLBACK_MODEL_ID,
    PRESETS,
    ExperimentConfig,
    detect_runtime_env,
    get_preset_config,
    set_seed,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_MODEL_ID",
    "FALLBACK_MODEL_ID",
    "PRESETS",
    "ExperimentConfig",
    "detect_runtime_env",
    "get_preset_config",
    "set_seed",
    "__version__",
]
