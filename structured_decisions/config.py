"""Experiment configuration, presets, seeding, and runtime environment detection."""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

DEFAULT_MODEL_ID = "alanhuangya/OpenJev-4B"
FALLBACK_MODEL_ID = "alanhuangya/OpenJev-1.7B"
AR_JSON_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
SEED = 42


@dataclass(frozen=True)
class ExperimentConfig:
    """Hyperparameters and dataset budgets for structured decision layer experiments."""

    preset: str = "fast"
    model_id: str = DEFAULT_MODEL_ID
    t4_fallback_model_id: str = FALLBACK_MODEL_ID
    ar_json_model_id: str = AR_JSON_MODEL_ID
    seed: int = SEED

    # Dataset split sizes
    n_regime1_train: int = 360
    n_regime1_val: int = 80
    n_regime1_test: int = 120
    n_regime2_train: int = 180
    n_regime2_test: int = 90
    n_regime3_extra_train: int = 120
    n_regime3_zero_shot_test: int = 120

    # Structured head architecture
    d_hidden: int = 256
    n_heads: int = 4
    n_layers: int = 2
    pair_rank: int = 64
    n_worlds: int = 8
    slot_iters: int = 2
    dropout: float = 0.0

    # Structured inference
    bp_iters: int = 6
    bp_damping: float = 0.5
    icm_seeds: int = 16
    icm_sweeps: int = 8
    exact_threshold: int = 4096
    ar_beam_size: int = 4

    # Optimization
    epochs: int = 25
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    lambda_margin: float = 1.0
    lambda_cal: float = 0.25
    lambda_sparse: float = 0.05
    lambda_psi_l2: float = 1e-2
    lambda_wta: float = 0.10
    lambda_delta_l2: float = 5e-3
    n_seeds: int = 1

    # Evaluation & baselines
    run_ar_json_baseline: bool = False
    n_bootstrap: int = 1000
    n_perm_eval: int = 6
    cache_dir: str = "feature_cache"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRESETS: dict[str, ExperimentConfig] = {
    "smoke": ExperimentConfig(
        preset="smoke",
        model_id=FALLBACK_MODEL_ID,
        n_regime1_train=60,
        n_regime1_val=20,
        n_regime1_test=30,
        n_regime2_train=40,
        n_regime2_test=30,
        n_regime3_extra_train=20,
        n_regime3_zero_shot_test=30,
        d_hidden=128,
        n_heads=4,
        n_layers=2,
        pair_rank=32,
        epochs=8,
        batch_size=16,
        n_seeds=1,
        run_ar_json_baseline=False,
        n_bootstrap=200,
        n_perm_eval=4,
    ),
    "fast": ExperimentConfig(
        preset="fast",
        model_id=DEFAULT_MODEL_ID,
        n_regime1_train=360,
        n_regime1_val=80,
        n_regime1_test=120,
        n_regime2_train=180,
        n_regime2_test=90,
        n_regime3_extra_train=120,
        n_regime3_zero_shot_test=120,
        d_hidden=256,
        n_heads=4,
        n_layers=2,
        pair_rank=64,
        dropout=0.10,
        epochs=25,
        batch_size=32,
        n_seeds=1,
        run_ar_json_baseline=False,
        n_bootstrap=1000,
        n_perm_eval=6,
    ),
    "deep": ExperimentConfig(
        preset="deep",
        model_id=DEFAULT_MODEL_ID,
        n_regime1_train=640,
        n_regime1_val=120,
        n_regime1_test=200,
        n_regime2_train=300,
        n_regime2_test=150,
        n_regime3_extra_train=200,
        n_regime3_zero_shot_test=200,
        d_hidden=256,
        n_heads=4,
        n_layers=2,
        pair_rank=64,
        dropout=0.10,
        epochs=35,
        batch_size=32,
        n_seeds=3,
        run_ar_json_baseline=True,
        n_bootstrap=1000,
        n_perm_eval=8,
    ),
}


def get_preset_config(preset: str = "fast", **overrides: Any) -> ExperimentConfig:
    """Return an ExperimentConfig for the given preset name with optional overrides."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Expected one of {sorted(PRESETS)}")
    cfg = PRESETS[preset]
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch (when installed) deterministically."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def detect_runtime_env() -> dict[str, Any]:
    """Detect GPU hardware, precision support, recommended model ID, and package versions."""
    env: dict[str, Any] = {
        "device": "cpu",
        "gpu_name": "CPU",
        "vram_gb": 0.0,
        "use_bf16": False,
        "recommended_model_id": FALLBACK_MODEL_ID,
        "versions": {},
    }
    try:
        import torch

        env["versions"]["torch"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            env["device"] = "cuda"
            env["gpu_name"] = props.name
            env["vram_gb"] = round(vram_gb, 2)
            env["use_bf16"] = bool(torch.cuda.is_bf16_supported())
            env["recommended_model_id"] = (
                DEFAULT_MODEL_ID if vram_gb >= 18.0 else FALLBACK_MODEL_ID
            )
    except ImportError:
        pass

    for pkg in ("numpy", "scipy", "sklearn", "matplotlib", "transformers", "wev"):
        try:
            mod = __import__(pkg)
            env["versions"][pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            env["versions"][pkg] = "not installed"

    return env
