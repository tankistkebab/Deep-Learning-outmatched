"""Centralized configuration for the TIA 2026 tabular ML & control benchmark.

Defines official random seeds, directory paths, OpenML Suite 337 datasets,
fixed model hyperparameters (with validation early stopping / pruning),
and Flappy Bird Behavioral Cloning settings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# ==============================================================================
# Paths
# ==============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent
SRC_DIR: Path = PROJECT_ROOT / "src"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
TABLES_DIR: Path = RESULTS_DIR / "tables"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
OPENML_CACHE_DIR: Path = PROJECT_ROOT / "openml_cache"

EXPERIMENT_METADATA_PATH: Path = TABLES_DIR / "experiment_metadata.json"
FLAPPY_DATASET_PATH: Path = RESULTS_DIR / "flappy_dataset.csv"

# ==============================================================================
# Reproducibility & Data Splitting
# ==============================================================================
SEEDS: list[int] = [42, 43, 44, 45, 46]
SMOKE_SEEDS: list[int] = [42]

TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# ==============================================================================
# OpenML Benchmark (Grinsztajn et al., NeurIPS 2022 — Suite 337)
# ==============================================================================
OPENML_SUITE_ID: int = 337
OPENML_DATASETS: list[str] = [
    "electricity",
    "california",
    "credit",
    "bank-marketing",
    "eye_movements",
]
OPENML_MAX_SAMPLES: int = 10_000
NOISE_FRACTIONS: list[float] = [0.0, 0.25, 0.5, 0.75, 1.0]

# ==============================================================================
# Fixed Hyperparameter Protocol (8GB VRAM-constrained alternative to random search)
# ==============================================================================
HYPERPARAMETER_PROTOCOL_NOTE: str = (
    "Fixed well-regularized hyperparameters combined with validation early stopping "
    "(and validation-selected ccp_alpha for Decision Tree), chosen for reproducibility "
    "under an 8GB VRAM (RTX 4060 Laptop) compute budget instead of extensive random search."
)

DECISION_TREE_PARAMS: dict[str, Any] = {
    "criterion": "gini",
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "pruning_metric": "validation_accuracy",
}

XGBOOST_PARAMS: dict[str, Any] = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "device": "cuda",
    "eval_metric": "logloss",
    "early_stopping_rounds": 20,
}

MLP_PARAMS: dict[str, Any] = {
    "hidden_dims": [256, 128, 64],
    "activation": "ReLU",
    "use_batch_norm": True,
    "dropout": 0.1,
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "loss": "BCEWithLogitsLoss",
    "batch_size": 128,
    "max_epochs": 100,
    "early_stopping_patience": 15,
    "device": "cuda",
}

TABPFN_PARAMS: dict[str, Any] = {
    "device": "cuda",
    "model_version": "v2",
    "max_train_samples_fallback": 10_000,
}

# ==============================================================================
# Flappy Bird Behavioral Cloning & Control Case Study
# ==============================================================================
FLAPPY_CONFIG: dict[str, Any] = {
    "env_id": "FlappyBird-v0",
    "use_lidar": False,
    "target_samples": 15_000,
    "expert_test_episodes": 10,
    "expert_min_pipes": 100,
    "exploration_noise_rate": 0.05,
    "eval_episodes": 50,
    "max_steps_per_episode": 10_000,
    "stress_noise_cols": 10,
    "pruning_curve_levels": 6,
}

# ==============================================================================
# Smoke Test Overrides (--smoke CLI flag, < 60s end-to-end on CUDA)
# ==============================================================================
SMOKE_CONFIG: dict[str, Any] = {
    "seeds": SMOKE_SEEDS,
    "openml_datasets": OPENML_DATASETS[:1],
    "noise_fractions": [0.0, 0.5, 1.0],
    "mlp_max_epochs": 5,
    "xgb_n_estimators": 50,
    "flappy_eval_episodes": 5,
    "flappy_target_samples": 1_500,
}


def get_serializable_config() -> dict[str, Any]:
    """Return a JSON-serializable snapshot of all experiment configurations."""
    return {
        "seeds": SEEDS,
        "splits": {
            "train": TRAIN_RATIO,
            "val": VAL_RATIO,
            "test": TEST_RATIO,
        },
        "openml": {
            "suite_id": OPENML_SUITE_ID,
            "datasets": OPENML_DATASETS,
            "max_samples": OPENML_MAX_SAMPLES,
            "noise_fractions": NOISE_FRACTIONS,
        },
        "hyperparameter_protocol": HYPERPARAMETER_PROTOCOL_NOTE,
        "models": {
            "decision_tree": DECISION_TREE_PARAMS,
            "xgboost": XGBOOST_PARAMS,
            "mlp": MLP_PARAMS,
            "tabpfn": TABPFN_PARAMS,
        },
        "flappy_bird": FLAPPY_CONFIG,
    }
