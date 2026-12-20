"""Shared utilities for deterministic seeding, CUDA memory management, logging, and I/O."""

from __future__ import annotations

import gc
import json
import logging
import os
import platform
import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:  # pragma: no cover - allows visualization on CPU-only/lightweight hosts
    torch = None  # type: ignore[assignment]

import config


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it does not exist and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_relative_posix(path: Path) -> str:
    """Serialize a Path relative to PROJECT_ROOT using POSIX slashes (portable metadata)."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(config.PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def setup_logger(name: str = "tia_project", level: int = logging.INFO) -> logging.Logger:
    """Configure and return a console logger with uniform formatting."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def set_all_seeds(seed: int) -> None:
    """Fix all relevant RNG seeds for full experimental reproducibility.

    Note: setting PYTHONHASHSEED at runtime only affects child subprocesses;
    export PYTHONHASHSEED before invoking Python for strict hash determinism.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(preferred: str = "cuda") -> str:
    """Return 'cuda' when preferred and available, otherwise 'cpu'."""
    if preferred == "cuda" and torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def clear_cuda_cache() -> None:
    """Explicitly release Python garbage and CUDA cached memory (critical on 8GB VRAM)."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def get_hardware_info() -> dict[str, Any]:
    """Collect GPU, PyTorch, and Python environment details for metadata logging."""
    cuda_available = bool(torch is not None and torch.cuda.is_available())
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "torch_version": torch.__version__ if torch is not None else None,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda if (torch is not None and cuda_available) else None,
        "gpu_name": torch.cuda.get_device_name(0) if (torch is not None and cuda_available) else None,
        "gpu_vram_mb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1)
            if (torch is not None and cuda_available)
            else None
        ),
    }
    return info


@contextmanager
def track_duration() -> Iterator[dict[str, float]]:
    """Context manager measuring wall-clock elapsed time in seconds."""
    result: dict[str, float] = {"elapsed_sec": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["elapsed_sec"] = round(time.perf_counter() - start, 4)


def save_json(data: Any, path: Path) -> None:
    """Serialize data to a pretty-printed UTF-8 JSON file."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=str)


def load_json(path: Path) -> Any:
    """Load JSON data from disk, returning an empty dict if the file does not exist."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_dataframe_csv(
    df: pd.DataFrame,
    path: Path,
    append: bool = False,
) -> None:
    """Save a DataFrame to CSV (optionally appending for incremental checkpointing)."""
    ensure_dir(path.parent)
    write_header = not (append and path.exists() and path.stat().st_size > 0)
    mode = "a" if append else "w"
    df.to_csv(path, mode=mode, header=write_header, index=False)


def update_experiment_metadata(
    section: str,
    payload: dict[str, Any],
    path: Path | None = None,
) -> dict[str, Any]:
    """Merge a named section into results/tables/experiment_metadata.json.

    Always ensures the static config snapshot and hardware info are present.
    """
    target_path = path or config.EXPERIMENT_METADATA_PATH
    metadata: dict[str, Any] = load_json(target_path) if target_path.exists() else {}
    if "config" not in metadata:
        metadata["config"] = config.get_serializable_config()
    if "hardware" not in metadata:
        metadata["hardware"] = get_hardware_info()
    metadata[section] = payload
    save_json(metadata, target_path)
    return metadata
