"""Inductive-bias stress tests for tabular & control benchmarks.

Implements the two core stress tests from Grinsztajn et al. (NeurIPS 2022):
  1. Uninformative Gaussian Noise Features: appends ceil(p * d) columns ~ N(0, 1).
  2. Orthogonal Rotation Invariance: applies X' = X_scaled @ R with R ~ O(d).

Provides both batch split transforms (for OpenML / offline training) and
stateful single-observation transforms (for live Flappy Bird inference).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import ortho_group
from sklearn.preprocessing import StandardScaler


@dataclass
class NoiseTestResult:
    """Outputs of applying uninformative Gaussian noise columns to splits."""

    noise_fraction: float
    n_features_orig: int
    n_noise_cols: int
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    X_train_scaled: np.ndarray | None = None
    X_val_scaled: np.ndarray | None = None
    X_test_scaled: np.ndarray | None = None


@dataclass
class RotationTestResult:
    """Outputs of applying a shared random orthogonal rotation R to scaled splits."""

    n_features: int
    rotation_matrix: np.ndarray
    X_train_rot: np.ndarray
    X_val_rot: np.ndarray
    X_test_rot: np.ndarray


def compute_noise_dim(n_features: int, noise_fraction: float) -> int:
    """Compute ceil(p * d) uninformative Gaussian columns for fraction p and dim d."""
    if noise_fraction < 0.0:
        raise ValueError(f"noise_fraction must be >= 0.0, got {noise_fraction}")
    if noise_fraction == 0.0:
        return 0
    return int(math.ceil(noise_fraction * n_features))


def apply_gaussian_noise_splits(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    *,
    noise_fraction: float | None = None,
    n_noise_cols: int | None = None,
    seed: int = 42,
    X_train_scaled: np.ndarray | None = None,
    X_val_scaled: np.ndarray | None = None,
    X_test_scaled: np.ndarray | None = None,
) -> NoiseTestResult:
    """Append i.i.d. N(0, 1) noise columns deterministically across train/val/test.

    When scaled splits are also provided (e.g. for MLP), the original features
    remain StandardScaler-scaled (fitted on X_train only) and the exact same
    N(0, 1) noise matrices are appended to both raw and scaled views.
    """
    X_tr = np.asarray(X_train, dtype=np.float32)
    X_v = np.asarray(X_val, dtype=np.float32)
    X_te = np.asarray(X_test, dtype=np.float32)
    n_features_orig = int(X_tr.shape[1])

    if n_noise_cols is None:
        if noise_fraction is None:
            raise ValueError("Specify either 'noise_fraction' or 'n_noise_cols'.")
        n_noise = compute_noise_dim(n_features_orig, noise_fraction)
        frac = float(noise_fraction)
    else:
        n_noise = int(n_noise_cols)
        if n_noise < 0:
            raise ValueError(f"n_noise_cols must be >= 0, got {n_noise}")
        frac = float(n_noise) / float(max(n_features_orig, 1))

    has_scaled = (
        X_train_scaled is not None
        and X_val_scaled is not None
        and X_test_scaled is not None
    )

    if n_noise == 0:
        return NoiseTestResult(
            noise_fraction=frac,
            n_features_orig=n_features_orig,
            n_noise_cols=0,
            X_train=X_tr.copy(),
            X_val=X_v.copy(),
            X_test=X_te.copy(),
            X_train_scaled=np.asarray(X_train_scaled, dtype=np.float32).copy() if has_scaled else None,
            X_val_scaled=np.asarray(X_val_scaled, dtype=np.float32).copy() if has_scaled else None,
            X_test_scaled=np.asarray(X_test_scaled, dtype=np.float32).copy() if has_scaled else None,
        )

    # Spawn 3 independent deterministic RNG streams for train, val, and test so
    # noise values are strictly i.i.d. N(0, 1) without cross-split coupling.
    ss = np.random.SeedSequence([int(seed), int(n_noise), int(n_features_orig)])
    rng_tr, rng_v, rng_te = [np.random.default_rng(child) for child in ss.spawn(3)]

    noise_tr = rng_tr.standard_normal((len(X_tr), n_noise), dtype=np.float32)
    noise_v = rng_v.standard_normal((len(X_v), n_noise), dtype=np.float32)
    noise_te = rng_te.standard_normal((len(X_te), n_noise), dtype=np.float32)

    X_tr_noisy = np.hstack([X_tr, noise_tr]).astype(np.float32)
    X_v_noisy = np.hstack([X_v, noise_v]).astype(np.float32)
    X_te_noisy = np.hstack([X_te, noise_te]).astype(np.float32)

    if has_scaled:
        X_tr_s = np.hstack([np.asarray(X_train_scaled, dtype=np.float32), noise_tr]).astype(np.float32)
        X_v_s = np.hstack([np.asarray(X_val_scaled, dtype=np.float32), noise_v]).astype(np.float32)
        X_te_s = np.hstack([np.asarray(X_test_scaled, dtype=np.float32), noise_te]).astype(np.float32)
    else:
        X_tr_s, X_v_s, X_te_s = None, None, None

    return NoiseTestResult(
        noise_fraction=frac,
        n_features_orig=n_features_orig,
        n_noise_cols=n_noise,
        X_train=X_tr_noisy,
        X_val=X_v_noisy,
        X_test=X_te_noisy,
        X_train_scaled=X_tr_s,
        X_val_scaled=X_v_s,
        X_test_scaled=X_te_s,
    )


def generate_orthogonal_matrix(dim: int, seed: int) -> np.ndarray:
    """Sample a random orthogonal matrix R in O(dim) via scipy.stats.ortho_group."""
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if dim == 1:
        return np.ones((1, 1), dtype=np.float32)
    R = np.asarray(ortho_group.rvs(dim=dim, random_state=int(seed)), dtype=np.float32)
    return R


def apply_orthogonal_rotation_splits(
    X_train_scaled: np.ndarray,
    X_val_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    seed: int = 42,
) -> RotationTestResult:
    """Apply the same random orthogonal rotation X' = X_scaled @ R to train, val, and test.

    Expects inputs already scaled with a StandardScaler fitted exclusively on X_train.
    """
    X_tr_s = np.asarray(X_train_scaled, dtype=np.float32)
    X_v_s = np.asarray(X_val_scaled, dtype=np.float32)
    X_te_s = np.asarray(X_test_scaled, dtype=np.float32)
    dim = int(X_tr_s.shape[1])

    R = generate_orthogonal_matrix(dim=dim, seed=seed)
    X_tr_rot = (X_tr_s @ R).astype(np.float32)
    X_v_rot = (X_v_s @ R).astype(np.float32)
    X_te_rot = (X_te_s @ R).astype(np.float32)

    return RotationTestResult(
        n_features=dim,
        rotation_matrix=R,
        X_train_rot=X_tr_rot,
        X_val_rot=X_v_rot,
        X_test_rot=X_te_rot,
    )


# ==============================================================================
# Live Control Inference Helpers (reused in Etapa 4: Flappy Bird)
# ==============================================================================
class GaussianNoiseLiveTransform:
    """Appends N(0, 1) noise features to single live observations s_t."""

    def __init__(
        self,
        n_noise_cols: int,
        seed: int = 42,
        scaler: StandardScaler | None = None,
    ) -> None:
        self.n_noise_cols = int(n_noise_cols)
        self.scaler = scaler
        self._mean: np.ndarray | None = (
            np.asarray(scaler.mean_, dtype=np.float32) if scaler is not None else None
        )
        self._scale: np.ndarray | None = (
            np.asarray(scaler.scale_, dtype=np.float32) if scaler is not None else None
        )
        self.rng = np.random.default_rng(int(seed))

    def transform(self, obs: np.ndarray) -> np.ndarray:
        """Transform a single 1D observation (d,) into a 2D array (1, d + n_noise_cols)."""
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        if self._mean is not None and self._scale is not None:
            x = ((x - self._mean) / self._scale).astype(np.float32)
        if self.n_noise_cols <= 0:
            return x
        noise = self.rng.standard_normal((1, self.n_noise_cols), dtype=np.float32)
        return np.hstack([x, noise]).astype(np.float32)


class OrthogonalRotationLiveTransform:
    """Applies training-fitted StandardScaler followed by fixed rotation R to s_t."""

    def __init__(self, scaler: StandardScaler, rotation_matrix: np.ndarray) -> None:
        self.scaler = scaler
        self._mean = np.asarray(scaler.mean_, dtype=np.float32)
        self._scale = np.asarray(scaler.scale_, dtype=np.float32)
        self.rotation_matrix = np.asarray(rotation_matrix, dtype=np.float32)

    def transform(self, obs: np.ndarray) -> np.ndarray:
        """Transform a single 1D observation (d,) into rotated (1, d) features."""
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        x_scaled = ((x - self._mean) / self._scale).astype(np.float32)
        return (x_scaled @ self.rotation_matrix).astype(np.float32)
