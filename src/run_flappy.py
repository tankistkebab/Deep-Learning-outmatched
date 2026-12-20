"""Flappy Bird Behavioral Cloning benchmark: pruning Pareto curve, live eval & stress tests.

Implements Stage 4 evaluation for the TIA 2026 project:
  1. Loads `results/flappy_dataset.csv` and performs a leak-free stratified 70/15/15 split
     (StandardScaler fitted strictly on X_train).
  2. Trains DT (Unpruned), 6 DT (Pruned) complexity levels (spanning the Pareto frontier,
     including the validation-optimal ccp_alpha), XGBoost (CUDA), and MLP (PyTorch CUDA).
  3. Evaluates offline metrics on X_test (Accuracy, Macro-F1, Balanced Accuracy, ROC-AUC).
  4. Evaluates every model live in `FlappyBird-v0` over 50 fixed-seed episodes (5 in --smoke),
     recording pipes passed (mean ± std, median, min, max) and complexity (nodes/params).
  5. Runs Live Stress Tests (+10 Gaussian N(0, 1) noise columns and orthogonal rotation
     X' = X_scaled @ R) using the stateful live transforms in `src/stress_tests.py`.
  6. Saves incremental checkpoints to `results/tables/flappy_*.csv` (with resume support)
     and updates `results/tables/experiment_metadata.json`.

Usage:
    python -m src.run_flappy --smoke
    python -m src.run_flappy
    python -m src.run_flappy --overwrite
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import flappy_bird_gymnasium  # noqa: F401  # Registers FlappyBird-v0 with Gymnasium
import gymnasium as gym
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from tqdm import tqdm

import config
from src.flappy_collect import FLAPPY_FEATURE_NAMES, heuristic_expert_action
from src.models import BaseTabularModel, MLPModel, PrunedDecisionTreeModel, XGBoostModel
from src.stress_tests import (
    GaussianNoiseLiveTransform,
    OrthogonalRotationLiveTransform,
    apply_gaussian_noise_splits,
    apply_orthogonal_rotation_splits,
)
from src.utils import (
    clear_cuda_cache,
    ensure_dir,
    save_dataframe_csv,
    set_all_seeds,
    setup_logger,
    to_relative_posix,
    track_duration,
    update_experiment_metadata,
)

logger = setup_logger(__name__)

# Fixed base seed for live evaluation episodes so every model/condition sees identical pipes.
EVAL_EPISODE_BASE_SEED: int = 2000


# ==============================================================================
# Data Loading & Leak-Free Splitting
# ==============================================================================
def load_and_split_flappy_data(
    dataset_path: Path,
    seed: int = 42,
    split_mode: str = "episode",
) -> dict[str, Any]:
    """Load Flappy Bird BC CSV and create 70/15/15 splits with train-only StandardScaler.

    When `split_mode="episode"` (default for future leak-free reruns) and `episode_id`
    contains >= 5 distinct episodes, splits by episode via GroupShuffleSplit so adjacent
    temporal frames never leak across train/val/test. Pass `split_mode="frame"` to
    reproduce the original stratified frame-level split.
    """
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Flappy dataset not found at {dataset_path}. Run `python -m src.flappy_collect` first."
        )

    df = pd.DataFrame(pd.read_csv(dataset_path))
    missing_cols = [c for c in [*FLAPPY_FEATURE_NAMES, "action"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in {dataset_path}: {missing_cols}")

    if df[[*FLAPPY_FEATURE_NAMES, "action"]].isna().any().any():
        raise ValueError(f"Found NaN values in {dataset_path}; expected clean collected frames.")

    X = df[FLAPPY_FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = df["action"].to_numpy(dtype=np.int64)

    val_test_ratio = config.VAL_RATIO + config.TEST_RATIO
    rel_test_ratio = config.TEST_RATIO / val_test_ratio

    use_episode_split = (
        split_mode == "episode"
        and "episode_id" in df.columns
        and int(df["episode_id"].nunique()) >= 5
    )
    if use_episode_split:
        groups = df["episode_id"].to_numpy(dtype=np.int64)
        gss1 = GroupShuffleSplit(n_splits=1, test_size=val_test_ratio, random_state=seed)
        train_idx, temp_idx = next(gss1.split(X, y, groups=groups))
        X_train, y_train = X[train_idx], y[train_idx]
        X_temp, y_temp, groups_temp = X[temp_idx], y[temp_idx], groups[temp_idx]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test_ratio, random_state=seed)
        val_rel, test_rel = next(gss2.split(X_temp, y_temp, groups=groups_temp))
        X_val, y_val = X_temp[val_rel], y_temp[val_rel]
        X_test, y_test = X_temp[test_rel], y_temp[test_rel]
        actual_split_mode = "episode_grouped"
    else:
        if split_mode == "episode":
            logger.warning(
                "Requested episode-grouped split, but fewer than 5 distinct episode_id groups "
                "were found; falling back to stratified frame-level split."
            )
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=val_test_ratio,
            stratify=y,
            random_state=seed,
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=rel_test_ratio,
            stratify=y_temp,
            random_state=seed,
        )
        actual_split_mode = "frame_stratified"

    # Fit StandardScaler strictly on X_train to guarantee zero data leakage.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    logger.info(
        "Loaded Flappy dataset (%d rows, %d features, split=%s): train=%d, val=%d, test=%d | "
        "flap_rate(train)=%.2f%%, (val)=%.2f%%, (test)=%.2f%%",
        len(y),
        X.shape[1],
        actual_split_mode,
        len(y_train),
        len(y_val),
        len(y_test),
        100.0 * float(y_train.mean()),
        100.0 * float(y_val.mean()),
        100.0 * float(y_test.mean()),
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "X_train_scaled": X_train_scaled,
        "X_val_scaled": X_val_scaled,
        "X_test_scaled": X_test_scaled,
        "scaler": scaler,
        "split_mode": actual_split_mode,
    }


# ==============================================================================
# Offline Metrics & Fast Single-Observation Live Wrapper
# ==============================================================================
def compute_offline_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_pos: np.ndarray,
) -> dict[str, float]:
    """Compute binary offline metrics suited for imbalanced Behavioral Cloning."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob_pos))
    except ValueError:
        roc_auc = float("nan")
    return {
        "test_accuracy": round(acc, 6),
        "test_macro_f1": round(macro_f1, 6),
        "test_balanced_accuracy": round(bal_acc, 6),
        "test_roc_auc": round(roc_auc, 6),
    }


def _extract_fused_mlp_layers(net: nn.Module) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    """Fuse eval-mode Sequential(Linear, [BatchNorm1d], ReLU, [Dropout], ..., Linear) into NumPy."""
    seq = getattr(net, "net", None)
    if not isinstance(seq, nn.Sequential):
        return []

    modules = list(seq.children())
    layers: list[tuple[np.ndarray, np.ndarray, bool]] = []
    i = 0
    while i < len(modules):
        mod = modules[i]
        if isinstance(mod, nn.Linear):
            W = mod.weight.detach().cpu().numpy().astype(np.float32)  # (out, in)
            b = (
                mod.bias.detach().cpu().numpy().astype(np.float32)
                if mod.bias is not None
                else np.zeros(W.shape[0], dtype=np.float32)
            )
            i += 1
            if i < len(modules) and isinstance(modules[i], nn.BatchNorm1d):
                bn = modules[i]
                assert isinstance(bn, nn.BatchNorm1d)
                assert bn.running_mean is not None and bn.running_var is not None
                mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
                var = bn.running_var.detach().cpu().numpy().astype(np.float32)
                gamma = (
                    bn.weight.detach().cpu().numpy().astype(np.float32)
                    if bn.weight is not None
                    else np.ones_like(mean)
                )
                beta = (
                    bn.bias.detach().cpu().numpy().astype(np.float32)
                    if bn.bias is not None
                    else np.zeros_like(mean)
                )
                scale = gamma / np.sqrt(var + float(bn.eps))
                W = W * scale[:, None]
                b = (b - mean) * scale + beta
                i += 1
            apply_relu = False
            if i < len(modules) and isinstance(modules[i], nn.ReLU):
                apply_relu = True
                i += 1
            if i < len(modules) and isinstance(modules[i], nn.Dropout):
                i += 1
            layers.append((W.T.copy(), b.copy(), apply_relu))
        else:
            return []
    return layers


class _FastSingleStepPolicy:
    """Low-overhead single-observation inference adapter for live Flappy Bird rollouts.

    Eliminates per-frame DMatrix allocation (XGBoost), sklearn validation overhead (DT),
    and PyTorch batch_size=1 dispatch overhead (MLP fused Linear+BN NumPy forward),
    while verifying equivalence against `model.predict(X)` on held-out test samples.
    """

    def __init__(self, model: BaseTabularModel, verify_X: np.ndarray | None = None) -> None:
        self._model = model
        self._mode: str = "generic"
        self._dt_tree: Any = None
        self._xgb_cpu_booster: xgb.Booster | None = None
        self._xgb_iter_range: tuple[int, int] | None = None
        self._mlp_layers: list[tuple[np.ndarray, np.ndarray, bool]] = []

        if isinstance(model, PrunedDecisionTreeModel) and model.model is not None:
            self._mode = "dt"
            self._dt_tree = model.model.tree_
        elif isinstance(model, XGBoostModel) and model.model is not None:
            self._mode = "xgb"
            raw_bytes = model.model.get_booster().save_raw(raw_format="ubj")
            cpu_booster = xgb.Booster()
            cpu_booster.load_model(raw_bytes)
            cpu_booster.set_param({"device": "cpu", "nthread": 1})
            self._xgb_cpu_booster = cpu_booster
            best_iter = getattr(model.model, "best_iteration", None)
            self._xgb_iter_range = (0, int(best_iter) + 1) if best_iter is not None else None
        elif isinstance(model, MLPModel) and model.net is not None:
            fused = _extract_fused_mlp_layers(model.net)
            if fused:
                self._mode = "mlp_numpy"
                self._mlp_layers = fused

        if verify_X is not None and len(verify_X) > 0:
            sample = np.asarray(verify_X[:128], dtype=np.float32)
            ref_preds = model.predict(sample)
            fast_preds = np.array(
                [self.predict_action(sample[i : i + 1]) for i in range(len(sample))],
                dtype=np.int64,
            )
            mismatch = float(np.mean(ref_preds != fast_preds))
            if mismatch > 0.0:
                logger.warning(
                    "Fast single-step adapter differed from batch predict on %.2f%% of rows for %s; "
                    "falling back to generic predict().",
                    100.0 * mismatch,
                    model.name,
                )
                self._mode = "generic"

    def predict_action(self, x_2d: np.ndarray) -> int:
        """Predict binary action {0, 1} for a single (1, d) float32 feature array."""
        if self._mode == "dt" and self._dt_tree is not None:
            vals = self._dt_tree.predict(x_2d)
            return 1 if float(vals[0, 1]) >= float(vals[0, 0]) else 0

        if self._mode == "xgb" and self._xgb_cpu_booster is not None:
            if self._xgb_iter_range is not None:
                p = self._xgb_cpu_booster.inplace_predict(x_2d, iteration_range=self._xgb_iter_range)
            else:
                p = self._xgb_cpu_booster.inplace_predict(x_2d)
            return 1 if float(p[0]) >= 0.5 else 0

        if self._mode == "mlp_numpy" and self._mlp_layers:
            h = x_2d[0]
            for W_t, b, apply_relu in self._mlp_layers:
                h = h @ W_t + b
                if apply_relu:
                    np.maximum(h, 0.0, out=h)
            return 1 if float(h[0]) >= 0.0 else 0

        return int(self._model.predict(x_2d)[0])


def evaluate_policy_live(
    action_fn_factory: Callable[[int], Callable[[np.ndarray], int]],
    eval_seeds: list[int],
    max_steps: int,
    desc: str = "Live eval",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run a policy live in FlappyBird-v0 across fixed episode seeds.

    `action_fn_factory(episode_seed)` returns a callable `obs -> action` configured
    for that episode (allowing per-episode deterministic noise streams).
    """
    scores: list[int] = []
    steps_list: list[int] = []
    episode_rows: list[dict[str, Any]] = []

    with track_duration() as timer:
        for ep_idx, ep_seed in enumerate(tqdm(eval_seeds, desc=desc, leave=False)):
            env = gym.make(
                config.FLAPPY_CONFIG["env_id"],
                use_lidar=config.FLAPPY_CONFIG["use_lidar"],
            )
            policy_fn = action_fn_factory(ep_seed)
            try:
                obs, _ = env.reset(seed=ep_seed)
                score = 0
                steps = 0
                while steps < max_steps:
                    action = policy_fn(obs)
                    obs, _, terminated, truncated, info = env.step(action)
                    steps += 1
                    score = int(info.get("score", score))
                    if terminated or truncated:
                        break
                scores.append(score)
                steps_list.append(steps)
                episode_rows.append(
                    {
                        "episode_idx": ep_idx,
                        "episode_seed": ep_seed,
                        "score": score,
                        "steps": steps,
                    }
                )
            finally:
                env.close()

    scores_arr = np.asarray(scores, dtype=np.float64)
    summary = {
        "n_episodes": len(eval_seeds),
        "live_score_mean": round(float(scores_arr.mean()), 3),
        "live_score_std": round(float(scores_arr.std(ddof=1)) if len(scores_arr) > 1 else 0.0, 3),
        "live_score_median": round(float(np.median(scores_arr)), 3),
        "live_score_min": int(scores_arr.min()),
        "live_score_max": int(scores_arr.max()),
        "live_steps_mean": round(float(np.mean(steps_list)), 1),
        "live_eval_time_sec": timer["elapsed_sec"],
    }
    return summary, episode_rows


# ==============================================================================
# Pareto Pruning Level Selection (Strictly on Train/Val, Zero Test Leakage)
# ==============================================================================
def select_pareto_pruned_trees(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_levels: int = 6,
    seed: int = 42,
    max_alpha_candidates: int = 60,
    n_path_samples: int = 80,
    pruning_metric: str = "macro_f1",
) -> tuple[PrunedDecisionTreeModel, list[tuple[str, PrunedDecisionTreeModel, bool]]]:
    """Train DT_Unpruned and select `n_levels` pruned DTs spanning the Pareto curve.

    Uses `cost_complexity_pruning_path` strictly on `(X_train, y_train)` and selects
    the validation-optimal tree strictly on `(X_val, y_val)`. The remaining
    `n_levels - 1` levels are chosen to span log-spaced node counts from compact
    trees (~15-30 nodes) up to ~80% of the unpruned tree size, guaranteeing a
    well-resolved Pareto frontier without touching `X_test`.
    """
    dt_unpruned = PrunedDecisionTreeModel(seed=seed, fixed_ccp_alpha=0.0)
    dt_unpruned.fit(X_train, y_train)
    unpruned_nodes = dt_unpruned.node_count

    dt_val_opt = PrunedDecisionTreeModel(
        seed=seed,
        max_alpha_candidates=max_alpha_candidates,
        pruning_metric=pruning_metric,
    )
    dt_val_opt.fit(X_train, y_train, X_val, y_val)
    val_opt_nodes = dt_val_opt.node_count
    val_opt_alpha = dt_val_opt.best_ccp_alpha

    assert dt_unpruned.model is not None
    path = dt_unpruned.model.cost_complexity_pruning_path(X_train, y_train)
    raw_alphas = np.unique(np.clip(path.ccp_alphas, 0.0, None))
    if len(raw_alphas) > 1:
        raw_alphas = raw_alphas[:-1]

    if len(raw_alphas) > n_path_samples:
        idx = np.unique(np.linspace(0, len(raw_alphas) - 1, n_path_samples, dtype=int))
        cand_alphas = raw_alphas[idx]
    else:
        cand_alphas = raw_alphas

    upper_cap = max(25, int(0.82 * unpruned_nodes))
    candidates: list[tuple[float, int]] = []
    seen_nodes: set[int] = {unpruned_nodes, val_opt_nodes}
    for alpha in cand_alphas:
        if alpha <= 0.0:
            continue
        clf = DecisionTreeClassifier(
            criterion=config.DECISION_TREE_PARAMS["criterion"],
            max_depth=config.DECISION_TREE_PARAMS["max_depth"],
            min_samples_split=config.DECISION_TREE_PARAMS["min_samples_split"],
            min_samples_leaf=config.DECISION_TREE_PARAMS["min_samples_leaf"],
            ccp_alpha=float(alpha),
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        n_nodes = int(clf.tree_.node_count)
        if 9 <= n_nodes <= upper_cap and n_nodes not in seen_nodes:
            candidates.append((float(alpha), n_nodes))
            seen_nodes.add(n_nodes)

    n_extra = max(0, n_levels - 1)
    selected_extra: list[tuple[float, int]] = []
    if candidates and n_extra > 0:
        min_nodes = max(9, min(n for _, n in candidates))
        max_nodes = max(n for _, n in candidates)
        target_grid = np.geomspace(min_nodes, max_nodes, num=n_extra)

        remaining = list(candidates)
        for target in target_grid:
            if not remaining:
                break
            best_i = int(np.argmin([abs(np.log(n) - np.log(target)) for _, n in remaining]))
            selected_extra.append(remaining.pop(best_i))

    pruned_entries: list[tuple[int, float, PrunedDecisionTreeModel, bool]] = [
        (val_opt_nodes, val_opt_alpha, dt_val_opt, True)
    ]
    for alpha, _ in selected_extra:
        m = PrunedDecisionTreeModel(seed=seed, fixed_ccp_alpha=alpha)
        m.fit(X_train, y_train)
        pruned_entries.append((m.node_count, alpha, m, False))

    pruned_entries.sort(key=lambda item: item[0])

    labeled_pruned: list[tuple[str, PrunedDecisionTreeModel, bool]] = []
    for level_idx, (n_nodes, _, m, is_opt) in enumerate(pruned_entries, start=1):
        tag = f"DT_Pruned_L{level_idx}_{n_nodes}n" + ("_ValOpt" if is_opt else "")
        labeled_pruned.append((tag, m, is_opt))

    logger.info(
        "Selected DT Pareto suite: Unpruned=%d nodes | Pruned levels=%s (ValOpt=%d nodes, alpha=%.6g)",
        unpruned_nodes,
        [(tag, m.node_count) for tag, m, _ in labeled_pruned],
        val_opt_nodes,
        val_opt_alpha,
    )
    return dt_unpruned, labeled_pruned


# ==============================================================================
# Helper: Model Complexity Extraction & Live Policy Factories
# ==============================================================================
def get_model_complexity(model: BaseTabularModel) -> tuple[int, str, int, float]:
    """Return (complexity_value, complexity_unit, tree_depth_or_layers, ccp_alpha_or_0)."""
    if isinstance(model, PrunedDecisionTreeModel):
        depth = int(model.model.get_depth()) if model.model is not None else 0
        return model.node_count, "nodes", depth, float(model.best_ccp_alpha)
    if isinstance(model, XGBoostModel):
        return model.node_count, "nodes", int(model.params["max_depth"]), 0.0
    if isinstance(model, MLPModel):
        return model.param_count, "params", len(model.params["hidden_dims"]), 0.0
    return 0, "unknown", 0, 0.0


def make_clean_policy_factory(
    fast_policy: _FastSingleStepPolicy,
    scaler: StandardScaler | None,
) -> Callable[[int], Callable[[np.ndarray], int]]:
    """Build an episode-seed -> action_fn factory for clean live Flappy Bird evaluation."""

    def factory(_ep_seed: int) -> Callable[[np.ndarray], int]:
        if scaler is not None:
            mean = np.asarray(scaler.mean_, dtype=np.float32)
            scale = np.asarray(scaler.scale_, dtype=np.float32)

            def act_scaled(obs: np.ndarray) -> int:
                x = ((np.asarray(obs, dtype=np.float32) - mean) / scale).reshape(1, -1)
                return fast_policy.predict_action(x)

            return act_scaled

        def act_raw(obs: np.ndarray) -> int:
            x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
            return fast_policy.predict_action(x)

        return act_raw

    return factory


def make_noise_policy_factory(
    fast_policy: _FastSingleStepPolicy,
    n_noise_cols: int,
    scaler: StandardScaler | None,
) -> Callable[[int], Callable[[np.ndarray], int]]:
    """Build an episode-seed -> action_fn factory using GaussianNoiseLiveTransform."""

    def factory(ep_seed: int) -> Callable[[np.ndarray], int]:
        live_tx = GaussianNoiseLiveTransform(
            n_noise_cols=n_noise_cols,
            seed=ep_seed,
            scaler=scaler,
        )

        def act(obs: np.ndarray) -> int:
            x = live_tx.transform(obs)
            return fast_policy.predict_action(x)

        return act

    return factory


def make_rotation_policy_factory(
    fast_policy: _FastSingleStepPolicy,
    scaler: StandardScaler,
    rotation_matrix: np.ndarray,
) -> Callable[[int], Callable[[np.ndarray], int]]:
    """Build an episode-seed -> action_fn factory using OrthogonalRotationLiveTransform."""
    live_tx = OrthogonalRotationLiveTransform(scaler=scaler, rotation_matrix=rotation_matrix)

    def factory(_ep_seed: int) -> Callable[[np.ndarray], int]:
        def act(obs: np.ndarray) -> int:
            x = live_tx.transform(obs)
            return fast_policy.predict_action(x)

        return act

    return factory


# ==============================================================================
# Main Benchmark Runner (with Checkpointing & Resume Support)
# ==============================================================================
def run_flappy_benchmark(
    smoke: bool = False,
    episodes_override: int | None = None,
    seed: int = 42,
    dataset_path: Path = config.FLAPPY_DATASET_PATH,
    overwrite: bool = False,
    split_mode: str = "episode",
    dt_pruning_metric: str = "macro_f1",
) -> dict[str, pd.DataFrame]:
    """Execute the full Flappy Bird BC Pareto + Live Stress Test benchmark."""
    set_all_seeds(seed)
    ensure_dir(config.TABLES_DIR)

    n_episodes = (
        episodes_override
        if episodes_override is not None
        else (
            int(config.SMOKE_CONFIG["flappy_eval_episodes"])
            if smoke
            else int(config.FLAPPY_CONFIG["eval_episodes"])
        )
    )
    max_steps = 2_000 if smoke else int(config.FLAPPY_CONFIG["max_steps_per_episode"])
    n_noise_cols = int(config.FLAPPY_CONFIG["stress_noise_cols"])
    n_pruning_levels = int(config.FLAPPY_CONFIG["pruning_curve_levels"])
    dt_alpha_candidates = 15 if smoke else 60
    dt_path_samples = 25 if smoke else 80
    eval_seeds = [EVAL_EPISODE_BASE_SEED + i for i in range(n_episodes)]

    xgb_overrides: dict[str, Any] = (
        {"n_estimators": int(config.SMOKE_CONFIG["xgb_n_estimators"])} if smoke else {}
    )
    mlp_overrides: dict[str, Any] = (
        {"max_epochs": int(config.SMOKE_CONFIG["mlp_max_epochs"])} if smoke else {}
    )

    prefix = "flappy_smoke_" if smoke else "flappy_"
    pareto_csv = config.TABLES_DIR / f"{prefix}pareto.csv"
    stress_csv = config.TABLES_DIR / f"{prefix}stress_tests.csv"
    episodes_csv = config.TABLES_DIR / f"{prefix}episodes_raw.csv"

    logger.info(
        "=== Starting Flappy Bird Benchmark (smoke=%s, episodes=%d, seed=%d, split=%s, dt_metric=%s, overwrite=%s) ===",
        smoke,
        n_episodes,
        seed,
        split_mode,
        dt_pruning_metric,
        overwrite,
    )

    splits = load_and_split_flappy_data(
        dataset_path=dataset_path,
        seed=seed,
        split_mode=split_mode,
    )
    X_train, X_val, X_test = splits["X_train"], splits["X_val"], splits["X_test"]
    y_train, y_val, y_test = splits["y_train"], splits["y_val"], splits["y_test"]
    X_train_s, X_val_s, X_test_s = (
        splits["X_train_scaled"],
        splits["X_val_scaled"],
        splits["X_test_scaled"],
    )
    scaler: StandardScaler = splits["scaler"]

    # Load existing checkpoints unless smoke or --overwrite.
    pareto_rows: list[dict[str, Any]] = []
    stress_rows: list[dict[str, Any]] = []
    all_episode_rows: list[dict[str, Any]] = []
    if not smoke and not overwrite:
        if pareto_csv.exists():
            pareto_rows = pd.DataFrame(pd.read_csv(pareto_csv)).to_dict(orient="records")
        if stress_csv.exists():
            stress_rows = pd.DataFrame(pd.read_csv(stress_csv)).to_dict(orient="records")
        if episodes_csv.exists():
            all_episode_rows = pd.DataFrame(pd.read_csv(episodes_csv)).to_dict(orient="records")
        if pareto_rows or stress_rows:
            logger.info(
                "Resuming from existing checkpoints: %d pareto rows, %d stress rows, %d episode rows.",
                len(pareto_rows),
                len(stress_rows),
                len(all_episode_rows),
            )

    completed_pareto_models: set[str] = {str(r["model"]) for r in pareto_rows}
    completed_stress_keys: set[tuple[str, str]] = {
        (str(r["condition"]), str(r["model"])) for r in stress_rows
    }
    clean_baseline_map: dict[str, dict[str, Any]] = {
        str(r["model"]): r for r in stress_rows if str(r["condition"]) == "clean"
    }

    def checkpoint() -> None:
        if pareto_rows:
            save_dataframe_csv(pd.DataFrame(pareto_rows), pareto_csv, append=False)
        if stress_rows:
            save_dataframe_csv(pd.DataFrame(stress_rows), stress_csv, append=False)
        if all_episode_rows:
            save_dataframe_csv(pd.DataFrame(all_episode_rows), episodes_csv, append=False)

    with track_duration() as total_timer:
        # ------------------------------------------------------------------
        # 0. Heuristic Expert Reference on the exact same eval_seeds
        # ------------------------------------------------------------------
        if ("clean", "HeuristicExpert") not in completed_stress_keys:
            logger.info("Evaluating Heuristic Expert reference over %d episodes...", n_episodes)
            expert_live, expert_ep_rows = evaluate_policy_live(
                action_fn_factory=lambda _s: heuristic_expert_action,
                eval_seeds=eval_seeds,
                max_steps=max_steps,
                desc="Expert (clean)",
            )
            for r in expert_ep_rows:
                all_episode_rows.append({"condition": "clean", "model": "HeuristicExpert", **r})
            expert_summary_row = {
                "condition": "clean",
                "model": "HeuristicExpert",
                "model_family": "Expert",
                "complexity": 0,
                "complexity_unit": "rules",
                "fit_time_sec": 0.0,
                "test_accuracy": 1.0,
                "test_macro_f1": 1.0,
                "test_balanced_accuracy": 1.0,
                "test_roc_auc": 1.0,
                **expert_live,
            }
            stress_rows.append(expert_summary_row)
            completed_stress_keys.add(("clean", "HeuristicExpert"))
            checkpoint()
            logger.info(
                "HeuristicExpert (clean): live=%.2f ± %.2f (median=%.1f, min=%d, max=%d)",
                expert_live["live_score_mean"],
                expert_live["live_score_std"],
                expert_live["live_score_median"],
                expert_live["live_score_min"],
                expert_live["live_score_max"],
            )
        else:
            logger.info("Skipping HeuristicExpert (clean) — already in checkpoint.")

        # ------------------------------------------------------------------
        # 1. Clean Environment: Pareto Pruning Curve + XGBoost + MLP
        # ------------------------------------------------------------------
        expected_pareto_count = n_pruning_levels + 3  # 6 pruned + unpruned + XGBoost + MLP
        if len(completed_pareto_models) < expected_pareto_count:
            logger.info("--- Part 1: Clean Environment (DT Pareto Curve + XGBoost + MLP) ---")
            dt_unpruned, pruned_suite = select_pareto_pruned_trees(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                n_levels=n_pruning_levels,
                seed=seed,
                max_alpha_candidates=dt_alpha_candidates,
                n_path_samples=dt_path_samples,
                pruning_metric=dt_pruning_metric,
            )

            clean_models: list[tuple[str, str, BaseTabularModel, bool]] = []
            for label, dt_m, is_opt in pruned_suite:
                clean_models.append((label, "DecisionTree_Pruned", dt_m, is_opt))
            clean_models.append(("DT_Unpruned", "DecisionTree_Unpruned", dt_unpruned, False))

            if "XGBoost" not in completed_pareto_models:
                xgb_clean = XGBoostModel(seed=seed, **xgb_overrides)
                xgb_clean.fit(X_train, y_train, X_val, y_val)
                clean_models.append(("XGBoost", "XGBoost", xgb_clean, False))

            if "MLP" not in completed_pareto_models:
                mlp_clean = MLPModel(seed=seed, **mlp_overrides)
                mlp_clean.fit(X_train_s, y_train, X_val_s, y_val)
                clean_models.append(("MLP", "MLP", mlp_clean, False))

            for model_label, family, model_obj, is_val_opt in clean_models:
                if model_label in completed_pareto_models:
                    model_obj.cleanup()
                    continue

                X_te_eval = X_test_s if model_obj.requires_scaling else X_test
                probs = model_obj.predict_proba(X_te_eval)
                preds = (probs[:, 1] >= 0.5).astype(np.int64)
                offline = compute_offline_metrics(y_test, preds, probs[:, 1])

                fast_pol = _FastSingleStepPolicy(model_obj, verify_X=X_te_eval)
                live_stats, ep_rows = evaluate_policy_live(
                    action_fn_factory=make_clean_policy_factory(
                        fast_pol,
                        scaler=scaler if model_obj.requires_scaling else None,
                    ),
                    eval_seeds=eval_seeds,
                    max_steps=max_steps,
                    desc=f"{model_label} (clean)",
                )

                comp_val, comp_unit, depth_val, alpha_val = get_model_complexity(model_obj)
                pareto_row = {
                    "model": model_label,
                    "model_family": family,
                    "is_val_optimal": bool(is_val_opt),
                    "complexity": comp_val,
                    "complexity_unit": comp_unit,
                    "tree_depth_or_layers": depth_val,
                    "ccp_alpha": round(alpha_val, 8),
                    "fit_time_sec": model_obj.fit_time_sec,
                    **offline,
                    **live_stats,
                }
                pareto_rows.append(pareto_row)
                completed_pareto_models.add(model_label)

                for r in ep_rows:
                    all_episode_rows.append({"condition": "clean", "model": model_label, **r})

                canonical_name: str | None = None
                if model_label == "DT_Unpruned":
                    canonical_name = "DT_Unpruned"
                elif is_val_opt:
                    canonical_name = "DT_Pruned"
                elif model_label in ("XGBoost", "MLP"):
                    canonical_name = model_label

                if canonical_name is not None and ("clean", canonical_name) not in completed_stress_keys:
                    stress_clean_row = {
                        "condition": "clean",
                        "model": canonical_name,
                        "model_family": family,
                        "complexity": comp_val,
                        "complexity_unit": comp_unit,
                        "fit_time_sec": model_obj.fit_time_sec,
                        **offline,
                        **live_stats,
                    }
                    stress_rows.append(stress_clean_row)
                    completed_stress_keys.add(("clean", canonical_name))
                    clean_baseline_map[canonical_name] = stress_clean_row

                logger.info(
                    "[Clean] %-26s | comp=%6d %-6s | off_acc=%.4f F1=%.4f bal=%.4f | "
                    "live=%.2f ± %.2f (med=%.1f, max=%d)",
                    model_label,
                    comp_val,
                    comp_unit,
                    offline["test_accuracy"],
                    offline["test_macro_f1"],
                    offline["test_balanced_accuracy"],
                    live_stats["live_score_mean"],
                    live_stats["live_score_std"],
                    live_stats["live_score_median"],
                    live_stats["live_score_max"],
                )

                model_obj.cleanup()
                clear_cuda_cache()
                checkpoint()
        else:
            logger.info("Skipping Part 1 (Clean Pareto Curve) — all %d models in checkpoint.", len(completed_pareto_models))

        # ------------------------------------------------------------------
        # 2. Live Stress Test 1: +10 Gaussian Noise Columns N(0, 1)
        # ------------------------------------------------------------------
        stress_model_specs: list[tuple[str, str, Callable[[], BaseTabularModel]]] = [
            (
                "DT_Unpruned",
                "DecisionTree_Unpruned",
                lambda: PrunedDecisionTreeModel(seed=seed, fixed_ccp_alpha=0.0),
            ),
            (
                "DT_Pruned",
                "DecisionTree_Pruned",
                lambda: PrunedDecisionTreeModel(
                    seed=seed,
                    max_alpha_candidates=dt_alpha_candidates,
                    pruning_metric=dt_pruning_metric,
                ),
            ),
            ("XGBoost", "XGBoost", lambda: XGBoostModel(seed=seed, **xgb_overrides)),
            ("MLP", "MLP", lambda: MLPModel(seed=seed, **mlp_overrides)),
        ]

        noise_cond = f"noise_+{n_noise_cols}"
        if any((noise_cond, m_name) not in completed_stress_keys for m_name, _, _ in stress_model_specs):
            logger.info("--- Part 2: Live Stress Test 1 (+%d Gaussian Noise Columns) ---", n_noise_cols)
            noise_res = apply_gaussian_noise_splits(
                X_train=X_train,
                X_val=X_val,
                X_test=X_test,
                n_noise_cols=n_noise_cols,
                seed=seed,
                X_train_scaled=X_train_s,
                X_val_scaled=X_val_s,
                X_test_scaled=X_test_s,
            )

            for m_name, m_family, m_builder in stress_model_specs:
                if (noise_cond, m_name) in completed_stress_keys:
                    logger.info("Skipping [%s] %s — already in checkpoint.", noise_cond, m_name)
                    continue

                model_obj = m_builder()
                if model_obj.requires_scaling:
                    assert noise_res.X_train_scaled is not None
                    assert noise_res.X_val_scaled is not None
                    assert noise_res.X_test_scaled is not None
                    X_tr_n, X_v_n, X_te_n = (
                        noise_res.X_train_scaled,
                        noise_res.X_val_scaled,
                        noise_res.X_test_scaled,
                    )
                else:
                    X_tr_n, X_v_n, X_te_n = noise_res.X_train, noise_res.X_val, noise_res.X_test

                model_obj.fit(X_tr_n, y_train, X_v_n, y_val)
                probs = model_obj.predict_proba(X_te_n)
                preds = (probs[:, 1] >= 0.5).astype(np.int64)
                offline = compute_offline_metrics(y_test, preds, probs[:, 1])

                fast_pol = _FastSingleStepPolicy(model_obj, verify_X=X_te_n)
                live_stats, ep_rows = evaluate_policy_live(
                    action_fn_factory=make_noise_policy_factory(
                        fast_pol,
                        n_noise_cols=n_noise_cols,
                        scaler=scaler if model_obj.requires_scaling else None,
                    ),
                    eval_seeds=eval_seeds,
                    max_steps=max_steps,
                    desc=f"{m_name} (+{n_noise_cols} noise)",
                )

                comp_val, comp_unit, _, _ = get_model_complexity(model_obj)
                row = {
                    "condition": noise_cond,
                    "model": m_name,
                    "model_family": m_family,
                    "complexity": comp_val,
                    "complexity_unit": comp_unit,
                    "fit_time_sec": model_obj.fit_time_sec,
                    **offline,
                    **live_stats,
                }
                stress_rows.append(row)
                completed_stress_keys.add((noise_cond, m_name))
                for r in ep_rows:
                    all_episode_rows.append({"condition": noise_cond, "model": m_name, **r})

                logger.info(
                    "[Noise +%d] %-14s | comp=%6d %-6s | off_acc=%.4f F1=%.4f | live=%.2f ± %.2f (med=%.1f)",
                    n_noise_cols,
                    m_name,
                    comp_val,
                    comp_unit,
                    offline["test_accuracy"],
                    offline["test_macro_f1"],
                    live_stats["live_score_mean"],
                    live_stats["live_score_std"],
                    live_stats["live_score_median"],
                )

                model_obj.cleanup()
                clear_cuda_cache()
                checkpoint()
        else:
            logger.info("Skipping Part 2 (%s) — all models already in checkpoint.", noise_cond)

        # ------------------------------------------------------------------
        # 3. Live Stress Test 2: Orthogonal Rotation X' = X_scaled @ R
        # ------------------------------------------------------------------
        if any(("rotated", m_name) not in completed_stress_keys for m_name, _, _ in stress_model_specs):
            logger.info("--- Part 3: Live Stress Test 2 (Orthogonal Rotation X' = X_scaled @ R) ---")
            rot_res = apply_orthogonal_rotation_splits(
                X_train_scaled=X_train_s,
                X_val_scaled=X_val_s,
                X_test_scaled=X_test_s,
                seed=seed,
            )

            for m_name, m_family, m_builder in stress_model_specs:
                if ("rotated", m_name) in completed_stress_keys:
                    logger.info("Skipping [rotated] %s — already in checkpoint.", m_name)
                    continue

                model_obj = m_builder()
                model_obj.fit(rot_res.X_train_rot, y_train, rot_res.X_val_rot, y_val)
                probs = model_obj.predict_proba(rot_res.X_test_rot)
                preds = (probs[:, 1] >= 0.5).astype(np.int64)
                offline = compute_offline_metrics(y_test, preds, probs[:, 1])

                fast_pol = _FastSingleStepPolicy(model_obj, verify_X=rot_res.X_test_rot)
                live_stats, ep_rows = evaluate_policy_live(
                    action_fn_factory=make_rotation_policy_factory(
                        fast_pol,
                        scaler=scaler,
                        rotation_matrix=rot_res.rotation_matrix,
                    ),
                    eval_seeds=eval_seeds,
                    max_steps=max_steps,
                    desc=f"{m_name} (rotated)",
                )

                comp_val, comp_unit, _, _ = get_model_complexity(model_obj)
                row = {
                    "condition": "rotated",
                    "model": m_name,
                    "model_family": m_family,
                    "complexity": comp_val,
                    "complexity_unit": comp_unit,
                    "fit_time_sec": model_obj.fit_time_sec,
                    **offline,
                    **live_stats,
                }
                stress_rows.append(row)
                completed_stress_keys.add(("rotated", m_name))
                for r in ep_rows:
                    all_episode_rows.append({"condition": "rotated", "model": m_name, **r})

                logger.info(
                    "[Rotated]  %-14s | comp=%6d %-6s | off_acc=%.4f F1=%.4f | live=%.2f ± %.2f (med=%.1f)",
                    m_name,
                    comp_val,
                    comp_unit,
                    offline["test_accuracy"],
                    offline["test_macro_f1"],
                    live_stats["live_score_mean"],
                    live_stats["live_score_std"],
                    live_stats["live_score_median"],
                )

                model_obj.cleanup()
                clear_cuda_cache()
                checkpoint()
        else:
            logger.info("Skipping Part 3 (rotated) — all models already in checkpoint.")

    # ------------------------------------------------------------------
    # Compute relative degradation vs. clean baseline in stress table
    # ------------------------------------------------------------------
    for row in stress_rows:
        base = clean_baseline_map.get(str(row["model"]))
        if base is None or str(row["condition"]) == "clean":
            row["live_delta_abs"] = 0.0
            row["live_delta_rel_pct"] = 0.0
            row["acc_delta_pp"] = 0.0
        else:
            base_live = float(base["live_score_mean"])
            cur_live = float(row["live_score_mean"])
            row["live_delta_abs"] = round(cur_live - base_live, 3)
            row["live_delta_rel_pct"] = (
                round(100.0 * (cur_live - base_live) / base_live, 2) if base_live > 0.0 else 0.0
            )
            row["acc_delta_pp"] = round(
                100.0 * (float(row["test_accuracy"]) - float(base["test_accuracy"])), 3
            )

    pareto_df = pd.DataFrame(pareto_rows)
    stress_df = pd.DataFrame(stress_rows)
    episodes_df = pd.DataFrame(all_episode_rows)

    save_dataframe_csv(pareto_df, pareto_csv, append=False)
    save_dataframe_csv(stress_df, stress_csv, append=False)
    save_dataframe_csv(episodes_df, episodes_csv, append=False)

    if not smoke:
        update_experiment_metadata(
            "flappy_benchmark",
            {
                "seed": seed,
                "split_mode": splits.get("split_mode", split_mode),
                "dt_pruning_metric": dt_pruning_metric,
                "n_eval_episodes": n_episodes,
                "eval_episode_seed_range": [eval_seeds[0], eval_seeds[-1]],
                "max_steps_per_episode": max_steps,
                "stress_noise_cols": n_noise_cols,
                "split_sizes": {
                    "train": int(len(y_train)),
                    "val": int(len(y_val)),
                    "test": int(len(y_test)),
                },
                "last_run_elapsed_sec": total_timer["elapsed_sec"],
                "output_files": {
                    "pareto": to_relative_posix(pareto_csv),
                    "stress_tests": to_relative_posix(stress_csv),
                    "episodes_raw": to_relative_posix(episodes_csv),
                },
            },
        )

    print_console_summary(pareto_df, stress_df, n_episodes=n_episodes)
    logger.info(
        "=== Completed Flappy Bird Benchmark in %.2fs -> %s, %s ===",
        total_timer["elapsed_sec"],
        pareto_csv,
        stress_csv,
    )
    return {
        "pareto": pareto_df,
        "stress": stress_df,
        "episodes": episodes_df,
    }


def print_console_summary(
    pareto_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    n_episodes: int,
) -> None:
    """Print clean formatted summary tables for Pareto curve and live stress tests."""
    print("\n" + "=" * 96)
    print(f"FLAPPY BIRD BEHAVIORAL CLONING — PARETO CURVE (Clean Env, {n_episodes} Live Episodes)")
    print("=" * 96)
    p_cols = [
        "model",
        "complexity",
        "complexity_unit",
        "test_accuracy",
        "test_macro_f1",
        "test_balanced_accuracy",
        "live_score_mean",
        "live_score_std",
        "live_score_median",
    ]
    print(pareto_df[p_cols].to_string(index=False))

    print("\n" + "=" * 96)
    print(f"FLAPPY BIRD LIVE STRESS TESTS (Clean vs. +10 Noise vs. Rotated, {n_episodes} Episodes)")
    print("=" * 96)
    s_cols = [
        "condition",
        "model",
        "complexity",
        "test_accuracy",
        "test_macro_f1",
        "live_score_mean",
        "live_score_std",
        "live_delta_rel_pct",
    ]
    print(stress_df[s_cols].to_string(index=False))
    print("=" * 96 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Flappy Bird BC training, DT Pareto pruning curve, live eval & stress tests."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast CUDA end-to-end verification (5 live episodes, reduced XGB/MLP iterations).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override number of live evaluation episodes per model/condition (default: 50).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split, model training, and stress-test transforms (default: 42).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help=(
            "Path to collected Flappy Bird BC CSV dataset "
            "(defaults to results/flappy_dataset.csv, or results/flappy_dataset_smoke.csv in --smoke mode)."
        ),
    )
    parser.add_argument(
        "--split-mode",
        choices=["episode", "frame"],
        default="episode",
        help="Split by episode_id (leak-free default) or stratified frames (legacy).",
    )
    parser.add_argument(
        "--dt-pruning-metric",
        choices=["macro_f1", "balanced_accuracy", "validation_accuracy"],
        default="macro_f1",
        help="Validation metric used to select Decision Tree ccp_alpha (default: macro_f1).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore existing checkpoints and re-run all models/conditions from scratch.",
    )
    return parser.parse_args()


def _resolve_dataset_path(dataset_arg: Path | None, smoke: bool) -> Path:
    """Resolve BC dataset path, allowing --smoke to pick up flappy_dataset_smoke.csv automatically."""
    if dataset_arg is not None:
        return dataset_arg
    if smoke:
        smoke_dataset = config.RESULTS_DIR / "flappy_dataset_smoke.csv"
        if smoke_dataset.exists():
            return smoke_dataset
        if config.FLAPPY_DATASET_PATH.exists():
            return config.FLAPPY_DATASET_PATH
        return smoke_dataset
    return config.FLAPPY_DATASET_PATH


def main() -> None:
    args = parse_args()
    dataset_path = _resolve_dataset_path(args.dataset, smoke=args.smoke)
    run_flappy_benchmark(
        smoke=args.smoke,
        episodes_override=args.episodes,
        seed=args.seed,
        dataset_path=dataset_path,
        overwrite=args.overwrite,
        split_mode=args.split_mode,
        dt_pruning_metric=args.dt_pruning_metric,
    )


if __name__ == "__main__":
    main()
