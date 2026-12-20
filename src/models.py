"""Uniform model wrappers for the TIA 2026 tabular & control benchmarks.

Implements a common `fit(X_train, y_train, X_val, y_val)` / `predict(X_test)` /
`predict_proba(X_test)` interface for:
  1. PrunedDecisionTreeModel (cost-complexity pruning tuned strictly on X_val)
  2. XGBoostModel (CUDA hist with early stopping on X_val)
  3. MLPModel (PyTorch 3-layer MLP [256, 128, 64] on CUDA with early stopping)
  4. TabPFNModel (TabPFN on CUDA with dynamic sample-limit detection & sub-sampling)
"""

from __future__ import annotations

import copy
import os
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import config
from src.utils import (
    clear_cuda_cache,
    get_device,
    set_all_seeds,
    setup_logger,
    track_duration,
)

logger = setup_logger(__name__)


class BaseTabularModel(ABC):
    """Abstract base class defining the unified tabular binary classifier API."""

    name: str = "base"
    requires_scaling: bool = False

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.fit_time_sec: float = 0.0
        self.is_fitted: bool = False

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> BaseTabularModel:
        """Train the model using X_train/y_train and optional validation set."""

    @abstractmethod
    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """Return class probabilities of shape (N, 2) for classes [0, 1]."""

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Return predicted binary labels in {0, 1}."""
        proba = self.predict_proba(X_test)
        return (proba[:, 1] >= 0.5).astype(np.int64)

    @abstractmethod
    def get_model_info(self) -> dict[str, Any]:
        """Return model complexity metrics and training metadata."""

    def cleanup(self) -> None:
        """Release model resources / GPU memory when done."""
        clear_cuda_cache()


# ==============================================================================
# 1. Decision Tree (Cost-Complexity Pruned on X_val)
# ==============================================================================
class PrunedDecisionTreeModel(BaseTabularModel):
    """CART Decision Tree with cost-complexity pruning selected on X_val.

    If `fixed_ccp_alpha` is provided (e.g. for unpruned baseline or Pareto curve
    sweeps in Flappy Bird), skips validation search and trains directly with that
    `ccp_alpha`.
    """

    name: str = "DecisionTree"
    requires_scaling: bool = False

    def __init__(
        self,
        seed: int = 42,
        fixed_ccp_alpha: float | None = None,
        max_alpha_candidates: int = 60,
        **overrides: Any,
    ) -> None:
        super().__init__(seed=seed)
        self.params: dict[str, Any] = {**config.DECISION_TREE_PARAMS, **overrides}
        self.fixed_ccp_alpha = fixed_ccp_alpha
        self.max_alpha_candidates = max_alpha_candidates
        self.model: DecisionTreeClassifier | None = None
        self.best_ccp_alpha: float = 0.0
        self.unpruned_node_count: int = 0
        self.n_alphas_evaluated: int = 0

    def _base_dt_kwargs(self, ccp_alpha: float = 0.0) -> dict[str, Any]:
        return {
            "criterion": self.params["criterion"],
            "max_depth": self.params["max_depth"],
            "min_samples_split": self.params["min_samples_split"],
            "min_samples_leaf": self.params["min_samples_leaf"],
            "ccp_alpha": float(max(0.0, ccp_alpha)),
            "random_state": self.seed,
        }

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> PrunedDecisionTreeModel:
        """Fit CART tree and select optimal ccp_alpha strictly on validation data."""
        set_all_seeds(self.seed)
        X_tr = np.asarray(X_train, dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=np.int64)

        with track_duration() as timer:
            if self.fixed_ccp_alpha is not None or X_val is None or y_val is None:
                alpha = 0.0 if self.fixed_ccp_alpha is None else float(self.fixed_ccp_alpha)
                clf = DecisionTreeClassifier(**self._base_dt_kwargs(ccp_alpha=alpha))
                clf.fit(X_tr, y_tr)
                self.model = clf
                self.best_ccp_alpha = alpha
                self.unpruned_node_count = int(clf.tree_.node_count)
                self.n_alphas_evaluated = 1
            else:
                X_v = np.asarray(X_val, dtype=np.float32)
                y_v = np.asarray(y_val, dtype=np.int64)

                base_tree = DecisionTreeClassifier(**self._base_dt_kwargs(ccp_alpha=0.0))
                base_tree.fit(X_tr, y_tr)
                self.unpruned_node_count = int(base_tree.tree_.node_count)

                path = base_tree.cost_complexity_pruning_path(X_tr, y_tr)
                alphas = np.unique(np.clip(path.ccp_alphas, 0.0, None))
                # Exclude the last trivial single-root alpha if more than one exists.
                if len(alphas) > 1:
                    alphas = alphas[:-1]

                # Subsample candidate alphas deterministically when the path is very long
                # to keep runtime bounded while spanning the full complexity range.
                if len(alphas) > self.max_alpha_candidates:
                    indices = np.unique(
                        np.linspace(0, len(alphas) - 1, self.max_alpha_candidates, dtype=int)
                    )
                    alphas = alphas[indices]

                pruning_metric = str(self.params.get("pruning_metric", "validation_accuracy"))
                best_score = -1.0
                best_alpha = 0.0
                best_model: DecisionTreeClassifier = base_tree

                for alpha in alphas:
                    candidate = DecisionTreeClassifier(**self._base_dt_kwargs(ccp_alpha=float(alpha)))
                    candidate.fit(X_tr, y_tr)
                    y_v_pred = candidate.predict(X_v)
                    if pruning_metric == "balanced_accuracy":
                        val_score = float(balanced_accuracy_score(y_v, y_v_pred))
                    elif pruning_metric == "macro_f1":
                        val_score = float(f1_score(y_v, y_v_pred, average="macro", zero_division=0))
                    else:
                        val_score = float(accuracy_score(y_v, y_v_pred))
                    # Tie-break toward higher ccp_alpha (simpler, smaller tree).
                    if val_score > best_score or (
                        np.isclose(val_score, best_score, atol=1e-12)
                        and candidate.tree_.node_count < best_model.tree_.node_count
                    ):
                        best_score = val_score
                        best_alpha = float(alpha)
                        best_model = candidate

                self.model = best_model
                self.best_ccp_alpha = best_alpha
                self.n_alphas_evaluated = int(len(alphas))

        self.fit_time_sec = timer["elapsed_sec"]
        self.is_fitted = True
        return self

    @property
    def node_count(self) -> int:
        """Total number of nodes in the fitted decision tree."""
        if self.model is None:
            return 0
        return int(self.model.tree_.node_count)

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("PrunedDecisionTreeModel must be fitted before predict_proba().")
        X_te = np.asarray(X_test, dtype=np.float32)
        return np.asarray(self.model.predict_proba(X_te), dtype=np.float32)

    def get_model_info(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "device": "cpu",
            "node_count": self.node_count,
            "unpruned_node_count": self.unpruned_node_count,
            "tree_depth": int(self.model.get_depth()) if self.model is not None else 0,
            "best_ccp_alpha": self.best_ccp_alpha,
            "n_alphas_evaluated": self.n_alphas_evaluated,
            "fit_time_sec": self.fit_time_sec,
        }


# ==============================================================================
# 2. XGBoost (CUDA Hist with Early Stopping on X_val)
# ==============================================================================
class XGBoostModel(BaseTabularModel):
    """Gradient Boosted Trees using XGBoost hist on CUDA with validation early stopping."""

    name: str = "XGBoost"
    requires_scaling: bool = False

    def __init__(self, seed: int = 42, **overrides: Any) -> None:
        super().__init__(seed=seed)
        self.params: dict[str, Any] = {**config.XGBOOST_PARAMS, **overrides}
        self.device = get_device(self.params.get("device", "cuda"))
        self.model: xgb.XGBClassifier | None = None
        self.best_iteration: int = 0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> XGBoostModel:
        set_all_seeds(self.seed)
        X_tr = np.asarray(X_train, dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=np.int64)

        xgb_kwargs: dict[str, Any] = {
            "n_estimators": int(self.params["n_estimators"]),
            "learning_rate": float(self.params["learning_rate"]),
            "max_depth": int(self.params["max_depth"]),
            "subsample": float(self.params["subsample"]),
            "colsample_bytree": float(self.params["colsample_bytree"]),
            "tree_method": self.params["tree_method"],
            "device": self.device,
            "eval_metric": self.params["eval_metric"],
            "random_state": self.seed,
            "n_jobs": -1,
        }

        has_val = X_val is not None and y_val is not None
        if has_val:
            xgb_kwargs["early_stopping_rounds"] = int(self.params["early_stopping_rounds"])

        self.model = xgb.XGBClassifier(**xgb_kwargs)

        with track_duration() as timer:
            if has_val:
                X_v = np.asarray(X_val, dtype=np.float32)
                y_v = np.asarray(y_val, dtype=np.int64)
                self.model.fit(
                    X_tr,
                    y_tr,
                    eval_set=[(X_v, y_v)],
                    verbose=False,
                )
                self.best_iteration = int(getattr(self.model, "best_iteration", self.params["n_estimators"] - 1))
            else:
                self.model.fit(X_tr, y_tr, verbose=False)
                self.best_iteration = int(self.params["n_estimators"]) - 1

        self.fit_time_sec = timer["elapsed_sec"]
        self.is_fitted = True
        return self

    @property
    def node_count(self) -> int:
        """Total number of tree nodes across active boosting trees (0..best_iteration)."""
        if self.model is None:
            return 0
        df = self.model.get_booster().trees_to_dataframe()
        best_iter = getattr(self.model, "best_iteration", None)
        if best_iter is not None and "Tree" in df.columns:
            df = df[df["Tree"] <= int(best_iter)]
        return int(len(df))

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoostModel must be fitted before predict_proba().")
        X_te = np.asarray(X_test, dtype=np.float32)
        # Use Booster.predict with DMatrix directly to avoid CPU/CUDA inplace_predict
        # device-mismatch warnings while keeping GPU-trained booster weights intact.
        dmat = xgb.DMatrix(X_te)
        booster = self.model.get_booster()
        best_iter = getattr(self.model, "best_iteration", None)
        if best_iter is not None:
            p_pos = booster.predict(dmat, iteration_range=(0, int(best_iter) + 1))
        else:
            p_pos = booster.predict(dmat)
        p_pos = np.clip(np.asarray(p_pos, dtype=np.float32).reshape(-1), 0.0, 1.0)
        return np.column_stack([1.0 - p_pos, p_pos]).astype(np.float32)

    def get_model_info(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "device": self.device,
            "best_iteration": self.best_iteration,
            "n_trees": self.best_iteration + 1,
            "node_count": self.node_count,
            "fit_time_sec": self.fit_time_sec,
        }


# ==============================================================================
# 3. MLP (PyTorch on CUDA with BatchNorm1d, Dropout, AdamW, Early Stopping)
# ==============================================================================
class _TabularMLPNet(nn.Module):
    """3-hidden-layer PyTorch MLP [256, 128, 64] with BatchNorm1d, ReLU, and Dropout."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: list[int],
        dropout: float = 0.1,
        use_batch_norm: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = in_features
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MLPModel(BaseTabularModel):
    """PyTorch MLP binary classifier trained on CUDA with validation early stopping."""

    name: str = "MLP"
    requires_scaling: bool = True

    def __init__(self, seed: int = 42, **overrides: Any) -> None:
        super().__init__(seed=seed)
        self.params: dict[str, Any] = {**config.MLP_PARAMS, **overrides}
        self.device = torch.device(get_device(self.params.get("device", "cuda")))
        self.net: _TabularMLPNet | None = None
        self.best_epoch: int = 0
        self.best_val_loss: float = float("inf")
        self.param_count: int = 0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> MLPModel:
        set_all_seeds(self.seed)
        clear_cuda_cache()

        X_tr = np.asarray(X_train, dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=np.float32)

        in_features = X_tr.shape[1]
        self.net = _TabularMLPNet(
            in_features=in_features,
            hidden_dims=list(self.params["hidden_dims"]),
            dropout=float(self.params["dropout"]),
            use_batch_norm=bool(self.params["use_batch_norm"]),
        ).to(self.device)
        self.param_count = int(sum(p.numel() for p in self.net.parameters() if p.requires_grad))

        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=float(self.params["lr"]),
            weight_decay=float(self.params["weight_decay"]),
        )
        criterion = nn.BCEWithLogitsLoss()

        batch_size = int(self.params["batch_size"])
        max_epochs = int(self.params["max_epochs"])
        patience = int(self.params["early_stopping_patience"])

        # Avoid size-1 trailing batch that would raise an error in BatchNorm1d during training.
        drop_last = (len(X_tr) > batch_size) and (len(X_tr) % batch_size == 1)
        train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        generator = torch.Generator().manual_seed(self.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=drop_last,
            generator=generator,
        )

        has_val = X_val is not None and y_val is not None
        if has_val:
            X_val_t = torch.from_numpy(np.asarray(X_val, dtype=np.float32)).to(self.device)
            y_val_t = torch.from_numpy(np.asarray(y_val, dtype=np.float32)).to(self.device)
        else:
            X_val_t, y_val_t = None, None

        best_state: dict[str, torch.Tensor] | None = None
        best_val_loss = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0

        with track_duration() as timer:
            for epoch in range(1, max_epochs + 1):
                self.net.train()
                for xb, yb in train_loader:
                    xb = xb.to(self.device, non_blocking=True)
                    yb = yb.to(self.device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    logits = self.net(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    optimizer.step()

                if has_val and X_val_t is not None and y_val_t is not None:
                    self.net.eval()
                    with torch.no_grad():
                        val_logits = self.net(X_val_t)
                        val_loss = float(criterion(val_logits, y_val_t).item())

                    if val_loss < best_val_loss - 1e-6:
                        best_val_loss = val_loss
                        best_epoch = epoch
                        best_state = {
                            k: v.detach().cpu().clone()
                            for k, v in self.net.state_dict().items()
                        }
                        epochs_without_improvement = 0
                    else:
                        epochs_without_improvement += 1
                        if epochs_without_improvement >= patience:
                            break
                else:
                    best_epoch = epoch

            if best_state is not None:
                self.net.load_state_dict(copy.deepcopy(best_state))
                self.net.to(self.device)

        self.best_epoch = best_epoch
        self.best_val_loss = best_val_loss
        self.fit_time_sec = timer["elapsed_sec"]
        self.is_fitted = True
        return self

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("MLPModel must be fitted before predict_proba().")
        X_te = np.asarray(X_test, dtype=np.float32)
        self.net.eval()
        probs_list: list[np.ndarray] = []
        batch_size = max(int(self.params["batch_size"]) * 4, 512)
        with torch.no_grad():
            for start in range(0, len(X_te), batch_size):
                xb = torch.from_numpy(X_te[start : start + batch_size]).to(self.device)
                logits = self.net(xb)
                p_pos = torch.sigmoid(logits).cpu().numpy()
                probs_list.append(p_pos)
        p_pos_all = np.concatenate(probs_list, axis=0).astype(np.float32)
        return np.column_stack([1.0 - p_pos_all, p_pos_all]).astype(np.float32)

    def get_model_info(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "device": str(self.device),
            "param_count": self.param_count,
            "best_epoch": self.best_epoch,
            "best_val_loss": (
                round(self.best_val_loss, 6) if np.isfinite(self.best_val_loss) else None
            ),
            "fit_time_sec": self.fit_time_sec,
        }

    def cleanup(self) -> None:
        if self.net is not None:
            self.net.to("cpu")
            self.net = None
        clear_cuda_cache()


# ==============================================================================
# 4. TabPFN (CUDA Pre-Trained Tabular Foundation Model with Dynamic Sample Cap)
# ==============================================================================
class TabPFNModel(BaseTabularModel):
    """TabPFN wrapper on CUDA with dynamic sample-limit detection and stratified sub-sampling.

    Defaults to open-weights TabPFN v2 (Apache-2.0, no login token required) unless
    another model version is explicitly requested and authenticated via `TABPFN_TOKEN`.
    """

    name: str = "TabPFN"
    requires_scaling: bool = False

    def __init__(self, seed: int = 42, **overrides: Any) -> None:
        super().__init__(seed=seed)
        self.params: dict[str, Any] = {**config.TABPFN_PARAMS, **overrides}
        self.device = get_device(self.params.get("device", "cuda"))
        self.model_version_name: str = str(self.params.get("model_version", "v2"))
        self.model: Any = None
        self.detected_max_samples: int = int(self.params.get("max_train_samples_fallback", 10_000))
        self.n_train_original: int = 0
        self.n_train_used: int = 0
        self.was_subsampled: bool = False

    def _build_classifier(self) -> Any:
        """Instantiate TabPFNClassifier using configured version (default open v2)."""
        from tabpfn import TabPFNClassifier

        common_kwargs: dict[str, Any] = {
            "device": self.device,
            "random_state": self.seed,
        }
        if "n_estimators" in self.params and self.params["n_estimators"] is not None:
            common_kwargs["n_estimators"] = self.params["n_estimators"]

        # Prefer create_default_for_version for TabPFN >= 2.x so open-weights v2 works
        # reproducibly without requiring a gated Prior Labs API token.
        if hasattr(TabPFNClassifier, "create_default_for_version"):
            from tabpfn.constants import ModelVersion

            version_map = {v.value: v for v in ModelVersion}
            if self.model_version_name == "auto" and os.environ.get("TABPFN_TOKEN"):
                return TabPFNClassifier(**common_kwargs)
            selected_version = version_map.get(self.model_version_name, ModelVersion.V2)
            self.model_version_name = selected_version.value
            return TabPFNClassifier.create_default_for_version(selected_version, **common_kwargs)

        return TabPFNClassifier(**common_kwargs)

    def _detect_max_samples(self, clf: Any) -> int:
        """Dynamically inspect the installed TabPFN version's max training-sample limit."""
        fallback = int(self.params.get("max_train_samples_fallback", 10_000))

        # 1. Check direct/nested attributes on the classifier instance (v1 / v2 / v10+).
        for attr in ("MAX_NUMBER_OF_SAMPLES", "max_num_samples", "max_samples"):
            val = getattr(clf, attr, None)
            if isinstance(val, int) and val > 0:
                return val

        for cfg_attr in ("inference_config_", "interface_config_", "inference_config"):
            cfg = getattr(clf, cfg_attr, None)
            if cfg is not None:
                val = getattr(cfg, "MAX_NUMBER_OF_SAMPLES", None)
                if isinstance(val, int) and val > 0:
                    return val

        # 2. Inspect TabPFN's InferenceConfig class defaults before fit() runs.
        try:
            from tabpfn.inference_config import InferenceConfig

            default_cfg = InferenceConfig()
            limit = getattr(default_cfg, "MAX_NUMBER_OF_SAMPLES", None)
            if self.device == "cpu":
                cpu_limit = getattr(default_cfg, "MAX_CPU_SAMPLES", None)
                if isinstance(cpu_limit, int) and cpu_limit > 0:
                    limit = cpu_limit
            if isinstance(limit, int) and limit > 0:
                return limit
        except Exception:
            pass

        return fallback

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> TabPFNModel:
        """Fit TabPFN on CUDA, applying stratified sub-sampling if X_train exceeds its limit."""
        del X_val, y_val  # TabPFN is an in-context model and does not tune on X_val.
        set_all_seeds(self.seed)
        clear_cuda_cache()

        X_tr = np.asarray(X_train, dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=np.int64)
        self.n_train_original = int(len(y_tr))

        self.model = self._build_classifier()
        self.detected_max_samples = self._detect_max_samples(self.model)

        # Optional user/VRAM override cap in config, bounded by the model's supported limit.
        effective_cap = self.detected_max_samples
        config_cap = self.params.get("max_train_samples_cap")
        if isinstance(config_cap, int) and config_cap > 0:
            effective_cap = min(effective_cap, config_cap)

        if self.n_train_original > effective_cap:
            X_tr, _, y_tr, _ = train_test_split(
                X_tr,
                y_tr,
                train_size=effective_cap,
                stratify=y_tr,
                random_state=self.seed,
            )
            self.was_subsampled = True
            self.n_train_used = int(len(y_tr))
            logger.info(
                "TabPFN (%s): X_train (%d rows) exceeds limit (%d); "
                "applied stratified sub-sampling -> using %d rows (seed=%d).",
                self.model_version_name,
                self.n_train_original,
                effective_cap,
                self.n_train_used,
                self.seed,
            )
        else:
            self.was_subsampled = False
            self.n_train_used = self.n_train_original
            logger.info(
                "TabPFN (%s): using all %d training rows (detected limit=%d, device=%s).",
                self.model_version_name,
                self.n_train_used,
                self.detected_max_samples,
                self.device,
            )

        with track_duration() as timer:
            self.model.fit(X_tr, y_tr)

        # Refresh detected limit from post-fit resolved inference_config_ if available.
        post_cfg = getattr(self.model, "inference_config_", None)
        post_limit = getattr(post_cfg, "MAX_NUMBER_OF_SAMPLES", None) if post_cfg else None
        if isinstance(post_limit, int) and post_limit > 0:
            self.detected_max_samples = post_limit

        self.fit_time_sec = timer["elapsed_sec"]
        self.is_fitted = True
        return self

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("TabPFNModel must be fitted before predict_proba().")
        X_te = np.asarray(X_test, dtype=np.float32)
        probs = np.asarray(self.model.predict_proba(X_te), dtype=np.float32)
        return probs

    def get_model_info(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "model_version": self.model_version_name,
            "device": self.device,
            "detected_max_samples": self.detected_max_samples,
            "n_train_original": self.n_train_original,
            "n_train_used": self.n_train_used,
            "was_subsampled": self.was_subsampled,
            "fit_time_sec": self.fit_time_sec,
        }

    def cleanup(self) -> None:
        self.model = None
        clear_cuda_cache()


# ==============================================================================
# Factory Helper
# ==============================================================================
MODEL_REGISTRY: dict[str, type[BaseTabularModel]] = {
    "dt": PrunedDecisionTreeModel,
    "decision_tree": PrunedDecisionTreeModel,
    "xgboost": XGBoostModel,
    "xgb": XGBoostModel,
    "mlp": MLPModel,
    "tabpfn": TabPFNModel,
}


def create_model(model_name: str, seed: int = 42, **overrides: Any) -> BaseTabularModel:
    """Instantiate one of the 4 standardized models by name."""
    key = model_name.strip().lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(set(MODEL_REGISTRY.keys()))}"
        )
    return MODEL_REGISTRY[key](seed=seed, **overrides)
