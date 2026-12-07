"""OpenML Suite 337 data loader and leak-free preprocessing pipeline.

Loads the 5 numerical binary classification benchmarks from Grinsztajn et al.
(NeurIPS 2022, OpenML Suite 337), applies deterministic stratified sub-sampling
(capped at 10,000 rows per seed), splits 70/15/15 stratified, and fits median
imputation + StandardScaler strictly on X_train.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import openml
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import config
from src.utils import ensure_dir, setup_logger, update_experiment_metadata

logger = setup_logger(__name__)

# Verified OpenML Suite 337 (Numerical Classification) dataset IDs used as fallback
# if suite metadata lookup is unavailable offline.
SUITE_337_FALLBACK_IDS: dict[str, int] = {
    "credit": 44089,
    "electricity": 44120,
    "bank-marketing": 44126,
    "eye_movements": 44130,
    "california": 45028,
}

_SUITE_NAME_TO_ID_CACHE: dict[str, int] | None = None


@dataclass
class DatasetSplit:
    """Container holding leak-free train/val/test splits (raw-imputed & scaled)."""

    dataset_name: str
    openml_data_id: int
    seed: int
    feature_names: list[str]
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    X_train_scaled: np.ndarray
    X_val_scaled: np.ndarray
    X_test_scaled: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    imputer: SimpleImputer
    scaler: StandardScaler
    metadata: dict[str, Any] = field(default_factory=dict)


def _configure_openml_cache() -> None:
    """Point OpenML local cache into the gitignored project cache directory."""
    cache_dir = ensure_dir(config.OPENML_CACHE_DIR)
    openml.config.set_root_cache_directory(str(cache_dir))


def resolve_suite_337_dataset_ids() -> dict[str, int]:
    """Resolve dataset names to OpenML data IDs from Suite 337 (cached per session)."""
    global _SUITE_NAME_TO_ID_CACHE
    if _SUITE_NAME_TO_ID_CACHE is not None:
        return _SUITE_NAME_TO_ID_CACHE

    _configure_openml_cache()
    try:
        suite = openml.study.get_suite(config.OPENML_SUITE_ID)
        datasets_df = openml.datasets.list_datasets(
            data_id=suite.data,
            output_format="dataframe",
        )
        mapping = {
            str(row["name"]): int(row["did"])
            for _, row in datasets_df.iterrows()
        }
        _SUITE_NAME_TO_ID_CACHE = mapping
        return mapping
    except Exception as exc:
        logger.warning(
            "Could not fetch OpenML Suite %d dynamically (%s); using verified fallback IDs.",
            config.OPENML_SUITE_ID,
            exc,
        )
        _SUITE_NAME_TO_ID_CACHE = dict(SUITE_337_FALLBACK_IDS)
        return _SUITE_NAME_TO_ID_CACHE


def get_openml_dataset_id(dataset_name: str) -> int:
    """Return the OpenML dataset ID for a Suite 337 benchmark dataset name."""
    mapping = resolve_suite_337_dataset_ids()
    if dataset_name in mapping:
        return mapping[dataset_name]
    if dataset_name in SUITE_337_FALLBACK_IDS:
        return SUITE_337_FALLBACK_IDS[dataset_name]
    raise ValueError(
        f"Dataset '{dataset_name}' not found in OpenML Suite {config.OPENML_SUITE_ID}. "
        f"Available: {sorted(mapping.keys())}"
    )


def _load_raw_openml_dataframe(dataset_name: str) -> tuple[int, pd.DataFrame, pd.Series]:
    """Download/load an OpenML dataset and return (data_id, X_df, y_series)."""
    _configure_openml_cache()
    data_id = get_openml_dataset_id(dataset_name)
    dataset = openml.datasets.get_dataset(
        data_id,
        download_data=True,
        download_qualities=True,
        download_features_meta_data=True,
    )
    target_col = dataset.default_target_attribute
    if not target_col:
        raise ValueError(f"OpenML dataset '{dataset_name}' (id={data_id}) has no default target.")

    X_df, y_series, _, _ = dataset.get_data(
        target=target_col,
        dataset_format="dataframe",
    )
    if not isinstance(X_df, pd.DataFrame):
        X_df = pd.DataFrame(X_df)
    if not isinstance(y_series, pd.Series):
        y_series = pd.Series(y_series, name=target_col)
    return data_id, X_df, y_series


def load_openml_dataset(
    dataset_name: str,
    seed: int,
    max_samples: int = config.OPENML_MAX_SAMPLES,
    log_metadata: bool = False,
) -> DatasetSplit:
    """Load, clean, subsample, split (70/15/15), and preprocess an OpenML dataset.

    Leakage guarantees:
    - Median imputation (`SimpleImputer`) is fitted exclusively on `X_train`.
    - `StandardScaler` is fitted exclusively on imputed `X_train`.
    - Stratified sub-sampling (when rows > `max_samples`) and stratified splitting
      are fully controlled by `seed`.

    Args:
        dataset_name: Benchmark name from OpenML Suite 337 (e.g., ``"electricity"``).
        seed: Random seed controlling sub-sampling and train/val/test split.
        max_samples: Maximum number of instances kept before splitting (default: 10,000).
        log_metadata: If True, persists dataset cleaning stats into
            ``results/tables/experiment_metadata.json``.

    Returns:
        A :class:`DatasetSplit` containing both unscaled-imputed and scaled splits.
    """
    data_id, X_df, y_series = _load_raw_openml_dataframe(dataset_name)
    n_rows_initial, n_cols_initial = int(X_df.shape[0]), int(X_df.shape[1])

    # 1. Drop rows where target label is missing (if any).
    valid_target_mask = y_series.notna().to_numpy()
    n_dropped_target_na = int((~valid_target_mask).sum())
    if n_dropped_target_na > 0:
        X_df = X_df.loc[valid_target_mask].reset_index(drop=True)
        y_series = y_series.loc[valid_target_mask].reset_index(drop=True)

    # 2. Keep strictly numeric feature columns (drop categorical/object/string/bool).
    numeric_cols: list[str] = [
        col
        for col in X_df.columns
        if pd.api.types.is_numeric_dtype(X_df[col]) and not pd.api.types.is_bool_dtype(X_df[col])
    ]
    dropped_non_numeric = [col for col in X_df.columns if col not in numeric_cols]
    X_num = X_df[numeric_cols].copy()

    # Replace +/-inf with NaN so median imputer handles all non-finite entries uniformly.
    X_num = X_num.replace([np.inf, -np.inf], np.nan)

    # Drop completely empty numeric columns if any exist.
    all_nan_cols = [col for col in X_num.columns if X_num[col].isna().all()]
    if all_nan_cols:
        X_num = X_num.drop(columns=all_nan_cols)

    if X_num.shape[1] == 0:
        raise ValueError(
            f"Dataset '{dataset_name}' (id={data_id}) has no usable numeric features after cleaning."
        )

    n_missing_values = int(X_num.isna().sum().sum())
    feature_names = [str(col) for col in X_num.columns]
    X_all = X_num.to_numpy(dtype=np.float32, copy=True)

    # 3. Encode binary target y in {0, 1}.
    label_encoder = LabelEncoder()
    y_all = label_encoder.fit_transform(y_series.astype(str).to_numpy()).astype(np.int64)
    unique_classes = np.unique(y_all)
    if len(unique_classes) != 2:
        raise ValueError(
            f"Expected binary target for '{dataset_name}' (id={data_id}), "
            f"found {len(unique_classes)} classes: {label_encoder.classes_.tolist()}"
        )
    class_mapping = {
        str(orig): int(code)
        for orig, code in zip(
            label_encoder.classes_, range(len(label_encoder.classes_)), strict=True
        )
    }

    n_rows_cleaned, n_features_cleaned = int(X_all.shape[0]), int(X_all.shape[1])

    # 4. Stratified sub-sampling to exact max_samples when dataset exceeds cap.
    was_subsampled = False
    if n_rows_cleaned > max_samples:
        X_all, _, y_all, _ = train_test_split(
            X_all,
            y_all,
            train_size=max_samples,
            stratify=y_all,
            random_state=seed,
        )
        was_subsampled = True

    # 5. Stratified 70% train / 15% val / 15% test split.
    val_plus_test_ratio = config.VAL_RATIO + config.TEST_RATIO
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X_all,
        y_all,
        test_size=val_plus_test_ratio,
        stratify=y_all,
        random_state=seed,
    )
    relative_test_ratio = config.TEST_RATIO / val_plus_test_ratio
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw,
        y_temp,
        test_size=relative_test_ratio,
        stratify=y_temp,
        random_state=seed,
    )

    # 6. Leak-free median imputation (fitted ONLY on X_train).
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train_raw).astype(np.float32)
    X_val = imputer.transform(X_val_raw).astype(np.float32)
    X_test = imputer.transform(X_test_raw).astype(np.float32)

    # 7. Leak-free StandardScaler (fitted ONLY on imputed X_train).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    metadata: dict[str, Any] = {
        "dataset_name": dataset_name,
        "openml_data_id": data_id,
        "suite_id": config.OPENML_SUITE_ID,
        "n_rows_initial": n_rows_initial,
        "n_features_initial": n_cols_initial,
        "dropped_target_na_rows": n_dropped_target_na,
        "dropped_non_numeric_cols": dropped_non_numeric,
        "dropped_all_nan_cols": all_nan_cols,
        "n_missing_feature_cells_before_imputation": n_missing_values,
        "imputation_strategy": "median_fit_on_X_train_only",
        "scaling_strategy": "StandardScaler_fit_on_X_train_only",
        "n_rows_cleaned": n_rows_cleaned,
        "n_features_cleaned": n_features_cleaned,
        "subsampled_to_cap": was_subsampled,
        "n_rows_used": int(len(y_all)),
        "split_sizes": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "positive_class_rate": {
            "overall": round(float(y_all.mean()), 4),
            "train": round(float(y_train.mean()), 4),
            "val": round(float(y_val.mean()), 4),
            "test": round(float(y_test.mean()), 4),
        },
        "class_mapping": class_mapping,
    }

    logger.info(
        "Loaded OpenML '%s' (id=%d, seed=%d) | initial=(%d, %d) -> cleaned=(%d, %d) "
        "-> used=%d (train=%d, val=%d, test=%d) | missing_cells=%d",
        dataset_name,
        data_id,
        seed,
        n_rows_initial,
        n_cols_initial,
        n_rows_cleaned,
        n_features_cleaned,
        len(y_all),
        len(y_train),
        len(y_val),
        len(y_test),
        n_missing_values,
    )

    if log_metadata:
        update_dataset_metadata(dataset_name, metadata)

    return DatasetSplit(
        dataset_name=dataset_name,
        openml_data_id=data_id,
        seed=seed,
        feature_names=feature_names,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        X_train_scaled=X_train_scaled,
        X_val_scaled=X_val_scaled,
        X_test_scaled=X_test_scaled,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        imputer=imputer,
        scaler=scaler,
        metadata=metadata,
    )


def update_dataset_metadata(dataset_name: str, dataset_meta: dict[str, Any]) -> None:
    """Persist per-dataset OpenML provenance & cleaning stats into experiment_metadata.json."""
    existing = {}
    if config.EXPERIMENT_METADATA_PATH.exists():
        from src.utils import load_json

        full_meta = load_json(config.EXPERIMENT_METADATA_PATH)
        existing = full_meta.get("openml_datasets", {})
    existing[dataset_name] = dataset_meta
    update_experiment_metadata("openml_datasets", existing)
