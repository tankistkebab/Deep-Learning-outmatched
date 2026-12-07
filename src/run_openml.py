"""OpenML Suite 337 benchmark runner with Gaussian noise & orthogonal rotation stress tests.

Reproduces and extends Grinsztajn et al. (NeurIPS 2022) across 5 numerical binary
classification datasets x 5 seeds for:
  - Pruned Decision Tree (ccp_alpha tuned on X_val)
  - XGBoost (CUDA hist, early stopping on X_val)
  - MLP (PyTorch on CUDA, early stopping on X_val)
  - TabPFN (v2 on CUDA, dynamic sample-limit detection & stratified sub-sampling)

Usage:
    python -m src.run_openml --smoke
    python -m src.run_openml
    python -m src.run_openml --datasets electricity california
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

import config
from src.data_openml import DatasetSplit, load_openml_dataset, update_dataset_metadata
from src.models import BaseTabularModel, create_model
from src.stress_tests import (
    apply_gaussian_noise_splits,
    apply_orthogonal_rotation_splits,
)
from src.utils import (
    clear_cuda_cache,
    ensure_dir,
    save_dataframe_csv,
    set_all_seeds,
    setup_logger,
    track_duration,
    update_experiment_metadata,
)

logger = setup_logger(__name__)

MODEL_KEYS: list[str] = ["dt", "xgboost", "mlp", "tabpfn"]
MODEL_DISPLAY_ORDER: list[str] = ["DecisionTree", "XGBoost", "MLP", "TabPFN"]
MODEL_KEY_TO_NAME: dict[str, str] = {
    "dt": "DecisionTree",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "tabpfn": "TabPFN",
}


def _row_key(
    dataset: str,
    seed: int,
    experiment: str,
    noise_fraction: float,
    model_name: str,
) -> tuple[str, int, str, float, str]:
    return (str(dataset), int(seed), str(experiment), round(float(noise_fraction), 4), str(model_name))


def _load_existing_checkpoint(raw_csv_path: Path) -> tuple[pd.DataFrame, set[tuple[str, int, str, float, str]]]:
    """Load already-completed run rows so interrupted runs resume cleanly."""
    if not raw_csv_path.exists() or raw_csv_path.stat().st_size == 0:
        return pd.DataFrame(), set()
    df = pd.DataFrame(pd.read_csv(raw_csv_path))
    done_keys: set[tuple[str, int, str, float, str]] = set()
    for _, row in df.iterrows():
        done_keys.add(
            _row_key(
                dataset=row["dataset"],
                seed=int(row["seed"]),
                experiment=row["experiment"],
                noise_fraction=float(row["noise_fraction"]),
                model_name=row["model"],
            )
        )
    return df, done_keys


def _evaluate_single_model(
    model_key: str,
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    smoke: bool,
) -> dict[str, Any]:
    """Fit, evaluate, log info, and free CUDA VRAM for a single model instance."""
    overrides: dict[str, Any] = {}
    if smoke:
        if model_key == "mlp":
            overrides["max_epochs"] = config.SMOKE_CONFIG["mlp_max_epochs"]
        elif model_key == "xgboost":
            overrides["n_estimators"] = config.SMOKE_CONFIG["xgb_n_estimators"]
        elif model_key == "tabpfn":
            overrides["n_estimators"] = 2

    model: BaseTabularModel = create_model(model_key, seed=seed, **overrides)
    try:
        model.fit(X_train, y_train, X_val, y_val)

        with track_duration() as pred_timer:
            val_preds = model.predict(X_val)
            test_probs = model.predict_proba(X_test)
            test_preds = (test_probs[:, 1] >= 0.5).astype(np.int64)

        val_acc = float(accuracy_score(y_val, val_preds))
        test_acc = float(accuracy_score(y_test, test_preds))
        test_auc = float(roc_auc_score(y_test, test_probs[:, 1]))
        info = model.get_model_info()

        complexity = (
            info.get("node_count")
            if "node_count" in info
            else info.get("param_count", info.get("n_train_used", 0))
        )

        return {
            "model": model.name,
            "device": info.get("device", "unknown"),
            "val_accuracy": round(val_acc, 6),
            "test_accuracy": round(test_acc, 6),
            "test_roc_auc": round(test_auc, 6),
            "fit_time_sec": float(info.get("fit_time_sec", 0.0)),
            "predict_time_sec": float(pred_timer["elapsed_sec"]),
            "complexity": int(complexity) if complexity is not None else 0,
            "best_ccp_alpha": info.get("best_ccp_alpha"),
            "best_iteration_or_epoch": info.get("best_iteration", info.get("best_epoch")),
            "tabpfn_was_subsampled": info.get("was_subsampled"),
            "tabpfn_n_train_used": info.get("n_train_used"),
        }
    finally:
        model.cleanup()
        clear_cuda_cache()


def _run_dataset_seed(
    split: DatasetSplit,
    noise_fractions: list[float],
    done_keys: set[tuple[str, int, str, float, str]],
    smoke: bool,
    pbar: tqdm,
) -> list[dict[str, Any]]:
    """Run Baseline, Gaussian Noise (p > 0), and Orthogonal Rotation for one (dataset, seed)."""
    rows: list[dict[str, Any]] = []
    ds_name = split.dataset_name
    seed = split.seed
    n_orig = int(split.X_train.shape[1])

    def _record(
        experiment: str,
        noise_frac: float,
        n_eff: int,
        res: dict[str, Any],
    ) -> None:
        row = {
            "dataset": ds_name,
            "openml_data_id": split.openml_data_id,
            "seed": seed,
            "experiment": experiment,
            "noise_fraction": round(float(noise_frac), 4),
            "n_features_orig": n_orig,
            "n_features_effective": n_eff,
            **res,
        }
        rows.append(row)
        done_keys.add(_row_key(ds_name, seed, experiment, noise_frac, res["model"]))

    # 1. Baseline (serves as both Baseline benchmark and p = 0.0 reference for Noise & Rotation).
    for model_key in MODEL_KEYS:
        model_name = MODEL_KEY_TO_NAME[model_key]
        key = _row_key(ds_name, seed, "baseline", 0.0, model_name)
        if key in done_keys:
            pbar.update(1)
            continue
        pbar.set_postfix_str(f"{ds_name}|s{seed}|base|{model_name}")
        use_scaled = model_key == "mlp"
        Xtr = split.X_train_scaled if use_scaled else split.X_train
        Xv = split.X_val_scaled if use_scaled else split.X_val
        Xte = split.X_test_scaled if use_scaled else split.X_test
        res = _evaluate_single_model(
            model_key, seed, Xtr, split.y_train, Xv, split.y_val, Xte, split.y_test, smoke=smoke
        )
        _record("baseline", 0.0, n_orig, res)
        pbar.update(1)

    # 2. Stress Test 1: Uninformative Gaussian Noise Features for p > 0.
    nonzero_fractions = [float(p) for p in noise_fractions if float(p) > 0.0]
    for p in nonzero_fractions:
        pending = [
            mk
            for mk in MODEL_KEYS
            if _row_key(ds_name, seed, "noise", p, MODEL_KEY_TO_NAME[mk]) not in done_keys
        ]
        if not pending:
            pbar.update(len(MODEL_KEYS))
            continue

        noisy = apply_gaussian_noise_splits(
            split.X_train,
            split.X_val,
            split.X_test,
            noise_fraction=p,
            seed=seed,
            X_train_scaled=split.X_train_scaled,
            X_val_scaled=split.X_val_scaled,
            X_test_scaled=split.X_test_scaled,
        )
        n_eff = int(noisy.X_train.shape[1])

        for model_key in MODEL_KEYS:
            model_name = MODEL_KEY_TO_NAME[model_key]
            key = _row_key(ds_name, seed, "noise", p, model_name)
            if key in done_keys:
                pbar.update(1)
                continue
            pbar.set_postfix_str(f"{ds_name}|s{seed}|noise={p:.2f}|{model_name}")
            if model_key == "mlp":
                assert noisy.X_train_scaled is not None
                assert noisy.X_val_scaled is not None
                assert noisy.X_test_scaled is not None
                Xtr, Xv, Xte = noisy.X_train_scaled, noisy.X_val_scaled, noisy.X_test_scaled
            else:
                Xtr, Xv, Xte = noisy.X_train, noisy.X_val, noisy.X_test

            res = _evaluate_single_model(
                model_key, seed, Xtr, split.y_train, Xv, split.y_val, Xte, split.y_test, smoke=smoke
            )
            _record("noise", p, n_eff, res)
            pbar.update(1)

    # 3. Stress Test 2: Orthogonal Rotation Invariance (X' = X_scaled @ R for ALL 4 models).
    pending_rot = [
        mk
        for mk in MODEL_KEYS
        if _row_key(ds_name, seed, "rotation", 0.0, MODEL_KEY_TO_NAME[mk]) not in done_keys
    ]
    if not pending_rot:
        pbar.update(len(MODEL_KEYS))
    else:
        rotated = apply_orthogonal_rotation_splits(
            split.X_train_scaled,
            split.X_val_scaled,
            split.X_test_scaled,
            seed=seed,
        )
        for model_key in MODEL_KEYS:
            model_name = MODEL_KEY_TO_NAME[model_key]
            key = _row_key(ds_name, seed, "rotation", 0.0, model_name)
            if key in done_keys:
                pbar.update(1)
                continue
            pbar.set_postfix_str(f"{ds_name}|s{seed}|rot|{model_name}")
            res = _evaluate_single_model(
                model_key,
                seed,
                rotated.X_train_rot,
                split.y_train,
                rotated.X_val_rot,
                split.y_val,
                rotated.X_test_rot,
                split.y_test,
                smoke=smoke,
            )
            _record("rotation", 0.0, n_orig, res)
            pbar.update(1)

    return rows


def build_summary_tables(raw_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute Baseline, Noise Stress, and Rotation Stress summary DataFrames.

    Per-dataset rows report mean ± std across seeds; OVERALL rows report the
    mean ± std across seeds of the dataset-averaged macro metrics so error bars
    reflect seed-to-seed variance rather than cross-dataset difficulty spread.
    """
    if raw_df.empty:
        return {}

    df = raw_df.copy()
    df["model"] = pd.Categorical(df["model"], categories=MODEL_DISPLAY_ORDER, ordered=True)

    # ------------------------------------------------------------------
    # 1. Baseline summary (per dataset x model + OVERALL macro-average + Rank)
    # ------------------------------------------------------------------
    base_df = df[df["experiment"] == "baseline"].copy()
    per_ds_base = (
        base_df.groupby(["dataset", "model"], observed=True)
        .agg(
            n_seeds=("seed", "nunique"),
            acc_mean=("test_accuracy", "mean"),
            acc_std=("test_accuracy", "std"),
            auc_mean=("test_roc_auc", "mean"),
            auc_std=("test_roc_auc", "std"),
            fit_time_mean=("fit_time_sec", "mean"),
        )
        .reset_index()
    )
    per_ds_base["acc_std"] = per_ds_base["acc_std"].fillna(0.0)
    per_ds_base["auc_std"] = per_ds_base["auc_std"].fillna(0.0)
    per_ds_base["rank_acc"] = per_ds_base.groupby("dataset")["acc_mean"].rank(
        ascending=False, method="average"
    )
    per_ds_base["rank_auc"] = per_ds_base.groupby("dataset")["auc_mean"].rank(
        ascending=False, method="average"
    )

    overall_ranks = (
        per_ds_base.groupby("model", observed=True)
        .agg(avg_rank_acc=("rank_acc", "mean"), avg_rank_auc=("rank_auc", "mean"))
        .reset_index()
    )
    # Per-seed macro average across datasets, then mean ± std over seeds.
    base_seed_macro = (
        base_df.groupby(["seed", "model"], observed=True)
        .agg(
            test_accuracy=("test_accuracy", "mean"),
            test_roc_auc=("test_roc_auc", "mean"),
            fit_time_sec=("fit_time_sec", "mean"),
        )
        .reset_index()
    )
    overall_base = (
        base_seed_macro.groupby("model", observed=True)
        .agg(
            n_seeds=("seed", "nunique"),
            acc_mean=("test_accuracy", "mean"),
            acc_std=("test_accuracy", "std"),
            auc_mean=("test_roc_auc", "mean"),
            auc_std=("test_roc_auc", "std"),
            fit_time_mean=("fit_time_sec", "mean"),
        )
        .reset_index()
        .merge(overall_ranks, on="model", how="left")
    )
    overall_base["dataset"] = "OVERALL"
    overall_base["acc_std"] = overall_base["acc_std"].fillna(0.0)
    overall_base["auc_std"] = overall_base["auc_std"].fillna(0.0)
    overall_base = overall_base.rename(
        columns={"avg_rank_acc": "rank_acc", "avg_rank_auc": "rank_auc"}
    )

    baseline_summary = pd.concat(
        [per_ds_base, overall_base[per_ds_base.columns]],
        ignore_index=True,
    )

    # ------------------------------------------------------------------
    # 2. Noise Stress Test summary (includes p = 0.0 from baseline)
    # ------------------------------------------------------------------
    noise_df = df[df["experiment"].isin(["baseline", "noise"])].copy()
    noise_df.loc[noise_df["experiment"] == "baseline", "noise_fraction"] = 0.0

    base_lookup = base_df[["dataset", "seed", "model", "test_accuracy", "test_roc_auc"]].rename(
        columns={"test_accuracy": "base_acc", "test_roc_auc": "base_auc"}
    )
    noise_merged = noise_df.merge(base_lookup, on=["dataset", "seed", "model"], how="left")
    noise_merged["acc_delta"] = noise_merged["test_accuracy"] - noise_merged["base_acc"]
    noise_merged["acc_rel_drop_pct"] = (
        100.0 * (noise_merged["base_acc"] - noise_merged["test_accuracy"]) / noise_merged["base_acc"]
    )

    per_ds_noise = (
        noise_merged.groupby(["dataset", "model", "noise_fraction"], observed=True)
        .agg(
            acc_mean=("test_accuracy", "mean"),
            acc_std=("test_accuracy", "std"),
            auc_mean=("test_roc_auc", "mean"),
            auc_std=("test_roc_auc", "std"),
            acc_delta_mean=("acc_delta", "mean"),
            acc_rel_drop_pct_mean=("acc_rel_drop_pct", "mean"),
        )
        .reset_index()
    )
    noise_seed_macro = (
        noise_merged.groupby(["seed", "model", "noise_fraction"], observed=True)
        .agg(
            test_accuracy=("test_accuracy", "mean"),
            test_roc_auc=("test_roc_auc", "mean"),
            acc_delta=("acc_delta", "mean"),
            acc_rel_drop_pct=("acc_rel_drop_pct", "mean"),
        )
        .reset_index()
    )
    overall_noise = (
        noise_seed_macro.groupby(["model", "noise_fraction"], observed=True)
        .agg(
            acc_mean=("test_accuracy", "mean"),
            acc_std=("test_accuracy", "std"),
            auc_mean=("test_roc_auc", "mean"),
            auc_std=("test_roc_auc", "std"),
            acc_delta_mean=("acc_delta", "mean"),
            acc_rel_drop_pct_mean=("acc_rel_drop_pct", "mean"),
        )
        .reset_index()
    )
    overall_noise["dataset"] = "OVERALL"
    noise_summary = pd.concat(
        [per_ds_noise, overall_noise[per_ds_noise.columns]],
        ignore_index=True,
    )
    noise_summary["acc_std"] = noise_summary["acc_std"].fillna(0.0)
    noise_summary["auc_std"] = noise_summary["auc_std"].fillna(0.0)

    # ------------------------------------------------------------------
    # 3. Rotation Stress Test summary (Original vs. Rotated + relative drop)
    # ------------------------------------------------------------------
    rot_df = df[df["experiment"] == "rotation"][
        ["dataset", "seed", "model", "test_accuracy", "test_roc_auc"]
    ].rename(columns={"test_accuracy": "rot_acc", "test_roc_auc": "rot_auc"})

    rot_paired = base_lookup.merge(rot_df, on=["dataset", "seed", "model"], how="inner")
    rot_paired["acc_delta"] = rot_paired["rot_acc"] - rot_paired["base_acc"]
    rot_paired["acc_rel_drop_pct"] = (
        100.0 * (rot_paired["base_acc"] - rot_paired["rot_acc"]) / rot_paired["base_acc"]
    )

    per_ds_rot = (
        rot_paired.groupby(["dataset", "model"], observed=True)
        .agg(
            orig_acc_mean=("base_acc", "mean"),
            orig_acc_std=("base_acc", "std"),
            rot_acc_mean=("rot_acc", "mean"),
            rot_acc_std=("rot_acc", "std"),
            orig_auc_mean=("base_auc", "mean"),
            orig_auc_std=("base_auc", "std"),
            rot_auc_mean=("rot_auc", "mean"),
            rot_auc_std=("rot_auc", "std"),
            acc_delta_mean=("acc_delta", "mean"),
            acc_rel_drop_pct_mean=("acc_rel_drop_pct", "mean"),
        )
        .reset_index()
    )
    rot_seed_macro = (
        rot_paired.groupby(["seed", "model"], observed=True)
        .agg(
            base_acc=("base_acc", "mean"),
            rot_acc=("rot_acc", "mean"),
            base_auc=("base_auc", "mean"),
            rot_auc=("rot_auc", "mean"),
            acc_delta=("acc_delta", "mean"),
            acc_rel_drop_pct=("acc_rel_drop_pct", "mean"),
        )
        .reset_index()
    )
    overall_rot = (
        rot_seed_macro.groupby("model", observed=True)
        .agg(
            orig_acc_mean=("base_acc", "mean"),
            orig_acc_std=("base_acc", "std"),
            rot_acc_mean=("rot_acc", "mean"),
            rot_acc_std=("rot_acc", "std"),
            orig_auc_mean=("base_auc", "mean"),
            orig_auc_std=("base_auc", "std"),
            rot_auc_mean=("rot_auc", "mean"),
            rot_auc_std=("rot_auc", "std"),
            acc_delta_mean=("acc_delta", "mean"),
            acc_rel_drop_pct_mean=("acc_rel_drop_pct", "mean"),
        )
        .reset_index()
    )
    overall_rot["dataset"] = "OVERALL"
    rotation_summary = pd.concat(
        [per_ds_rot, overall_rot[per_ds_rot.columns]],
        ignore_index=True,
    )
    for col in ("orig_acc_std", "rot_acc_std", "orig_auc_std", "rot_auc_std"):
        rotation_summary[col] = rotation_summary[col].fillna(0.0)

    return {
        "baseline": pd.DataFrame(baseline_summary),
        "noise": pd.DataFrame(noise_summary),
        "rotation": pd.DataFrame(rotation_summary),
    }


def print_console_summary(summaries: dict[str, pd.DataFrame]) -> None:
    """Print clean aggregated mean ± std tables to the terminal."""
    if not summaries:
        print("No OpenML results available to summarize.")
        return

    print("\n" + "=" * 96)
    print("OPENML SUITE 337 — BASELINE SUMMARY (Macro-Avg across Datasets; mean ± std over seeds)")
    print("=" * 96)
    base_overall = summaries["baseline"][summaries["baseline"]["dataset"] == "OVERALL"]
    for _, row in base_overall.iterrows():
        print(
            f"  {str(row['model']):14s} | "
            f"Acc = {row['acc_mean'] * 100:5.2f} ± {row['acc_std'] * 100:4.2f}% | "
            f"AUC = {row['auc_mean']:.4f} ± {row['auc_std']:.4f} | "
            f"AvgRank(Acc) = {row['rank_acc']:.2f} | "
            f"Fit = {row['fit_time_mean']:.2f}s"
        )

    print("\nPer-Dataset Baseline Accuracy (mean ± std % over seeds):")
    per_ds = summaries["baseline"][summaries["baseline"]["dataset"] != "OVERALL"]
    for ds_name, grp in per_ds.groupby("dataset", sort=False):
        parts = [
            f"{str(r['model'])}={r['acc_mean'] * 100:5.2f}±{r['acc_std'] * 100:4.2f}%"
            for _, r in grp.iterrows()
        ]
        print(f"  {ds_name:16s} | " + " | ".join(parts))

    print("\n" + "=" * 96)
    print("STRESS TEST 1 — UNINFORMATIVE GAUSSIAN NOISE (OVERALL Accuracy % & Rel. Drop)")
    print("=" * 96)
    noise_overall = summaries["noise"][summaries["noise"]["dataset"] == "OVERALL"]
    for model_name, grp in noise_overall.groupby("model", observed=True):
        grp_sorted = grp.sort_values("noise_fraction")
        entries = [
            f"p={r['noise_fraction']:.2f}: {r['acc_mean'] * 100:5.2f}% ({r['acc_delta_mean'] * 100:+5.2f}pp)"
            for _, r in grp_sorted.iterrows()
        ]
        max_row = grp_sorted.iloc[-1]
        print(
            f"  {str(model_name):14s} | "
            + " | ".join(entries)
            + f" | RelDrop@max={max_row['acc_rel_drop_pct_mean']:+.2f}%"
        )

    print("\n" + "=" * 96)
    print("STRESS TEST 2 — ORTHOGONAL ROTATION INVARIANCE (OVERALL Original vs. Rotated)")
    print("=" * 96)
    rot_overall = summaries["rotation"][summaries["rotation"]["dataset"] == "OVERALL"]
    for _, row in rot_overall.iterrows():
        print(
            f"  {str(row['model']):14s} | "
            f"Orig = {row['orig_acc_mean'] * 100:5.2f} ± {row['orig_acc_std'] * 100:4.2f}% | "
            f"Rot = {row['rot_acc_mean'] * 100:5.2f} ± {row['rot_acc_std'] * 100:4.2f}% | "
            f"Delta = {row['acc_delta_mean'] * 100:+6.2f}pp | "
            f"RelDrop = {row['acc_rel_drop_pct_mean']:+6.2f}%"
        )
    print("=" * 96 + "\n")


def run_openml_benchmark(
    datasets: list[str],
    seeds: list[int],
    noise_fractions: list[float],
    smoke: bool = False,
    overwrite: bool = False,
) -> dict[str, pd.DataFrame]:
    """Execute the OpenML benchmark with incremental checkpointing and VRAM cleanup."""
    ensure_dir(config.TABLES_DIR)
    prefix = "openml_smoke" if smoke else "openml"
    raw_csv_path = config.TABLES_DIR / f"{prefix}_raw_results.csv"
    baseline_csv_path = config.TABLES_DIR / f"{prefix}_baseline_summary.csv"
    noise_csv_path = config.TABLES_DIR / f"{prefix}_noise_summary.csv"
    rotation_csv_path = config.TABLES_DIR / f"{prefix}_rotation_summary.csv"

    if overwrite and raw_csv_path.exists():
        raw_csv_path.unlink()

    _, done_keys = _load_existing_checkpoint(raw_csv_path)
    if done_keys:
        logger.info("Resuming from checkpoint %s (%d completed model runs).", raw_csv_path.name, len(done_keys))

    n_conditions = 1 + sum(1 for p in noise_fractions if float(p) > 0.0) + 1
    total_steps = len(datasets) * len(seeds) * n_conditions * len(MODEL_KEYS)

    logger.info(
        "Starting OpenML benchmark (smoke=%s) | datasets=%s | seeds=%s | noise_fractions=%s | total_runs=%d",
        smoke,
        datasets,
        seeds,
        noise_fractions,
        total_steps,
    )

    with track_duration() as total_timer:
        with tqdm(total=total_steps, desc="OpenML Benchmark", unit="run") as pbar:
            for ds_name in datasets:
                ds_meta_logged = False
                for seed in seeds:
                    set_all_seeds(seed)
                    split = load_openml_dataset(
                        dataset_name=ds_name,
                        seed=seed,
                        max_samples=config.OPENML_MAX_SAMPLES,
                        log_metadata=False,
                    )
                    if not smoke and not ds_meta_logged:
                        update_dataset_metadata(ds_name, split.metadata)
                        ds_meta_logged = True

                    seed_rows = _run_dataset_seed(
                        split=split,
                        noise_fractions=noise_fractions,
                        done_keys=done_keys,
                        smoke=smoke,
                        pbar=pbar,
                    )
                    if seed_rows:
                        save_dataframe_csv(pd.DataFrame(seed_rows), raw_csv_path, append=True)

                logger.info("Finished dataset '%s' (checkpoint saved to %s).", ds_name, raw_csv_path.name)

    # Reload full checkpointed CSV so summary tables reflect all completed datasets/seeds.
    full_raw_df = pd.read_csv(raw_csv_path)
    full_raw_df = full_raw_df.drop_duplicates(
        subset=["dataset", "seed", "experiment", "noise_fraction", "model"],
        keep="last",
    ).reset_index(drop=True)
    save_dataframe_csv(full_raw_df, raw_csv_path, append=False)

    summaries = build_summary_tables(full_raw_df)
    if summaries:
        save_dataframe_csv(summaries["baseline"], baseline_csv_path, append=False)
        save_dataframe_csv(summaries["noise"], noise_csv_path, append=False)
        save_dataframe_csv(summaries["rotation"], rotation_csv_path, append=False)

    if not smoke:
        timing_by_model = (
            full_raw_df.groupby("model")
            .agg(
                total_runs=("fit_time_sec", "count"),
                mean_fit_time_sec=("fit_time_sec", "mean"),
                total_fit_time_sec=("fit_time_sec", "sum"),
                mean_predict_time_sec=("predict_time_sec", "mean"),
                total_predict_time_sec=("predict_time_sec", "sum"),
            )
            .round(4)
            .to_dict(orient="index")
        )
        tabpfn_rows = full_raw_df[full_raw_df["model"] == "TabPFN"]
        tabpfn_stats = {
            "any_subsampled": bool(tabpfn_rows["tabpfn_was_subsampled"].fillna(False).any()),
            "min_train_used": (
                int(tabpfn_rows["tabpfn_n_train_used"].dropna().min())
                if not tabpfn_rows["tabpfn_n_train_used"].dropna().empty
                else None
            ),
            "max_train_used": (
                int(tabpfn_rows["tabpfn_n_train_used"].dropna().max())
                if not tabpfn_rows["tabpfn_n_train_used"].dropna().empty
                else None
            ),
        }
        update_experiment_metadata(
            "openml_benchmark",
            {
                "datasets_completed": sorted(full_raw_df["dataset"].unique().tolist()),
                "seeds_completed": sorted(int(s) for s in full_raw_df["seed"].unique().tolist()),
                "noise_fractions": config.NOISE_FRACTIONS,
                "total_model_runs": int(len(full_raw_df)),
                "last_invocation_elapsed_sec": total_timer["elapsed_sec"],
                "timings_by_model": timing_by_model,
                "tabpfn_sampling_summary": tabpfn_stats,
            },
        )

    print_console_summary(summaries)
    logger.info(
        "OpenML benchmark complete in %.1fs | outputs saved in %s",
        total_timer["elapsed_sec"],
        config.TABLES_DIR,
    )
    return summaries


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for OpenML benchmark execution."""
    parser = argparse.ArgumentParser(
        description="Run OpenML Suite 337 tabular benchmark with Gaussian noise & rotation stress tests."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast end-to-end CUDA check (1 dataset, 1 seed, reduced epochs/fractions).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional subset of OpenML Suite 337 datasets to run (resumes into main CSV).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional list of random seeds (default: config.SEEDS).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore existing checkpoint CSV and rerun from scratch.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        datasets = args.datasets or config.SMOKE_CONFIG["openml_datasets"]
        seeds = args.seeds or config.SMOKE_CONFIG["seeds"]
        noise_fractions = config.SMOKE_CONFIG["noise_fractions"]
        run_openml_benchmark(
            datasets=datasets,
            seeds=seeds,
            noise_fractions=noise_fractions,
            smoke=True,
            overwrite=True,
        )
    else:
        datasets = args.datasets or config.OPENML_DATASETS
        seeds = args.seeds or config.SEEDS
        run_openml_benchmark(
            datasets=datasets,
            seeds=seeds,
            noise_fractions=config.NOISE_FRACTIONS,
            smoke=False,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
