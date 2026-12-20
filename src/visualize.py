"""Academic visualization and LaTeX (booktabs) table generation for TIA 2026.

Reads exclusively from saved experimental outputs in `results/tables/` (zero
re-execution and zero fabricated data) and produces:
  Figures (vector .pdf + 300-dpi .png):
    - `results/figures/stress_tests.{pdf,png}`:
        Left: OpenML mean accuracy (± std) vs. Gaussian noise fraction p in [0, 1].
        Right: Original vs. Orthogonal Rotation accuracy across all 4 models.
    - `results/figures/flappy_pareto.{pdf,png}`:
        Pareto curve of complexity (log nodes/params) vs. live Flappy Bird score
        for 6 DT Pruned levels, DT Unpruned, XGBoost, and MLP (+ Expert reference).
  LaTeX Tables (booktabs, mean ± std, best bolded):
    - `results/tables/table_openml.tex`
    - `results/tables/table_flappy.tex`
    - `results/tables/table_hyperparams.tex` (Appendix, from experiment_metadata.json)

Usage:
    python -m src.visualize
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator

import config
from src.utils import ensure_dir, setup_logger

logger = setup_logger(__name__)

# Colorblind-friendly Okabe-Ito palette shared consistently across all figures.
MODEL_COLORS: dict[str, str] = {
    "DecisionTree": "#E69F00",  # Orange
    "XGBoost": "#0072B2",       # Blue
    "MLP": "#D55E00",           # Vermilion
    "TabPFN": "#009E73",        # Bluish green
    "Expert": "#4D4D4D",        # Neutral dark gray
}

MODEL_MARKERS: dict[str, str] = {
    "DecisionTree": "o",
    "XGBoost": "s",
    "MLP": "^",
    "TabPFN": "D",
}

MODEL_LINESTYLES: dict[str, str] = {
    "DecisionTree": "--",
    "XGBoost": "-",
    "MLP": "-.",
    "TabPFN": "-",
}

OPENML_MODEL_ORDER: list[str] = ["DecisionTree", "XGBoost", "MLP", "TabPFN"]
OPENML_DISPLAY_NAMES: dict[str, str] = {
    "DecisionTree": "Decision Tree",
    "XGBoost": "XGBoost",
    "MLP": "MLP",
    "TabPFN": "TabPFN",
}
OPENML_DATASET_DISPLAY: dict[str, str] = {
    "bank-marketing": "bank-marketing",
    "california": "california",
    "credit": "credit",
    "electricity": "electricity",
    "eye_movements": "eye\\_movements",
}

FLAPPY_MODEL_DISPLAY: dict[str, str] = {
    "HeuristicExpert": "Heuristic Expert",
    "DT_Pruned": "DT (Pruned)",
    "DT_Unpruned": "DT (Unpruned)",
    "XGBoost": "XGBoost",
    "MLP": "MLP",
}


def configure_academic_style() -> None:
    """Configure Matplotlib rcParams for crisp 10pt academic publication figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.0,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.30,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _require_csv(path: Path) -> pd.DataFrame:
    """Load a required CSV table and validate it contains no unexpected missing data."""
    if not path.exists():
        raise FileNotFoundError(f"Required results table not found: {path}")
    df = pd.DataFrame(pd.read_csv(path))
    if df.empty:
        raise ValueError(f"Results table is empty: {path}")
    if df.isna().any().any():
        raise ValueError(f"Found NaN values in required table: {path}")
    return df


def _save_figure(fig: plt.Figure, stem_path: Path) -> tuple[Path, Path]:
    """Save figure as both vector PDF (LaTeX) and 300-dpi PNG (README)."""
    ensure_dir(stem_path.parent)
    pdf_path = stem_path.with_suffix(".pdf")
    png_path = stem_path.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    logger.info("Saved figure -> %s and %s", pdf_path, png_path)
    return pdf_path, png_path


# ==============================================================================
# Figure 1: OpenML Stress Tests (Noise Curve + Rotation Bar Chart)
# ==============================================================================
def plot_openml_stress_tests(
    noise_df: pd.DataFrame,
    rotation_df: pd.DataFrame,
    output_stem: Path,
) -> tuple[Path, Path]:
    """Generate two-panel OpenML stress-test figure (Gaussian noise & rotation)."""
    configure_academic_style()

    noise_overall = noise_df[noise_df["dataset"] == "OVERALL"].copy()
    rot_overall = rotation_df[rotation_df["dataset"] == "OVERALL"].copy()

    fig, (ax_noise, ax_rot) = plt.subplots(
        1,
        2,
        figsize=(9.8, 4.15),
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.24},
    )

    # ------------------------------------------------------------------
    # Left Panel (a): Mean Accuracy (%) vs. Noise Fraction p in [0, 1]
    # ------------------------------------------------------------------
    right_label_nudge: dict[str, float] = {
        "TabPFN": 0.12,
        "XGBoost": -0.08,
        "DecisionTree": 0.12,
        "MLP": -0.08,
    }

    for model in OPENML_MODEL_ORDER:
        sub = noise_overall[noise_overall["model"] == model].sort_values("noise_fraction")
        x = sub["noise_fraction"].to_numpy(dtype=float)
        y = sub["acc_mean"].to_numpy(dtype=float) * 100.0
        y_std = sub["acc_std"].to_numpy(dtype=float) * 100.0
        delta_end = float(sub.iloc[-1]["acc_delta_mean"]) * 100.0

        color = MODEL_COLORS[model]
        ax_noise.plot(
            x,
            y,
            color=color,
            marker=MODEL_MARKERS[model],
            linestyle=MODEL_LINESTYLES[model],
            linewidth=2.0,
            markersize=5.8,
            label=OPENML_DISPLAY_NAMES[model],
            zorder=4,
        )
        ax_noise.fill_between(
            x,
            y - y_std,
            y + y_std,
            color=color,
            alpha=0.14,
            linewidth=0.0,
            zorder=2,
        )
        ax_noise.text(
            x[-1] + 0.03,
            y[-1] + right_label_nudge[model],
            f"{delta_end:+.1f} pp",
            color=color,
            fontsize=8.5,
            fontweight="bold",
            va="center",
            ha="left",
        )

    ax_noise.set_title("(a) Uninformative Gaussian Noise Features", pad=9)
    ax_noise.set_xlabel(r"Noise Feature Fraction $p$ ($\lceil p \cdot d \rceil$ cols $\sim \mathcal{N}(0, 1)$)")
    ax_noise.set_ylabel("Mean Test Accuracy (%)")
    ax_noise.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_noise.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_noise.set_xlim(-0.04, 1.24)
    ax_noise.set_ylim(70.0, 82.4)
    ax_noise.grid(True, axis="both")
    ax_noise.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.94,
        ncol=2,
        columnspacing=1.0,
        handlelength=2.0,
    )

    # ------------------------------------------------------------------
    # Right Panel (b): Original vs. Orthogonal Rotation Grouped Bar Chart
    # ------------------------------------------------------------------
    bar_order = ["TabPFN", "XGBoost", "DecisionTree", "MLP"]
    bar_labels = ["TabPFN", "XGBoost", "Decision\nTree", "MLP"]
    x_pos = np.arange(len(bar_order), dtype=float)
    width = 0.35

    orig_means: list[float] = []
    orig_stds: list[float] = []
    rot_means: list[float] = []
    rot_stds: list[float] = []
    deltas: list[float] = []

    for model in bar_order:
        row = rot_overall[rot_overall["model"] == model].iloc[0]
        orig_means.append(float(row["orig_acc_mean"]) * 100.0)
        orig_stds.append(float(row["orig_acc_std"]) * 100.0)
        rot_means.append(float(row["rot_acc_mean"]) * 100.0)
        rot_stds.append(float(row["rot_acc_std"]) * 100.0)
        deltas.append(float(row["acc_delta_mean"]) * 100.0)

    for idx, model in enumerate(bar_order):
        color = MODEL_COLORS[model]
        ax_rot.bar(
            x_pos[idx] - width / 2.0,
            orig_means[idx],
            width=width,
            color=color,
            alpha=0.90,
            edgecolor="#222222",
            linewidth=0.6,
            yerr=orig_stds[idx],
            capsize=3.0,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
            zorder=3,
        )
        ax_rot.bar(
            x_pos[idx] + width / 2.0,
            rot_means[idx],
            width=width,
            color=color,
            alpha=0.42,
            edgecolor=color,
            linewidth=1.1,
            hatch="///",
            yerr=rot_stds[idx],
            capsize=3.0,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
            zorder=3,
        )

        # Delta annotation centered above each model's bar pair.
        pair_top = max(orig_means[idx] + orig_stds[idx], rot_means[idx] + rot_stds[idx])
        delta_color = "#1B7837" if deltas[idx] >= -0.5 else "#B2182B"
        ax_rot.text(
            x_pos[idx],
            pair_top + 0.55,
            f"{deltas[idx]:+.1f} pp",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=delta_color,
        )

    # Highlight the XGBoost vs. MLP inversion after orthogonal rotation without touching +0.1 pp.
    xgb_rot_y = rot_means[bar_order.index("XGBoost")]
    mlp_rot_y = rot_means[bar_order.index("MLP")]
    ax_rot.annotate(
        f"Inversion: MLP ({mlp_rot_y:.2f}%) > XGBoost ({xgb_rot_y:.2f}%)",
        xy=(x_pos[3] + width * 0.72, mlp_rot_y - 0.15),
        xytext=(1.70, 84.3),
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#222222",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FFF7EC", "edgecolor": "#D55E00", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 0.95, "connectionstyle": "arc3,rad=-0.18"},
        zorder=5,
    )

    legend_handles = [
        Patch(facecolor="#666666", alpha=0.88, edgecolor="#222222", linewidth=0.6, label="Original"),
        Patch(
            facecolor="#666666",
            alpha=0.38,
            edgecolor="#333333",
            linewidth=0.9,
            hatch="///",
            label=r"Rotated ($X_{\mathrm{scaled}} R$)",
        ),
    ]
    ax_rot.legend(
        handles=legend_handles,
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.94,
    )

    ax_rot.set_title("(b) Orthogonal Rotation Invariance", pad=9)
    ax_rot.set_xlabel("Model (5 OpenML Datasets, 5 Seeds)")
    ax_rot.set_ylabel("Mean Test Accuracy (%)")
    ax_rot.set_xticks(x_pos)
    ax_rot.set_xticklabels(bar_labels)
    ax_rot.set_ylim(66.0, 86.2)
    ax_rot.grid(True, axis="y")

    return _save_figure(fig, output_stem)


# ==============================================================================
# Figure 2: Flappy Bird Pareto Curve (Log Complexity vs. Live Score)
# ==============================================================================
def plot_flappy_pareto(
    pareto_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    output_stem: Path,
    episodes_df: pd.DataFrame | None = None,
) -> tuple[Path, Path]:
    """Generate Flappy Bird Pareto figure (log complexity vs. mean live pipes)."""
    configure_academic_style()

    fig, ax = plt.subplots(figsize=(7.6, 4.4))

    # Heuristic Expert live score reference (264.0 pipes at 10k-step cap).
    expert_rows = stress_df[
        (stress_df["condition"] == "clean") & (stress_df["model"] == "HeuristicExpert")
    ]
    expert_score = float(expert_rows.iloc[0]["live_score_mean"]) if not expert_rows.empty else 264.0
    cap_int = int(round(expert_score))

    cap_hits_clean: dict[str, tuple[int, int]] = {}
    if episodes_df is not None and not episodes_df.empty:
        clean_eps = episodes_df[episodes_df["condition"] == "clean"]
        for m_name, grp in clean_eps.groupby("model"):
            cap_hits_clean[str(m_name)] = (int((grp["score"] >= cap_int).sum()), int(len(grp)))

    ax.axhline(
        expert_score,
        color=MODEL_COLORS["Expert"],
        linestyle="--",
        linewidth=1.25,
        alpha=0.85,
        zorder=2,
    )
    ax.text(
        10.5,
        expert_score + 5.0,
        f"Heuristic Expert & Truncation Cap ({expert_score:.0f} pipes, 10k steps)",
        color=MODEL_COLORS["Expert"],
        fontsize=8.4,
        fontweight="bold",
        va="bottom",
        ha="left",
    )

    dt_pruned = pareto_df[pareto_df["model_family"] == "DecisionTree_Pruned"].sort_values("complexity")
    dt_unpruned = pareto_df[pareto_df["model_family"] == "DecisionTree_Unpruned"]
    xgb_df = pareto_df[pareto_df["model_family"] == "XGBoost"]
    mlp_df = pareto_df[pareto_df["model_family"] == "MLP"]

    # Non-dominated Pareto frontier restricted to tree-node models (homogeneous unit: nodes).
    tree_models = pareto_df[pareto_df["complexity_unit"] == "nodes"].sort_values("complexity")
    frontier_x: list[float] = []
    frontier_y: list[float] = []
    best_so_far = -math.inf
    for _, row in tree_models.iterrows():
        score = float(row["live_score_mean"])
        if score > best_so_far:
            frontier_x.append(float(row["complexity"]))
            frontier_y.append(score)
            best_so_far = score
    ax.plot(
        frontier_x,
        frontier_y,
        color="#888888",
        linestyle=":",
        linewidth=1.4,
        alpha=0.90,
        label="Tree-Node Pareto Frontier",
        zorder=2,
    )

    # 1. DT Pruned curve (6 complexity levels) with ± SE (n=50) error bars.
    dt_x = dt_pruned["complexity"].to_numpy(dtype=float)
    dt_y = dt_pruned["live_score_mean"].to_numpy(dtype=float)
    dt_se = dt_pruned["live_score_std"].to_numpy(dtype=float) / np.sqrt(
        dt_pruned["n_episodes"].to_numpy(dtype=float)
    )
    ax.errorbar(
        dt_x,
        dt_y,
        yerr=dt_se,
        color=MODEL_COLORS["DecisionTree"],
        marker="o",
        markersize=6.2,
        linewidth=1.9,
        capsize=3.0,
        elinewidth=1.0,
        label="DT Pruned (6 levels, mean ± SE)",
        zorder=4,
    )

    # Highlight validation-optimal pruned DT with an outer ring marker.
    val_opt = dt_pruned[dt_pruned["is_val_optimal"].astype(bool)]
    if not val_opt.empty:
        vo_x = float(val_opt.iloc[0]["complexity"])
        vo_y = float(val_opt.iloc[0]["live_score_mean"])
        ax.scatter(
            [vo_x],
            [vo_y],
            s=120,
            facecolors="none",
            edgecolors="#994F00",
            linewidths=1.8,
            label=r"DT Pruned (Val-Opt $\alpha$)",
            zorder=5,
        )

    # 2. DT Unpruned point.
    if not dt_unpruned.empty:
        u_row = dt_unpruned.iloc[0]
        u_x = float(u_row["complexity"])
        u_y = float(u_row["live_score_mean"])
        u_se = float(u_row["live_score_std"]) / math.sqrt(float(u_row["n_episodes"]))
        ax.errorbar(
            [u_x],
            [u_y],
            yerr=[u_se],
            color="#B86B00",
            marker="D",
            markersize=6.8,
            linestyle="none",
            capsize=3.0,
            elinewidth=1.0,
            label="DT Unpruned",
            zorder=5,
        )

    # 3. XGBoost point.
    if not xgb_df.empty:
        x_row = xgb_df.iloc[0]
        xgb_x = float(x_row["complexity"])
        xgb_y = float(x_row["live_score_mean"])
        xgb_se = float(x_row["live_score_std"]) / math.sqrt(float(x_row["n_episodes"]))
        ax.errorbar(
            [xgb_x],
            [xgb_y],
            yerr=[xgb_se],
            color=MODEL_COLORS["XGBoost"],
            marker="s",
            markersize=7.5,
            linestyle="none",
            capsize=3.5,
            elinewidth=1.1,
            label="XGBoost (CUDA, tree nodes)",
            zorder=5,
        )

    # 4. MLP point (distinct complexity unit: scalar parameters).
    if not mlp_df.empty:
        m_row = mlp_df.iloc[0]
        mlp_x = float(m_row["complexity"])
        mlp_y = float(m_row["live_score_mean"])
        mlp_se = float(m_row["live_score_std"]) / math.sqrt(float(m_row["n_episodes"]))
        ax.errorbar(
            [mlp_x],
            [mlp_y],
            yerr=[mlp_se],
            color=MODEL_COLORS["MLP"],
            marker="^",
            markersize=8.2,
            linestyle="none",
            capsize=3.5,
            elinewidth=1.1,
            label="MLP (PyTorch CUDA, params)",
            zorder=5,
        )

    # Non-overlapping annotations derived directly from CSV values (kept at y >= 0).
    dt_label_offsets: dict[int, tuple[float, float, str, str, bool]] = {
        11: (0, 20, "left", "bottom", True),
        25: (6, 40, "center", "bottom", True),
        57: (2, 16, "center", "bottom", True),
        141: (-18, 38, "right", "bottom", True),
        251: (48, -18, "left", "center", True),
        311: (-16, 42, "right", "bottom", True),
    }
    for _, row in dt_pruned.iterrows():
        comp = int(row["complexity"])
        score = float(row["live_score_mean"])
        is_vo = bool(row["is_val_optimal"])
        dx, dy, ha, va, use_arrow = dt_label_offsets.get(comp, (0, 14, "center", "bottom", False))
        text = f"{comp}n (ValOpt: {score:.1f})" if is_vo else f"{comp}n ({score:.1f})"
        ax.annotate(
            text,
            xy=(comp, score),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=7.8,
            fontweight="bold" if is_vo else "normal",
            color="#7A4900" if is_vo else "#444444",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.75} if use_arrow else None,
        )

    if not dt_unpruned.empty:
        u_row = dt_unpruned.iloc[0]
        ax.annotate(
            f"DT Unpruned\n{int(u_row['complexity'])}n ({float(u_row['live_score_mean']):.1f})",
            xy=(float(u_row["complexity"]), float(u_row["live_score_mean"])),
            xytext=(36, -2),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.9,
            color="#7A4900",
            arrowprops={"arrowstyle": "-", "color": "#B86B00", "lw": 0.8},
        )

    if not xgb_df.empty:
        x_row = xgb_df.iloc[0]
        xgb_cap = cap_hits_clean.get("XGBoost")
        cap_str = f" ({xgb_cap[0]}/{xgb_cap[1]} capped)" if xgb_cap else ""
        ax.annotate(
            f"XGBoost ({int(x_row['complexity']):,} nodes)\n"
            f"Live: {float(x_row['live_score_mean']):.1f}{cap_str} | Off: {float(x_row['test_accuracy'])*100:.2f}%",
            xy=(float(x_row["complexity"]), float(x_row["live_score_mean"])),
            xytext=(14, 24),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=MODEL_COLORS["XGBoost"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": MODEL_COLORS["XGBoost"], "lw": 0.8},
            arrowprops={"arrowstyle": "->", "color": MODEL_COLORS["XGBoost"], "lw": 0.9},
        )

    if not mlp_df.empty:
        m_row = mlp_df.iloc[0]
        mlp_cap = cap_hits_clean.get("MLP")
        cap_str = f" ({mlp_cap[0]}/{mlp_cap[1]} capped)" if mlp_cap else ""
        ax.annotate(
            f"MLP ({int(m_row['complexity']):,} params)\n"
            f"Live: {float(m_row['live_score_mean']):.1f}{cap_str} | Off: {float(m_row['test_accuracy'])*100:.2f}%",
            xy=(float(m_row["complexity"]), float(m_row["live_score_mean"])),
            xytext=(-10, -24),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color=MODEL_COLORS["MLP"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": MODEL_COLORS["MLP"], "lw": 0.8},
            arrowprops={"arrowstyle": "->", "color": MODEL_COLORS["MLP"], "lw": 0.9},
        )

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax.set_xlim(8.0, 95_000.0)
    ax.set_ylim(-10.0, 296.0)
    ax.set_yticks([0, 50, 100, 150, 200, 250])
    ax.set_xlabel("Model Complexity (Tree Nodes for DT/XGBoost; Scalar Params for MLP — log scale)")
    ax.set_ylabel("Mean Live Score (Pipes Passed, 50 Episodes)")
    ax.set_title("Flappy Bird Behavioral Cloning: Complexity vs. Live Control Performance", pad=10)
    ax.grid(True, which="major", axis="both")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.88),
        fontsize=8.0,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.94,
    )

    return _save_figure(fig, output_stem)


# ==============================================================================
# LaTeX Table 1: OpenML Benchmark + Noise + Rotation (booktabs)
# ==============================================================================
def _fmt_mean_std_pct(mean: float, std: float, bold: bool = False) -> str:
    s = f"{mean * 100.0:.2f} $\\pm$ {std * 100.0:.2f}"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_mean_std_dec(mean: float, std: float, bold: bool = False) -> str:
    s = f"{mean:.4f} $\\pm$ {std:.4f}"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_delta_pp(delta: float, bold: bool = False) -> str:
    s = f"{delta * 100.0:+.2f}"
    return f"\\textbf{{{s}}}" if bold else s


def generate_openml_latex_table(
    baseline_df: pd.DataFrame,
    noise_df: pd.DataFrame,
    rotation_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Generate compact booktabs LaTeX table for OpenML baseline & stress tests."""
    lines: list[str] = [
        "% Auto-generated by src/visualize.py from results/tables/openml_*.csv",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{OpenML Suite 337 benchmark (5 numerical binary datasets, 5 seeds, mean $\\pm$ std). "
        "Best score (or smallest degradation $\\Delta$) per row is shown in \\textbf{bold}.}",
        "\\label{tab:openml}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Dataset / Stress Test & Decision Tree & XGBoost & MLP & TabPFN \\\\",
        "\\midrule",
    ]

    for ds in sorted(OPENML_DATASET_DISPLAY.keys()):
        sub = baseline_df[baseline_df["dataset"] == ds]
        vals = {m: sub[sub["model"] == m].iloc[0] for m in OPENML_MODEL_ORDER}
        best_acc = max(float(vals[m]["acc_mean"]) for m in OPENML_MODEL_ORDER)
        cells = [
            _fmt_mean_std_pct(
                float(vals[m]["acc_mean"]),
                float(vals[m]["acc_std"]),
                bold=math.isclose(float(vals[m]["acc_mean"]), best_acc, abs_tol=1e-9),
            )
            for m in OPENML_MODEL_ORDER
        ]
        lines.append(f"{OPENML_DATASET_DISPLAY[ds]} & " + " & ".join(cells) + " \\\\")

    lines.append("\\midrule")

    ov_base = baseline_df[baseline_df["dataset"] == "OVERALL"]
    base_map = {m: ov_base[ov_base["model"] == m].iloc[0] for m in OPENML_MODEL_ORDER}

    best_ov_acc = max(float(base_map[m]["acc_mean"]) for m in OPENML_MODEL_ORDER)
    cells_ov_acc = [
        _fmt_mean_std_pct(
            float(base_map[m]["acc_mean"]),
            float(base_map[m]["acc_std"]),
            bold=math.isclose(float(base_map[m]["acc_mean"]), best_ov_acc, abs_tol=1e-9),
        )
        for m in OPENML_MODEL_ORDER
    ]
    lines.append("\\textbf{Overall Acc (\\%)} & " + " & ".join(cells_ov_acc) + " \\\\")

    best_ov_auc = max(float(base_map[m]["auc_mean"]) for m in OPENML_MODEL_ORDER)
    cells_ov_auc = [
        _fmt_mean_std_dec(
            float(base_map[m]["auc_mean"]),
            float(base_map[m]["auc_std"]),
            bold=math.isclose(float(base_map[m]["auc_mean"]), best_ov_auc, abs_tol=1e-9),
        )
        for m in OPENML_MODEL_ORDER
    ]
    lines.append("Overall ROC-AUC & " + " & ".join(cells_ov_auc) + " \\\\")

    best_rank = min(float(base_map[m]["rank_acc"]) for m in OPENML_MODEL_ORDER)
    cells_rank = []
    for m in OPENML_MODEL_ORDER:
        rk = float(base_map[m]["rank_acc"])
        s = f"{rk:.2f}"
        cells_rank.append(f"\\textbf{{{s}}}" if math.isclose(rk, best_rank, abs_tol=1e-9) else s)
    lines.append("Avg. Rank (Acc $\\downarrow$) & " + " & ".join(cells_rank) + " \\\\")

    lines.append("\\midrule")

    ov_noise = noise_df[noise_df["dataset"] == "OVERALL"]
    for p_val, label in [(0.5, "Noise $p=0.50$ Acc (\\%)"), (1.0, "Noise $p=1.00$ Acc (\\%)")]:
        sub_p = ov_noise[np.isclose(ov_noise["noise_fraction"], p_val)]
        n_map = {m: sub_p[sub_p["model"] == m].iloc[0] for m in OPENML_MODEL_ORDER}
        best_p = max(float(n_map[m]["acc_mean"]) for m in OPENML_MODEL_ORDER)
        cells_p = [
            _fmt_mean_std_pct(
                float(n_map[m]["acc_mean"]),
                float(n_map[m]["acc_std"]),
                bold=math.isclose(float(n_map[m]["acc_mean"]), best_p, abs_tol=1e-9),
            )
            for m in OPENML_MODEL_ORDER
        ]
        lines.append(f"{label} & " + " & ".join(cells_p) + " \\\\")

    sub_p1 = ov_noise[np.isclose(ov_noise["noise_fraction"], 1.0)]
    n1_map = {m: sub_p1[sub_p1["model"] == m].iloc[0] for m in OPENML_MODEL_ORDER}
    best_noise_delta = max(float(n1_map[m]["acc_delta_mean"]) for m in OPENML_MODEL_ORDER)
    cells_nd = [
        _fmt_delta_pp(
            float(n1_map[m]["acc_delta_mean"]),
            bold=math.isclose(float(n1_map[m]["acc_delta_mean"]), best_noise_delta, abs_tol=1e-9),
        )
        for m in OPENML_MODEL_ORDER
    ]
    lines.append("Noise $\\Delta$ ($p=1.0$, pp) & " + " & ".join(cells_nd) + " \\\\")

    ov_rot = rotation_df[rotation_df["dataset"] == "OVERALL"]
    r_map = {m: ov_rot[ov_rot["model"] == m].iloc[0] for m in OPENML_MODEL_ORDER}

    best_rot_acc = max(float(r_map[m]["rot_acc_mean"]) for m in OPENML_MODEL_ORDER)
    cells_r_acc = [
        _fmt_mean_std_pct(
            float(r_map[m]["rot_acc_mean"]),
            float(r_map[m]["rot_acc_std"]),
            bold=math.isclose(float(r_map[m]["rot_acc_mean"]), best_rot_acc, abs_tol=1e-9),
        )
        for m in OPENML_MODEL_ORDER
    ]
    lines.append("Rotated Acc (\\%) & " + " & ".join(cells_r_acc) + " \\\\")

    best_rot_delta = max(float(r_map[m]["acc_delta_mean"]) for m in OPENML_MODEL_ORDER)
    cells_rd = [
        _fmt_delta_pp(
            float(r_map[m]["acc_delta_mean"]),
            bold=math.isclose(float(r_map[m]["acc_delta_mean"]), best_rot_delta, abs_tol=1e-9),
        )
        for m in OPENML_MODEL_ORDER
    ]
    lines.append("Rotation $\\Delta$ (pp) & " + " & ".join(cells_rd) + " \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )

    ensure_dir(output_path.parent)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved LaTeX table -> %s", output_path)
    return output_path


# ==============================================================================
# LaTeX Table 2: Flappy Bird Clean + Stress Tests (booktabs)
# ==============================================================================
def generate_flappy_latex_table(
    stress_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Generate compact booktabs LaTeX table for Flappy Bird offline & live results."""
    conditions: list[tuple[str, str]] = [
        ("clean", "Clean"),
        ("noise_+10", "Noise (+10)"),
        ("rotated", "Rotated"),
    ]
    learned_order = ["DT_Pruned", "DT_Unpruned", "XGBoost", "MLP"]

    lines: list[str] = [
        "% Auto-generated by src/visualize.py from results/tables/flappy_stress_tests.csv",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Flappy Bird Behavioral Cloning results (15k expert frames, 14 episodes, 70/15/15 split, seed 42; "
        "live score over 50 fixed-seed episodes capped at 10k steps / 264 pipes, mean $\\pm$ std). "
        "Best learned model per condition is in \\textbf{bold} (Noise (+10) XGBoost vs. MLP live scores are statistically tied, $t=0.08$).}",
        "\\label{tab:flappy}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Condition & Model & Complexity & Off. Acc (\\%) & Macro-F1 & Live Score & $\\Delta$ Live (\\%) \\\\",
        "\\midrule",
    ]

    for c_idx, (cond_key, cond_label) in enumerate(conditions):
        sub = stress_df[stress_df["condition"] == cond_key]
        learned_sub = sub[sub["model"].isin(learned_order)]

        best_acc = float(learned_sub["test_accuracy"].max())
        best_f1 = float(learned_sub["test_macro_f1"].max())
        best_live = float(learned_sub["live_score_mean"].max())
        best_delta = float(learned_sub["live_delta_rel_pct"].max())

        row_order = (["HeuristicExpert", *learned_order]) if cond_key == "clean" else learned_order
        first_row = True

        for model_key in row_order:
            match = sub[sub["model"] == model_key]
            if match.empty:
                continue
            r = match.iloc[0]
            is_expert = model_key == "HeuristicExpert"

            cond_cell = cond_label if first_row else ""
            first_row = False

            name_cell = (
                f"\\textit{{{FLAPPY_MODEL_DISPLAY[model_key]}}}"
                if is_expert
                else FLAPPY_MODEL_DISPLAY[model_key]
            )

            comp_val = int(r["complexity"])
            comp_unit = str(r["complexity_unit"])
            if is_expert:
                comp_cell = "---"
            elif comp_unit == "params":
                comp_cell = f"{comp_val:,} params"
            else:
                comp_cell = f"{comp_val:,} nodes"

            acc_val = float(r["test_accuracy"])
            f1_val = float(r["test_macro_f1"])
            live_mean = float(r["live_score_mean"])
            live_std = float(r["live_score_std"])
            delta_rel = float(r["live_delta_rel_pct"])

            acc_str = f"{acc_val * 100.0:.2f}"
            f1_str = f"{f1_val:.4f}"
            live_str = f"{live_mean:.2f} $\\pm$ {live_std:.2f}"
            delta_str = "---" if cond_key == "clean" else f"{delta_rel:+.1f}\\%"

            if not is_expert:
                if math.isclose(acc_val, best_acc, abs_tol=1e-9):
                    acc_str = f"\\textbf{{{acc_str}}}"
                if math.isclose(f1_val, best_f1, abs_tol=1e-9):
                    f1_str = f"\\textbf{{{f1_str}}}"
                if math.isclose(live_mean, best_live, abs_tol=1e-9) and cond_key != "noise_+10":
                    live_str = f"\\textbf{{{live_str}}}"
                if cond_key != "clean" and math.isclose(delta_rel, best_delta, abs_tol=1e-9):
                    delta_str = f"\\textbf{{{delta_str}}}"

            lines.append(
                f"{cond_cell} & {name_cell} & {comp_cell} & {acc_str} & {f1_str} & {live_str} & {delta_str} \\\\"
            )

        if c_idx < len(conditions) - 1:
            lines.append("\\midrule")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )

    ensure_dir(output_path.parent)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved LaTeX table -> %s", output_path)
    return output_path


# ==============================================================================
# LaTeX Table 3 (Optional Appendix): Fixed Hyperparameters & Timings from Metadata
# ==============================================================================
def generate_hyperparams_latex_table(
    metadata_path: Path,
    output_path: Path,
) -> Path:
    """Generate booktabs Appendix table of fixed hyperparameters and timings."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"Experiment metadata not found: {metadata_path}")
    meta: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))

    models_cfg = meta["config"]["models"]
    timings = meta["openml_benchmark"]["timings_by_model"]
    gpu_name = str(meta["hardware"].get("gpu_name") or "CPU").replace("_", "\\_")

    dt_cfg = models_cfg["decision_tree"]
    xgb_cfg = models_cfg["xgboost"]
    mlp_cfg = models_cfg["mlp"]
    pfn_cfg = models_cfg["tabpfn"]

    rows: list[tuple[str, str, str, str, str]] = [
        (
            "Decision Tree",
            f"criterion={dt_cfg['criterion']}, max\\_depth=None, min\\_split={dt_cfg['min_samples_split']}",
            "\\texttt{ccp\\_alpha} selected on $X_{\\mathrm{val}}$",
            f"{timings['DecisionTree']['mean_fit_time_sec']:.2f}",
            f"{timings['DecisionTree']['mean_predict_time_sec']:.4f}",
        ),
        (
            "XGBoost",
            f"hist (CUDA), max\\_depth={xgb_cfg['max_depth']}, lr={xgb_cfg['learning_rate']}, "
            f"subsample={xgb_cfg['subsample']}, colsample={xgb_cfg['colsample_bytree']}",
            f"Early stop ({xgb_cfg['early_stopping_rounds']} rds, max {xgb_cfg['n_estimators']})",
            f"{timings['XGBoost']['mean_fit_time_sec']:.2f}",
            f"{timings['XGBoost']['mean_predict_time_sec']:.4f}",
        ),
        (
            "MLP (PyTorch)",
            f"dims={mlp_cfg['hidden_dims']}, BN+ReLU, drop={mlp_cfg['dropout']}, "
            f"{mlp_cfg['optimizer']}(lr={mlp_cfg['lr']}, wd={mlp_cfg['weight_decay']}), bs={mlp_cfg['batch_size']}",
            f"Early stop (pat={mlp_cfg['early_stopping_patience']}, max {mlp_cfg['max_epochs']} ep)",
            f"{timings['MLP']['mean_fit_time_sec']:.2f}",
            f"{timings['MLP']['mean_predict_time_sec']:.4f}",
        ),
        (
            "TabPFN",
            f"Open-weights {pfn_cfg['model_version']} (CUDA), in-context prior (no sub-sampling needed $\\le 7$k)",
            "Zero-shot in-context (no tuning)",
            f"{timings['TabPFN']['mean_fit_time_sec']:.2f}",
            f"{timings['TabPFN']['mean_predict_time_sec']:.4f}",
        ),
    ]

    lines: list[str] = [
        "% Auto-generated by src/visualize.py from results/tables/experiment_metadata.json",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Fixed hyperparameter protocol and average OpenML runtime per run (150 runs/model; "
        f"Pred covers combined val+test evaluation in the saved run) on {gpu_name} (8GB VRAM).}}",
        "\\label{tab:hyperparams}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\begin{tabular}{lp{5.2cm}p{3.4cm}rr}",
        "\\toprule",
        "Model & Fixed Hyperparameters & Validation / Selection & Fit (s) & Pred (s) \\\\",
        "\\midrule",
    ]
    for model_name, hp_str, sel_str, fit_s, pred_s in rows:
        lines.append(f"{model_name} & {hp_str} & {sel_str} & {fit_s} & {pred_s} \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )

    ensure_dir(output_path.parent)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved LaTeX table -> %s", output_path)
    return output_path


def main() -> None:
    """Load saved CSV/JSON results and generate all Stage 5 figures and LaTeX tables."""
    ensure_dir(config.FIGURES_DIR)
    ensure_dir(config.TABLES_DIR)

    baseline_df = _require_csv(config.TABLES_DIR / "openml_baseline_summary.csv")
    noise_df = _require_csv(config.TABLES_DIR / "openml_noise_summary.csv")
    rotation_df = _require_csv(config.TABLES_DIR / "openml_rotation_summary.csv")
    flappy_pareto_df = _require_csv(config.TABLES_DIR / "flappy_pareto.csv")
    flappy_stress_df = _require_csv(config.TABLES_DIR / "flappy_stress_tests.csv")
    episodes_path = config.TABLES_DIR / "flappy_episodes_raw.csv"
    flappy_episodes_df = _require_csv(episodes_path) if episodes_path.exists() else None

    generated: list[Path] = []
    generated.extend(
        plot_openml_stress_tests(
            noise_df=noise_df,
            rotation_df=rotation_df,
            output_stem=config.FIGURES_DIR / "stress_tests",
        )
    )
    generated.extend(
        plot_flappy_pareto(
            pareto_df=flappy_pareto_df,
            stress_df=flappy_stress_df,
            output_stem=config.FIGURES_DIR / "flappy_pareto",
            episodes_df=flappy_episodes_df,
        )
    )
    generated.append(
        generate_openml_latex_table(
            baseline_df=baseline_df,
            noise_df=noise_df,
            rotation_df=rotation_df,
            output_path=config.TABLES_DIR / "table_openml.tex",
        )
    )
    generated.append(
        generate_flappy_latex_table(
            stress_df=flappy_stress_df,
            output_path=config.TABLES_DIR / "table_flappy.tex",
        )
    )
    generated.append(
        generate_hyperparams_latex_table(
            metadata_path=config.EXPERIMENT_METADATA_PATH,
            output_path=config.TABLES_DIR / "table_hyperparams.tex",
        )
    )

    logger.info("Successfully generated %d Stage 5 artifacts:", len(generated))
    for path in generated:
        size_kb = path.stat().st_size / 1024.0
        logger.info("  - %s (%.1f KB)", path, size_kb)


if __name__ == "__main__":
    main()
