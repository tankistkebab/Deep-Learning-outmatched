# Tabular Deep Learning vs. Tree-Based Models: Reproduction, TabPFN Extension & Control Case Study

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/NeurIPS%202022-Grinsztajn%20et%20al.-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2207.08815)
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen)](#results-summary)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproducible empirical study reproducing and extending **Grinsztajn et al. (NeurIPS 2022)**, *"Why do tree-based models still outperform deep learning on typical tabular data?"*.

Beyond replicating the core OpenML Suite 337 numerical classification benchmark and inductive-bias stress tests (uninformative Gaussian noise features and random orthogonal rotations), this repository:

1. **Extends the benchmark with TabPFN v2 (Apache-2.0)**, evaluating how an open-weights pre-trained tabular foundation model behaves under identical data splits and inductive-bias stress tests.
2. **Bridges static tabular benchmarks and closed-loop sequential control**, applying the same model families, cost-complexity pruning Pareto analysis, and live stress tests to a **Flappy Bird Behavioral Cloning** task to quantify the gap between *offline classification metrics* and *live closed-loop survival*.

---

## Key Findings at a Glance

* **Static Tabular Data (OpenML Suite 337, 600 runs):** **TabPFN v2** achieves the highest overall accuracy (**80.70 ± 0.60%**, avg. rank **1.20**) and ROC-AUC (**0.8831 ± 0.0059**), outperforming **XGBoost** (79.08 ± 0.32%), **Pruned Decision Tree** (75.65 ± 0.41%), and **PyTorch MLP** (75.04 ± 0.40%, though MLP beats DT on ROC-AUC: 0.8237 vs. 0.8112). TabPFN's aggregate lead over XGBoost (+1.61 pp) is driven mainly by `eye_movements` (+6.15 pp) and `california` (+1.77 pp), while trading fast fit time (0.39 s) for high in-context inference latency (13.16 s).
* **Inductive-Bias Stress Tests Reproduce Grinsztajn et al. (2022):**
  * **Uninformative Gaussian Noise (+100% features):** MLP degrades sharply (**-2.63 pp**), whereas TabPFN (**-0.40 pp**), Pruned DT (**-0.42 pp**), and XGBoost (**-1.07 pp**) remain robust.
  * **Orthogonal Rotation ($X' = X_{\text{scaled}} R$):** MLP is invariant (**+0.09 pp**) and **inverts XGBoost on all 5 datasets** (75.12% vs. 73.85%), while tree models drop heavily (DT **-5.57 pp**, XGBoost **-5.23 pp**) and TabPFN drops **-3.82 pp** (up to -9.63 pp on `eye_movements`) while still ranking #1 overall (76.88%).
* **Offline vs. Live Control Gap (Flappy Bird, 1 training seed × 50 live episodes):** In clean gameplay, **XGBoost** wins offline accuracy (**99.29%**, Macro-F1 **0.9639**, ROC-AUC **0.9982**) yet clears **97.32 ± 83.41** pipes live (median 76.0, 2/50 capped), whereas **MLP** has lower offline accuracy (98.71%, Macro-F1 0.9393) yet clears **218.34 ± 80.22** pipes live (median **264.0**, **35/50 episodes reaching the 10k-step cap**). Because the Markovian expert's core rule is an oblique linear threshold ($y + v_y - p_b > c$) and the MLP preserves higher minority-class `flap` recall (~91.8% vs. ~89.4%), MLP generalizes far better under closed-loop covariate shift—until +10 Gaussian noise features are injected, where MLP drops **-77.0%** (50.26 ± 53.99, median 47.0), collapsing its advantage into a **statistical tie** with XGBoost (51.06 ± 45.34, median 39.0; paired $t = 0.08$, $p \approx 0.93$).

---

## Key Research Questions

* **Inductive Bias under Stress:** How do cost-complexity pruned Decision Trees, XGBoost, PyTorch MLPs, and TabPFN v2 degrade when exposed to uninformative Gaussian noise features ($\mathcal{N}(0, 1)$) or random orthogonal rotations ($X' = X_{\text{scaled}} R$)?
* **Offline vs. Live Control Gap:** Does higher offline classification accuracy on expert state–action trajectories translate into better live survival in a sequential control environment (`FlappyBird-v0`)?
* **Complexity–Performance Trade-off:** What does the complexity–performance trade-off (tree nodes for DT/XGBoost and scalar parameters for MLP vs. live pipes cleared) look like when comparing cost-complexity pruned Decision Trees against XGBoost and MLPs?

---

## Methodology & Experimental Rigor

To ensure clean, honest, and transparent benchmarking:

* **Strict Leakage Prevention (OpenML) & Documented Flappy Caveats:** On OpenML, median imputation (`SimpleImputer`), feature scaling (`StandardScaler`), `ccp_alpha` pruning selection, and validation early stopping are fitted **exclusively** on training/validation splits (70/15/15 stratified). Note: the saved Flappy Bird CSV results used a single training seed (`42`) and a frame-level split across 14 episodes (which allows temporal correlation between adjacent frames); `src/run_flappy.py` now also supports leak-free episode-grouped splitting (`--split-mode episode`) and imbalanced pruning metrics (`macro_f1`/`balanced_accuracy`) for future reruns.
* **Multi-Seed Evaluation:** All OpenML experiments run across 5 fixed seeds (`[42, 43, 44, 45, 46]`, 600 total runs across 5 datasets × 4 models × 6 conditions), reporting macro-averaged `mean ± std` across seeds. Flappy Bird trains a single model per condition (`seed=42`) evaluated over 50 fixed episode seeds (`2000..2049`, right-censored at 10,000 steps = 264 pipes).
* **Compute-Constrained Hyperparameter Protocol (Documented Departure from Grinsztajn et al., 2022):** Unlike the original paper—which runs extensive random hyperparameter search and uses `QuantileTransformer` for neural networks—this study uses **fixed, well-regularized hyperparameters** centralized in [`config.py`](config.py) with `StandardScaler`, **validation-based early stopping** (XGBoost `early_stopping_rounds=20`, MLP `patience=15`), and **validation-selected `ccp_alpha` pruning** (Decision Tree). This deliberate trade-off keeps the full 600-run OpenML suite + Flappy Bird pipeline reproducible on a single consumer laptop GPU (**NVIDIA GeForce RTX 4060 Laptop GPU, 8GB VRAM**), though `StandardScaler` + fixed LR penalizes the MLP on heavy-tailed datasets like `credit`. All exact hyperparameters, OpenML dataset IDs, cleaning stats, and wall-clock runtimes are exported to [`results/tables/experiment_metadata.json`](results/tables/experiment_metadata.json) and formatted in [`results/tables/table_hyperparams.tex`](results/tables/table_hyperparams.tex).
* **Open-Weights TabPFN v2 (Apache-2.0) & VRAM Hygiene:** TabPFN runs via open-weights **TabPFN v2** (`TabPFNClassifier.create_default_for_version(ModelVersion.V2)`, Apache-2.0) with dynamic sample-limit detection (`max_samples = 10,000`). Because OpenML datasets are capped at 10,000 total rows (up to 7,000 training rows; 5,325 for `eye_movements`), **no training sub-sampling was needed** for TabPFN. High in-context inference latency (~10–13 s per split) precludes deploying TabPFN inside the 10k-step closed-loop Flappy Bird environment. Explicit garbage collection and `torch.cuda.empty_cache()` run between every model evaluation to prevent OOM errors on 8GB VRAM.
* **Recoverable Off-Policy Behavioral Cloning (Flappy Bird):** A verified Markovian physics heuristic expert (clearing 150/150 pipes in verification and hitting the 10k-step cap at 264.0 ± 0.0 pipes on all 50 evaluation episodes) collects **15,000 state–action frames** across 14 episodes (94.59% no-flap, 5.41% flap) using safety-filtered off-policy perturbations (5% attempted, 214/15,000 = 1.43% accepted; DART-inspired recovery coverage) while always recording clean expert labels $\pi^*(s_t)$. During live stress tests, the exact training-fitted `StandardScaler`, noise distribution, and orthogonal matrix $R$ are applied online to every frame $s_t$.

---

## Results Summary

All metrics, figures, and LaTeX tables below are derived directly from the saved experimental artifacts in `results/tables/`.

### 1. OpenML Suite 337 Numerical Classification Benchmark (5 Datasets × 5 Seeds)

| Model | Baseline Acc (%) | Baseline ROC-AUC | Avg. Rank (Acc ↓) | Noise (+100% feats, $p=1.0$) | Rotated ($X_{\text{scaled}} R$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (Pruned) | 75.65 ± 0.41 | 0.8112 ± 0.0028 | 3.40 | 75.23 ± 0.41 (-0.42 pp) | 70.08 ± 0.67 (-5.57 pp) |
| XGBoost (CUDA) | 79.08 ± 0.32 | 0.8661 ± 0.0022 | 1.80 | 78.01 ± 0.42 (-1.07 pp) | 73.85 ± 0.70 (-5.23 pp) |
| MLP (PyTorch CUDA) | 75.04 ± 0.40 | 0.8237 ± 0.0032 | 3.60 | 72.40 ± 0.54 (-2.63 pp) | 75.12 ± 0.34 (**+0.09 pp**) |
| **TabPFN v2 (CUDA)** | **80.70 ± 0.60** | **0.8831 ± 0.0059** | **1.20** | **80.30 ± 0.44 (-0.40 pp)** | **76.88 ± 0.60** (-3.82 pp) |

![OpenML Suite 337 Inductive-Bias Stress Tests: Uninformative Gaussian Noise and Orthogonal Rotation](results/figures/stress_tests.png)
*Figure 1: OpenML Suite 337 macro-averaged test accuracy (5 datasets × 5 seeds). Left (a): degradation vs. fraction $p$ of appended $\mathcal{N}(0, 1)$ noise columns. Right (b): Original vs. orthogonally rotated features, showing MLP's rotation invariance and rank inversion over XGBoost across all 5 datasets.*

<details>
<summary><strong>Per-Dataset OpenML Baseline Accuracy Breakdown (mean ± std % over 5 seeds)</strong></summary>

| Dataset (OpenML ID) | Features | Rows Used | Decision Tree | XGBoost | MLP | TabPFN v2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bank-marketing` (44126) | 7 | 10,000 | 78.41 ± 0.70 | 80.95 ± 0.71 | 79.93 ± 0.94 | **81.07 ± 0.86** |
| `california` (45028) | 8 | 10,000 | 84.00 ± 1.28 | 89.72 ± 0.46 | 88.01 ± 0.84 | **91.49 ± 0.49** |
| `credit` (44089) | 10 | 10,000 | 75.99 ± 1.23 | 76.64 ± 1.16 | 70.13 ± 1.63 | **76.81 ± 0.80** |
| `electricity` (44120) | 7 | 10,000 | 81.09 ± 0.48 | **83.80 ± 1.25** | 78.41 ± 0.29 | 83.65 ± 0.91 |
| `eye_movements` (44130) | 20 | 7,608 | 58.76 ± 1.34 | 64.31 ± 0.87 | 58.69 ± 1.93 | **70.46 ± 2.07** |

</details>

---

### 2. Flappy Bird Behavioral Cloning Case Study (Offline vs. 50 Live Episodes)

| Model | Complexity (Clean) | Offline Acc (%) | Offline Macro-F1 | Live Score — Clean | Live Score — Noise (+10) | Live Score — Rotated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Heuristic Expert (Ref.)* | — | 100.00 | 1.0000 | 264.00 ± 0.00 (50/50 cap) | — | — |
| Decision Tree (Pruned, Val-Opt) | 251 nodes | 98.62 | 0.9326 | 22.16 ± 20.61 | 19.52 ± 17.77 (**-11.9%**) | 2.42 ± 3.13 (-89.1%) |
| Decision Tree (Unpruned) | 383 nodes | 98.76 | 0.9403 | 33.54 ± 27.90 | 13.24 ± 12.99 (-60.5%) | 8.90 ± 7.65 (-73.5%) |
| XGBoost (CUDA) | 19,401 nodes\* | **99.29** | **0.9639** | 97.32 ± 83.41 (2/50 cap) | 51.06 ± 45.34 (-47.5%) | 70.74 ± 76.78 (-27.3%) |
| **MLP (PyTorch CUDA)** | 45,441 params | 98.71 | 0.9393 | **218.34 ± 80.22** (35/50 cap) | 50.26 ± 53.99 (-77.0%, tie) | **176.18 ± 92.59** (**-19.3%**, 22/50 cap) |

*Note: Live episodes are right-censored at 10,000 steps (264 pipes) and trained with `seed=42`. Under Noise (+10), XGBoost (51.06, median 39.0) and MLP (50.26, median 47.0) are statistically tied (paired $t = 0.08$, $p \approx 0.93$). \*Saved XGBoost node counts include the 20 early-stopping tail trees; `src/models.py` now filters to active trees `0..best_iteration` for future runs.*

![Flappy Bird Behavioral Cloning Pareto Frontier: Model Complexity vs. Live Control Score](results/figures/flappy_pareto.png)
*Figure 2: Complexity vs. live control performance in `FlappyBird-v0` (50 fixed-seed episodes, mean ± SE; tree nodes for DT/XGBoost and scalar parameters for MLP). Despite lower offline accuracy than XGBoost (98.71% vs. 99.29%), the MLP more than doubles XGBoost's live score (218.3, 35/50 at cap vs. 97.3, 2/50 at cap). Along the Decision Tree pruning sweep, validation-accuracy pruning (`251n`, 22.2 pipes) over-prunes minority `flap` splits relative to unpruned (`383n`, 33.5 pipes), while lightly pruned `311n` (37.9 pipes) is statistically indistinguishable from unpruned ($t = 1.04$, $p \approx 0.30$).*

<details>
<summary><strong>Full Flappy Bird DT Pruning Pareto Curve & Stress-Test Offline Metrics</strong></summary>

#### Decision Tree Complexity Sweep (Clean Environment)

| Model | Nodes | Depth | `ccp_alpha` | Offline Acc (%) | Macro-F1 | Balanced Acc (%) | Live Score (mean ± std) | Median |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DT_Pruned_L1_11n` | 11 | 4 | 0.002023 | 96.18 | 0.7728 | 72.48 | 0.78 ± 1.22 | 0.0 |
| `DT_Pruned_L2_25n` | 25 | 6 | 0.000976 | 96.67 | 0.8083 | 76.22 | 0.70 ± 1.05 | 0.0 |
| `DT_Pruned_L3_57n` | 57 | 8 | 0.000623 | 97.33 | 0.8637 | 84.68 | 2.28 ± 2.15 | 2.0 |
| `DT_Pruned_L4_141n` | 141 | 12 | 0.000286 | 98.44 | 0.9227 | 91.45 | 16.24 ± 14.90 | 8.5 |
| `DT_Pruned_L5_251n_ValOpt` | 251 | 14 | 0.000122 | 98.62 | 0.9326 | 93.09 | 22.16 ± 20.61 | 17.0 |
| `DT_Pruned_L6_311n` | 311 | 18 | 0.000085 | 98.67 | 0.9355 | 93.89 | **37.88 ± 35.52** | 27.0 |
| `DT_Unpruned` | 383 | 18 | 0.000000 | 98.76 | 0.9403 | 94.71 | 33.54 ± 27.90 | 20.5 |

#### Stress-Test Condition Details

| Condition | Model | Complexity | Offline Acc (%) | Macro-F1 | Live Score (mean ± std) | $\Delta$ Live (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Noise (+10) | DT (Pruned) | 109 nodes | 97.96 | 0.9011 | 19.52 ± 17.77 | **-11.9%** |
| Noise (+10) | DT (Unpruned) | 353 nodes | 97.51 | 0.8805 | 13.24 ± 12.99 | -60.5% |
| Noise (+10) | XGBoost | 17,727 nodes | **98.98** | **0.9471** | **51.06 ± 45.34** | -47.5% |
| Noise (+10) | MLP | 48,001 params | 97.38 | 0.8727 | 50.26 ± 53.99 | -77.0% |
| Rotated | DT (Pruned) | 73 nodes | 96.98 | 0.8480 | 2.42 ± 3.13 | -89.1% |
| Rotated | DT (Unpruned) | 399 nodes | 97.16 | 0.8546 | 8.90 ± 7.65 | -73.5% |
| Rotated | XGBoost | 12,853 nodes | 98.22 | 0.9076 | 70.74 ± 76.78 | -27.3% |
| Rotated | MLP | 45,441 params | **98.67** | **0.9345** | **176.18 ± 92.59** | **-19.3%** |

</details>

---

## Project Structure

```text
Deep-Learning-outmatched/
├── README.md
├── LICENSE                                  # MIT License
├── AGENTS.md                                # Project specification and implementation checklist
├── .gitignore                               # Ignores caches, checkpoints, .venv, raw BC CSV, smoke CSVs
├── requirements.txt                         # Python dependencies (CUDA-enabled)
├── config.py                                # Centralized seeds, paths, fixed hyperparameters
├── src/
│   ├── __init__.py
│   ├── utils.py                             # Deterministic seeding, CUDA memory cleanup, I/O helpers
│   ├── data_openml.py                       # OpenML Suite 337 loader, leak-free preprocessing, 10k cap
│   ├── models.py                            # Unified API: Pruned DT, XGBoost (CUDA), PyTorch MLP, TabPFN v2
│   ├── stress_tests.py                      # Gaussian noise injection & orthogonal rotation transforms
│   ├── run_openml.py                        # OpenML benchmark + stress tests runner (with checkpointing)
│   ├── flappy_collect.py                    # Obs verification, heuristic expert (>100 pipes) & 15k collector
│   ├── run_flappy.py                        # Behavioral Cloning, DT Pareto curve, offline vs. live stress tests
│   └── visualize.py                         # Publication-ready figures (.pdf/.png) & LaTeX booktabs tables
└── results/
    ├── tables/
    │   ├── openml_raw_results.csv           # All 600 individual OpenML runs
    │   ├── openml_baseline_summary.csv      # Baseline accuracy, ROC-AUC, and model ranks
    │   ├── openml_noise_summary.csv         # Noise degradation across p in {0.0, 0.25, 0.5, 0.75, 1.0}
    │   ├── openml_rotation_summary.csv      # Original vs. orthogonal rotation comparison
    │   ├── flappy_pareto.csv                # 6-level DT pruning curve + DT Unpruned, XGBoost, MLP
    │   ├── flappy_stress_tests.csv          # Clean vs. Noise (+10) vs. Rotated offline & live metrics
    │   ├── flappy_episodes_raw.csv          # Per-episode live scores (900 episodes total)
    │   ├── experiment_metadata.json         # Full hyperparameters, dataset provenance, hardware & timings
    │   ├── table_openml.tex                 # Auto-generated LaTeX booktabs table (OpenML)
    │   ├── table_flappy.tex                 # Auto-generated LaTeX booktabs table (Flappy Bird)
    │   └── table_hyperparams.tex            # Auto-generated LaTeX Appendix table (hyperparams & runtimes)
    └── figures/
        ├── stress_tests.pdf                 # Vector figure for LaTeX (300 dpi)
        ├── stress_tests.png                 # High-resolution PNG preview
        ├── flappy_pareto.pdf                # Vector figure for LaTeX (300 dpi)
        └── flappy_pareto.png                # High-resolution PNG preview
```

---

## Quickstart & Reproducibility

### 1. Environment Setup

```bash
git clone https://github.com/tankistkebab/Deep-Learning-outmatched.git
cd Deep-Learning-outmatched

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

*(Ensure PyTorch is installed with the CUDA wheel matching your local NVIDIA driver, or install CPU PyTorch if running without a GPU.)*

### 2. Smoke Test (Fast End-to-End Verification)

Verify CUDA execution, OpenML downloading, model training, Flappy Bird data collection, and live evaluation in under a minute (smoke outputs are written to separate `*_smoke_*.csv` files and never overwrite saved results):

```bash
python -m src.run_openml --smoke
python -m src.flappy_collect --smoke
python -m src.run_flappy --smoke
```

### 3. Full Reproduction Pipeline

```bash
# 1. OpenML Suite 337 Benchmark (5 datasets x 5 seeds + Noise & Rotation stress tests = 600 runs)
python -m src.run_openml

# 2. Flappy Bird Expert Verification & BC Data Collection (15,000 state-action frames)
python -m src.flappy_collect

# 3. Flappy Bird Behavioral Cloning, DT Pruning Curve & Live Stress Tests (50 episodes/condition)
python -m src.run_flappy

# 4. Regenerate Publication-Ready Plots (.pdf/.png) & LaTeX Booktabs Tables (.tex)
python -m src.visualize
```

---

## Hardware & Environment

* **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM, CUDA 13.0)
* **Benchmarked Runtime Environment:** Python 3.14.7, PyTorch `2.14.1+cu130`, XGBoost (`tree_method="hist"`, `device="cuda"`), TabPFN v2 (Apache-2.0, CUDA), Windows 11
* **Average OpenML Wall-Clock Timings (150 runs/model):**
  * Decision Tree: `3.21s` fit (incl. validation `ccp_alpha` sweep) / `0.0004s` predict
  * XGBoost (CUDA): `1.23s` fit / `0.0148s` predict
  * MLP (PyTorch CUDA): `4.97s` fit / `0.0054s` predict
  * TabPFN v2 (CUDA): `0.39s` fit / `13.16s` in-context predict
* **Reproducibility:** Deterministic seeding across `random`, `numpy`, `torch`, `torch.cuda`, and `PYTHONHASHSEED`.

---

## References

1. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* Advances in Neural Information Processing Systems (NeurIPS 2022). [arXiv:2207.08815](https://arxiv.org/abs/2207.08815)
2. Hollmann, N., Müller, S., Eggensperger, K., & Hutter, F. (2023). *TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second.* ICLR 2023.
3. Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). *Accurate predictions on small data with a tabular foundation model.* Nature, 637, 319–326.

---

## Author

**Dincă Ștefan Adrian** — [LinkedIn](https://www.linkedin.com/in/dinca-stefan/) · [GitHub](https://github.com/tankistkebab)  
*Developed as part of the Machine Learning (TIA) Laboratory Project, 2026.*
