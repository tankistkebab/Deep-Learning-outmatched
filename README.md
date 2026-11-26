# Deep-Learning-outmatched
# Tree-Based Models vs. Deep Learning on Tabular Data: Reproduction, TabPFN Extension & Control Case Study

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)

A reproducible empirical study reproducing and extending **Grinsztajn et al. (NeurIPS 2022)**, *"Why do tree-based models still outperform deep learning on typical tabular data?"*. 

Beyond benchmarking classical tree-based models and MLPs on OpenML tabular datasets under controlled stress tests, this repository extends the evaluation with **TabPFN** (a pre-trained tabular foundation model) and transfers the same inductive-bias analysis to a **tabular control case study** (*Flappy Bird* via Behavioral Cloning), contrasting offline classification accuracy with live closed-loop performance.

---

## Key Contributions & Experimental Design

* **OpenML Tabular Benchmark (5 Datasets, 5 Seeds):** Reproduces core findings on 5 binary numerical classification datasets (`electricity`, `california`, `credit`, `bank-marketing`, `eye_movements`) with strict leakage-free preprocessing (train-only imputation/scaling, stratified sub-sampling to $\le 10{,}000$ rows, 70/15/15 splits across seeds `[42..46]`).
* **Modern Model Extension:** Compares **Cost-Complexity Pruned Decision Trees**, **XGBoost** (GPU `hist`), **PyTorch MLP** (`[256, 128, 64]`, BatchNorm, Dropout, AdamW), and **TabPFN**.
* **Inductive Bias Stress Tests:**
  * *Uninformative Features:* Measures accuracy degradation when adding $p \in \lbrace 0.0, 0.25, 0.50, 0.75, 1.0 \rbrace$ (0%–100% of $d$) Gaussian noise columns $\mathcal{N}(0, 1)$.
  * *Rotation Invariance:* Evaluates sensitivity to random orthogonal transformations $X' = X_{\text{scaled}} R$, where $R \in \mathbb{R}^{d \times d}$ is sampled from the Haar distribution (`scipy.stats.ortho_group`).
* **Tabular Control Case Study (Flappy Bird):** Collects 15,000 $(s_t, a_t)$ state-action pairs from a heuristic expert in `FlappyBird-v0` (12-dimensional compact state space), trains imitation policies, and evaluates **offline test accuracy vs. live score** over 50 episodes—including a **Pareto frontier** (model size/node count vs. live score) and live noise/rotation stress tests.
* **Automated Publication Artifacts:** Exports vector figures (`.pdf`, 300 DPI) and LaTeX `booktabs` tables (`.tex`) directly from logged CSV/JSON metrics.

---

## Repository Structure

```text
proiect_tia_2026/
├── AGENTS.md                 # Step-by-step engineering & reproducibility protocol
├── requirements.txt          # Python dependencies (CUDA-enabled PyTorch/XGBoost)
├── config.py                 # Centralized seeds, paths, and fixed hyperparameters
├── src/
│   ├── data_openml.py        # OpenML loading, leakage-free preprocessing & splits
│   ├── models.py             # Unified interface for DT, XGBoost, MLP, and TabPFN
│   ├── stress_tests.py       # Gaussian noise injection & orthogonal rotation
│   ├── run_openml.py         # Main OpenML benchmark & stress-test runner
│   ├── flappy_collect.py     # Expert heuristic & 15k-frame dataset collection
│   ├── run_flappy.py         # Behavioral cloning, pruning curve & live 50-ep eval
│   └── visualize.py          # Automated PDF figures & LaTeX booktabs generation
└── results/
    ├── tables/               # Auto-generated .csv metrics and .tex tables
    └── figures/              # stress_tests.pdf, flappy_pareto.pdf
```
