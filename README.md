# Tabular Deep Learning vs. Tree-Based Models: Reproduction, TabPFN Extension \& Control Case Study

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/NeurIPS%202022-Grinsztajn%20et%20al.-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2207.08815)
[![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproducible experimental study reproducing and extending **Grinsztajn et al. (NeurIPS 2022)**, *"Why do tree-based models still outperform deep learning on typical tabular data?"*.

Beyond replicating the core OpenML numerical classification benchmark and inductive-bias stress tests (uninformative Gaussian features and orthogonal rotation invariance), this repository:

1. **Extends the benchmark with TabPFN**, evaluating how a pre-trained tabular foundation model behaves under the same distribution shifts and stress tests.
2. **Bridges static tabular benchmarks and closed-loop control**, applying the exact same models, pruning analysis, and stress tests to a **Flappy Bird Behavioral Cloning** task to expose the gap between *offline classification accuracy* and *live closed-loop performance*.

\---

## Key Research Questions

* **Inductive Bias under Stress:** How do pruned Decision Trees, XGBoost, PyTorch MLPs, and TabPFN degrade when exposed to uninformative Gaussian noise features ($\\mathcal{N}(0, 1)$) or random orthogonal rotations ($X' = X\_{\\text{scaled}} R$)?
* **Offline vs. Live Control Gap:** Does higher offline accuracy on expert state–action trajectories translate into better live survival in a sequential control environment (`FlappyBird-v0`)?
* **Complexity–Performance Trade-off:** What does the Pareto frontier (model size / node count vs. live pipes cleared) look like when comparing cost-complexity pruned Decision Trees against XGBoost and MLPs?

\---

## Experimental Rigor \& Methodological Notes

To ensure clean, reproducible, and honest benchmarking:

* **Strict Leakage Prevention:** Missing-value imputation (median), feature scaling (`StandardScaler`), `ccp\\\\\\\\\\\\\\\_alpha` pruning selection, and early stopping are fitted **exclusively** on training/validation splits—never on test data.
* **Multi-Seed Evaluation:** All experiments run across 5 fixed random seeds (`\\\\\\\\\\\\\\\[42, 43, 44, 45, 46]`), reporting `mean ± std`.
* **Compute-Constrained Hyperparameter Protocol:** Unlike the original Grinsztajn et al. (2022) protocol—which performs extensive random hyperparameter search—this implementation uses **fixed, well-regularized architectures** combined with **validation-based early stopping** (and validation-tuned `ccp\\\\\\\\\\\\\\\_alpha` for Decision Trees). This is a deliberate, documented trade-off for reproducible execution on consumer hardware (**NVIDIA RTX 4060 Laptop GPU, 8GB VRAM**). All exact hyperparameters, OpenML dataset IDs, and runtimes are automatically exported to `results/tables/experiment\\\\\\\\\\\\\\\_metadata.json`.

\---

## Project Structure

```text
proiect\\\\\\\\\\\\\\\_tia\\\\\\\\\\\\\\\_2026/
├── README.md
├── AGENTS.md                  # Engineering specs and execution checklist
├── requirements.txt           # Python dependencies (CUDA-enabled)
├── config.py                  # Centralized seeds, paths, fixed hyperparameters
├── src/
│   ├── utils.py               # Deterministic seeding, CUDA memory cleanup, I/O helpers
│   ├── data\\\\\\\\\\\\\\\_openml.py         # OpenML Suite 337 loader, leak-free preprocessing, 10k cap
│   ├── models.py              # Unified API: Pruned DT, XGBoost (CUDA), PyTorch MLP, TabPFN
│   ├── stress\\\\\\\\\\\\\\\_tests.py        # Gaussian noise injection \\\\\\\\\\\\\\\& orthogonal rotation transforms
│   ├── run\\\\\\\\\\\\\\\_openml.py          # OpenML benchmark + stress tests runner
│   ├── flappy\\\\\\\\\\\\\\\_collect.py      # Heuristic expert (>100 pipes) \\\\\\\\\\\\\\\& 15k-frame dataset collector
│   ├── run\\\\\\\\\\\\\\\_flappy.py          # Behavioral Cloning, DT pruning curve, offline vs. live eval
│   └── visualize.py           # Publication-ready figures (.pdf/.png) \\\\\\\\\\\\\\\& LaTeX booktabs tables
└── results/
    ├── tables/                # Auto-generated .csv, .json, and .tex tables
    └── figures/               # stress\\\\\\\\\\\\\\\_tests.pdf, flappy\\\\\\\\\\\\\\\_pareto.pdf
```

\---

## Quickstart \& Reproducibility

### 1\. Environment Setup

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

python -m venv .venv
# Windows:
.venv\\\\\\\\\\\\\\\\Scripts\\\\\\\\\\\\\\\\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

*(Ensure PyTorch is installed with the CUDA build matching your local NVIDIA driver.)*

### 2\. Smoke Test (Fast End-to-End Verification)

Verify CUDA execution, OpenML loading, model training, and the Flappy Bird environment in under a minute:

```bash
python -m src.run\\\\\\\\\\\\\\\_openml --smoke
python -m src.run\\\\\\\\\\\\\\\_flappy --smoke
```

### 3\. Full Reproduction Pipeline

```bash
# 1. OpenML Benchmark (5 datasets × 5 seeds + Noise \\\\\\\\\\\\\\\& Rotation stress tests)
python -m src.run\\\\\\\\\\\\\\\_openml

# 2. Flappy Bird Expert Data Collection (15,000 state-action pairs)
python -m src.flappy\\\\\\\\\\\\\\\_collect

# 3. Flappy Bird Behavioral Cloning, Pruning Curve \\\\\\\\\\\\\\\& Live Stress Tests (50 episodes)
python -m src.run\\\\\\\\\\\\\\\_flappy

# 4. Generate Publication-Ready Plots \\\\\\\\\\\\\\\& LaTeX Tables
python -m src.visualize
```

\---

## Results Summary

> \\\\\\\\\\\\\\\*\\\\\\\\\\\\\\\*Note:\\\\\\\\\\\\\\\*\\\\\\\\\\\\\\\* \\\\\\\\\\\\\\\*Populate this section once the full benchmark runs complete. All metrics below are generated automatically from `results/tables/`.\\\\\\\\\\\\\\\*

### OpenML Numerical Classification Benchmark (5 Seeds)

|Model|Baseline Acc (%)|Baseline ROC-AUC|Noise (+100% feats)|Rotated Features|
|-|:-:|:-:|:-:|:-:|
|Decision Tree (Pruned)|*TBD*|*TBD*|*TBD*|*TBD*|
|XGBoost (CUDA)|*TBD*|*TBD*|*TBD*|*TBD*|
|MLP (PyTorch)|*TBD*|*TBD*|*TBD*|*TBD*|
|TabPFN|*TBD*|*TBD*|*TBD*|*TBD*|

### Flappy Bird Control Case Study (Offline vs. 50 Live Episodes)

|Model|Complexity (Nodes / Params)|Offline Macro-F1|Live Score (Clean)|Live Score (Noise)|Live Score (Rotated)|
|-|:-:|:-:|:-:|:-:|:-:|
|Expert Heuristic|—|—|*TBD*|—|—|
|Decision Tree (Pruned)|*TBD*|*TBD*|*TBD*|*TBD*|*TBD*|
|XGBoost|*TBD*|*TBD*|*TBD*|*TBD*|*TBD*|
|MLP (PyTorch)|*TBD*|*TBD*|*TBD*|*TBD*|*TBD*|

*(Tip: Once generated, embed PNG previews of `results/figures/stress\\\\\\\\\\\\\\\_tests.png` and `results/figures/flappy\\\\\\\\\\\\\\\_pareto.png` right here so recruiters and researchers can see your findings immediately.)*

\---

## Hardware \& Environment

* **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM)
* **Framework:** PyTorch (CUDA), XGBoost (`tree\\\\\\\\\\\\\\\_method="hist"`, `device="cuda"`), TabPFN (CUDA)
* **Reproducibility:** Deterministic seeding across `random`, `numpy`, `torch`, and `PYTHONHASHSEED`.

\---

## References

1. Grinsztajn, L., Oyallon, E., \& Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* Advances in Neural Information Processing Systems (NeurIPS 2022).
2. Hollmann, N., Müller, S., Eggensperger, K., \& Hutter, F. (2023). *TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second.* ICLR 2023.

\---

## Author

**\[Dincă Ștefan Adrian]** — [LinkedIn](https://linkedin.com/in/dinca-stefan/) · [GitHub](https://github.com/tankistkebab)  
*Developed as part of the Machine Learning (TIA) Laboratory Project, 2026.*

