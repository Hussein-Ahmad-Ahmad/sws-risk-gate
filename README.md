<div align="center">

# SWS Risk Gate

### Risk-Aware Dynamic Ensemble Forecasting

Combine PatchTST and DLinear forecasts under concept drift without retraining.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![NumPy](https://img.shields.io/badge/NumPy-1.23%2B-013243?logo=numpy&logoColor=white)](pyproject.toml)
[![Version](https://img.shields.io/badge/Version-0.1.0-64748B)](pyproject.toml)

[Overview](#overview) &middot; [Quick start](#quick-start) &middot; [Results](#benchmark-results) &middot; [Citation](#citation)

</div>

---

## Overview

The **Sliding Window Selector (SWS)** weights two frozen forecasting models using an exponential moving average (EMA) of each model's observed absolute errors. Softmax assigns higher weight to the model with the lower EMA error. When both EMA errors exceed a supplied distress threshold, SWS uses equal weights.

Weights are selected before the evaluator reads the forecast's feedback target.

<p align="center">
  <img src="figures/risk-aware-framework.png" alt="SWS architecture: frozen PatchTST and DLinear experts, EMA error tracking, softmax weighting, and equal-weight distress fallback" width="960">
</p>

## Research paper

**Risk-Aware Dynamic Ensembling for Time-Series Forecasting under Concept Drift: A Frugal Adaptation Framework**<br>
Hussein Ahmad Ahmad, Seyyed Kasra Mortazavi, Taha Benarbia, Fadi Al Machot, and Kyandoghere Kyamakya<br>
*Procedia Computer Science*, **280**, 1260–1265 (2026)

[Read the paper](https://www.sciencedirect.com/science/article/pii/S1877050926011816)

## Quick start

### 1. Install

Requires Python **3.10+**. Installation includes NumPy.

```bash
git clone https://github.com/Hussein-Ahmad-Ahmad/sws-risk-gate.git
cd sws-risk-gate
python -m pip install -e .
```

### 2. Prepare forecasts

Provide an `.npz` file containing three arrays with matching shapes:

| Array | Shape | Content |
| :--- | :--- | :--- |
| `targets` | `(steps, horizon, ...)` | Observed forecast targets |
| `pred_patchtst` | `(steps, horizon, ...)` | PatchTST forecasts |
| `pred_dlinear` | `(steps, horizon, ...)` | DLinear forecasts |

### 3. Evaluate

```bash
python scripts/evaluate_two_expert_gate.py --input local_forecasts.npz --output outputs/metrics.json
```

The JSON output contains mean absolute error (MAE), mean squared error (MSE), fallback rate, and average model weights. After scoring each forecast, the evaluator updates the EMA using the error at the first horizon step (`feedback_step=0`).

> **Distress threshold:** add `--distress-threshold VALUE` to enable equal-weight fallback. Calculate `VALUE` from historical or validation errors before evaluation. Without this argument, fallback is disabled. The evaluator does not load `configs/two_expert_gate.json` or calculate the threshold.

### 4. Run the tests

```bash
python -m unittest discover -s tests
```

## Benchmark results

The study uses a **96-step horizon**, **ETTm1** and **Exchange**, and synthetic mean shifts of **3σ** and **5σ**, with `alpha=0.3`, `beta=5`, and a 95th-percentile distress threshold.

| Dataset | Mean shift | MAE improvement (%) | Peak-error change (%) | Distress rate (%) |
| :--- | :---: | ---: | ---: | ---: |
| ETTm1 | 3σ | 2.13 | 0.00 | 5.4 |
| ETTm1 | 5σ | 1.95 | 0.00 | 8.9 |
| Exchange | 3σ | 1.89 | 0.00 | 8.0 |
| Exchange | 5σ | 1.16 | 0.00 | 15.0 |

Results: [`benchmark_results.csv`](results/benchmark_results.csv). Settings: [`two_expert_gate.json`](configs/two_expert_gate.json). Reproducing these results requires the original forecast arrays, datasets, and checkpoints, which are not included.

<p align="center">
  <img src="figures/global-performance.png" alt="Study figure showing accuracy, peak-error, and recovery measurements under synthetic mean shifts" width="960">
</p>

## Citation

Cite the paper when using this software in research:

```bibtex
@article{ahmad2026frugal,
  author  = {Ahmad, Hussein Ahmad and Mortazavi, Seyyed Kasra and
             Benarbia, Taha and Al Machot, Fadi and Kyamakya, Kyandoghere},
  title   = {Risk-Aware Dynamic Ensembling for Time-Series Forecasting
             under Concept Drift: A Frugal Adaptation Framework},
  journal = {Procedia Computer Science},
  volume  = {280},
  pages   = {1260--1265},
  year    = {2026},
  doi     = {10.1016/j.procs.2026.04.168},
  url     = {https://www.sciencedirect.com/science/article/pii/S1877050926011816}
}
```

## License

[MIT](LICENSE).
