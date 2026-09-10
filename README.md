# Risk-Aware Dynamic Ensemble Forecasting

This repository implements a two-expert online gate for time-series forecasting under concept drift.

The gate combines PatchTST and DLinear forecasts. It tracks one observed error per expert with an exponential moving average (EMA), assigns softmax weights, and uses equal weights when both EMA errors exceed a selected distress threshold.

## Experiment snapshot

The experiment uses two frozen experts, a 96-step forecast horizon, ETTm1 and Exchange data, and synthetic mean shifts at 3σ and 5σ. PatchTST supplies stable long-context forecasts. DLinear supplies short-context forecasts that can respond differently after a shift. The gate uses `alpha=0.3`, `beta=5`, and a 95th-percentile distress threshold.

The architecture below shows the full path from two expert forecasts to EMA-based weighting. The fallback assigns equal weights when both tracked errors exceed the threshold. The second figure shows accuracy, peak-error, and recovery measurements for the two shift levels.

![Two-expert risk-aware ensemble architecture](figures/risk-aware-framework.png)

![Accuracy, peak-error, and recovery measurements](figures/global-performance.png)

## Included material

- Two-expert gating code with EMA, softmax weights, and equal-weight distress fallback.
- A command-line evaluator for stored PatchTST and DLinear forecasts.
- The study settings and four benchmark result rows.
- Unit tests for feedback order and fallback behavior.

## Excluded material

- Training datasets, checkpoints, virtual environments, PDFs, draft files, and generated intermediate files.
- The full THUML Time-Series-Library source tree.

## Input format

Provide an NPZ file with these arrays:

| Array | Shape | Meaning |
| --- | --- | --- |
| `targets` | `(steps, horizon, ...)` | Observed forecast targets. |
| `pred_patchtst` | `(steps, horizon, ...)` | PatchTST forecasts. |
| `pred_dlinear` | `(steps, horizon, ...)` | DLinear forecasts. |

The evaluator assigns weights before it reads the feedback target for that forecast. It updates the EMA state from `feedback_step=0` after scoring the forecast.

## Run

```bash
python -m pip install -e .
python scripts/evaluate_two_expert_gate.py --input local_forecasts.npz --output outputs/metrics.json
python -m unittest discover -s tests
```

## Benchmark results

`results/benchmark_results.csv` contains four benchmark result rows. The repository does not include the forecast arrays, datasets, or checkpoints used to calculate those rows.

## Citation

Use the repository citation metadata in [`CITATION.cff`](CITATION.cff). GitHub displays a **Cite this repository** option after the repository is pushed.

## License

Select a project license with all code authors before making this repository public.
