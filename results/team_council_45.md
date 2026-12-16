# Cross-team council (45 alarms)

Post-hoc ensembles of the team's saved per-question probabilities (equal weights, P(yes) ≥ 0.5). All 45 alarms from the expanded benchmark. Reference: Strands few-shot = **0.720**. p = Monte Carlo sign-flip test vs that reference (n = 45, 100k samples).

## Pre-registered councils

| Council | Score | Actions | Δ vs Strands few-shot | p | W/T/L |
|---|---|---|---|---|---|
| strands few-shot + jev zero-shot | **0.794** | 35/45 | +0.073 | 0.001 | 20/20/5 |
| strands few-shot + jev zero-shot + kev few-shot-only | **0.792** | 38/45 | +0.071 | 0.002 | 22/17/6 |
| strands few-shot + jev zero-shot + qwen 3B few-shot | **0.718** | 31/45 | -0.003 | 0.922 | 19/9/17 |
| strands few-shot + jev zero-shot + kev few-shot-only + qwen 3B few-shot | **0.719** | 30/45 | -0.002 | 0.958 | 22/7/16 |
| jev zero-shot + qwen 3B few-shot | **0.685** | 28/45 | -0.035 | 0.256 | 19/3/23 |
| jev zero-shot + kev few-shot-only + qwen 3B few-shot | **0.702** | 28/45 | -0.018 | 0.511 | 22/4/19 |
| strands few-shot + strands zero-shot + jev zero-shot + kev few-shot-only + qwen 3B few-shot + qwen 1.5B few-shot-only | **0.714** | 32/45 | -0.006 | 0.843 | 13/21/11 |
| jev zero-shot + bert | **0.760** | 35/45 | +0.039 | 0.171 | 29/4/12 |
| strands few-shot + jev zero-shot + bert | **0.771** | 34/45 | +0.050 | 0.037 | 30/5/10 |
| jev zero-shot + bert + logreg | **0.712** | 35/45 | -0.008 | 0.773 | 24/4/17 |

## Single backends re-scored under the same rule (P(yes) ≥ 0.5)

| Backend | Score | Actions |
|---|---|---|
| strands few-shot | 0.690 | 31/45 |
| strands zero-shot | 0.690 | 31/45 |
| jev zero-shot | 0.767 | 29/45 |
| kev few-shot-only | 0.569 | 12/45 |
| qwen 3B few-shot | 0.591 | 22/45 |
| qwen 1.5B few-shot-only | 0.562 | 16/45 |
| laya | 0.421 | 15/45 |
| bert | 0.655 | 31/45 |
| logreg | 0.670 | 33/45 |
| gboost | 0.660 | 33/45 |
| jevos | 0.652 | 20/45 |
