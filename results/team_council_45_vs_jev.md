# Cross-team council — 45-alarm test set

Post-hoc ensembles of the team's saved per-question probabilities (equal weights, P(yes) ≥ 0.5; Strands urgency is one-hot because its score head returns a scalar). All 45 test alarms; few-shot examples come only from the separate few-shot pool. Reference: Jev zero-shot as published = **0.766**. p = exact paired sign-flip test vs that reference (n = 45); CI = paired-bootstrap 95% CI of Δ.

## Pre-registered councils

Councils were declared before any 45-alarm council was scored: the seven 8-alarm shapes with each family slot filled by that family's best published variant on the 45 alarms (Strands zero-shot = few-shot there, so the second Strands slot is contrastive), plus the top-3 and top-4 singles by published mean and all eleven backends.

| Council | Score | Actions | Δ vs Jev zero-shot | 95% CI | p | W/T/L |
|---|---|---|---|---|---|---|
| strands zero-shot + jev zero-shot | **0.794** | 35/45 | +0.028 | [-0.009, +0.067] | 0.164 | 19/9/17 |
| strands zero-shot + jev zero-shot + kev zero-shot | **0.776** | 35/45 | +0.011 | [-0.032, +0.056] | 0.646 | 14/14/17 |
| strands zero-shot + jev zero-shot + qwen 3B zero-shot | **0.717** | 31/45 | -0.049 | [-0.105, +0.010] | 0.109 | 13/7/25 |
| strands zero-shot + jev zero-shot + kev zero-shot + qwen 3B zero-shot | **0.721** | 31/45 | -0.045 | [-0.099, +0.012] | 0.131 | 13/7/25 |
| jev zero-shot + qwen 3B zero-shot | **0.673** | 28/45 | -0.093 | [-0.153, -0.031] | 0.006 | 9/4/32 |
| jev zero-shot + kev zero-shot + qwen 3B zero-shot | **0.701** | 28/45 | -0.065 | [-0.123, -0.005] | 0.039 | 12/6/27 |
| strands zero-shot + strands contrastive + jev zero-shot + kev zero-shot + qwen 3B zero-shot + qwen 1.5B few-shot-only | **0.700** | 30/45 | -0.066 | [-0.131, +0.004] | 0.069 | 13/3/29 |
| jev zero-shot + strands zero-shot + bert | **0.771** | 34/45 | +0.005 | [-0.056, +0.070] | 0.886 | 17/11/17 |
| jev zero-shot + strands zero-shot + bert + logreg | **0.726** | 35/45 | -0.039 | [-0.108, +0.031] | 0.286 | 15/8/22 |
| strands zero-shot + strands contrastive + jev zero-shot + kev zero-shot + qwen 3B zero-shot + qwen 1.5B few-shot-only + laya + bert + logreg + gboost + jevos zero-shot | **0.738** | 33/45 | -0.027 | [-0.095, +0.044] | 0.457 | 16/8/21 |

**Leave-one-out selected council** (chosen on 44 alarms, scored on the held-out one, over all 1012 combinations of 2–5 backends): **0.784** (Δ +0.018, CI [-0.036, +0.075], p = 0.544). The in-sample best combination (strands zero-shot + strands contrastive + jev zero-shot + qwen 1.5B few-shot-only) scores 0.801; the gap to the LOO score is the optimism from picking on the test alarms.

## Single backends re-scored under the same rule (P(yes) ≥ 0.5)

| Backend | Score | Actions |
|---|---|---|
| strands zero-shot | 0.690 | 31/45 |
| strands contrastive | 0.679 | 33/45 |
| jev zero-shot | 0.767 | 29/45 |
| kev zero-shot | 0.604 | 17/45 |
| qwen 3B zero-shot | 0.599 | 25/45 |
| qwen 1.5B few-shot-only | 0.562 | 16/45 |
| laya | 0.421 | 15/45 |
| bert | 0.655 | 31/45 |
| logreg | 0.670 | 33/45 |
| gboost | 0.660 | 33/45 |
| jevos zero-shot | 0.652 | 20/45 |

Strands, Jev and Kev were published with P(yes) ≥ 0.3, so their single scores here can differ from their own results files.
