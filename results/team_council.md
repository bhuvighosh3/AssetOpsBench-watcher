# Cross-team council

Post-hoc ensembles of the team's saved per-question probabilities (equal weights, P(yes) ≥ 0.5; Strands urgency is one-hot because its score head returns a scalar). Same 8 alarms as every backend. Reference: Strands few-shot as published = **0.858**. p = exact paired sign-flip test vs that reference (n = 8); CI = paired-bootstrap 95% CI of Δ.

## Pre-registered councils

| Council | Score | Actions | Δ vs Strands few-shot | 95% CI | p | W/T/L |
|---|---|---|---|---|---|---|
| strands few-shot + jev zero-shot | **0.902** | 8/8 | +0.044 | [+0.000, +0.087] | 0.250 | 3/5/0 |
| strands few-shot + jev zero-shot + kev few-shot-only | **0.906** | 8/8 | +0.048 | [+0.013, +0.091] | 0.125 | 4/4/0 |
| strands few-shot + jev zero-shot + qwen 3B few-shot | **0.897** | 8/8 | +0.039 | [-0.006, +0.080] | 0.180 | 6/0/2 |
| strands few-shot + jev zero-shot + kev few-shot-only + qwen 3B few-shot | **0.897** | 8/8 | +0.039 | [-0.006, +0.080] | 0.180 | 6/0/2 |
| jev zero-shot + qwen 3B few-shot | **0.902** | 8/8 | +0.044 | [-0.005, +0.089] | 0.172 | 6/0/2 |
| jev zero-shot + kev few-shot-only + qwen 3B few-shot | **0.897** | 8/8 | +0.039 | [-0.006, +0.080] | 0.180 | 6/0/2 |
| strands few-shot + strands zero-shot + jev zero-shot + kev few-shot-only + qwen 3B few-shot + qwen 1.5B few-shot-only | **0.887** | 8/8 | +0.030 | [-0.028, +0.081] | 0.500 | 3/4/1 |

**Leave-one-out selected council** (chosen on 7 alarms, scored on the held-out one, over all 112 combinations of 2–5 backends): **0.883** (Δ +0.025, CI [-0.020, +0.072], p = 0.438). The in-sample best combination (strands few-shot + jev zero-shot + kev few-shot-only) scores 0.906; the gap to the LOO score is the optimism from picking on the test alarms.

## Single backends re-scored under the same rule (P(yes) ≥ 0.5)

| Backend | Score | Actions |
|---|---|---|
| strands few-shot | 0.845 | 8/8 |
| strands zero-shot | 0.728 | 7/8 |
| jev zero-shot | 0.791 | 6/8 |
| kev few-shot-only | 0.673 | 6/8 |
| qwen 3B few-shot | 0.752 | 6/8 |
| qwen 1.5B few-shot-only | 0.708 | 5/8 |
| laya | 0.505 | 4/8 |

Strands and Kev were published with P(yes) ≥ 0.3, which is why their single scores here are lower (0.845, 0.673) than in their own results files (0.858, 0.748).
