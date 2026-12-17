# Significance of the 45-alarm test-set benchmark

All backends were scored on the same 45 test alarms (few-shot examples come only from the separate few-shot pool). CIs: 10,000 bootstrap resamples of the alarms (seed 20261215), 95% percentile. Tests: exact two-sided paired sign-flip permutation over all 2^45 sign patterns (counted exactly by integer convolution), Holm-adjusted within each family. Rows marked post-hoc were built from saved probabilities with P(yes) ≥ 0.5; Strands, Jev and Kev rows are as published (P(yes) ≥ 0.3).

**Data notes**

- 'strands zero-shot' and 'strands few-shot' have identical per-alarm scores and actions on all 45 alarms; they are one data point, not two.
- 'qwen Qwen2.5-1.5B zero-shot [nodebias]' ran on mps but its debias4 baseline ran on cuda; a 1.5B zero-shot re-run on MPS matched the L4 run on 266/270 decisions, so the device effect is small but not zero.
- 'qwen Qwen2.5-1.5B few-shot [nodebias]' ran on mps but its debias4 baseline ran on cuda; a 1.5B zero-shot re-run on MPS matched the L4 run on 266/270 decisions, so the device effect is small but not zero.
- 'qwen Qwen2.5-1.5B few-shot-only [nodebias]' ran on mps but its debias4 baseline ran on cuda; a 1.5B zero-shot re-run on MPS matched the L4 run on 266/270 decisions, so the device effect is small but not zero.
- 'qwen Qwen2.5-1.5B contrastive [nodebias]' ran on mps but its debias4 baseline ran on cuda; a 1.5B zero-shot re-run on MPS matched the L4 run on 266/270 decisions, so the device effect is small but not zero.
- 'qwen Qwen2.5-1.5B zero-shot [debias4-calib]' ran on mps but its debias4 baseline ran on cuda; a 1.5B zero-shot re-run on MPS matched the L4 run on 266/270 decisions, so the device effect is small but not zero.
- 'qwen Qwen2.5-1.5B few-shot [debias4-calib]' ran on mps but its debias4 baseline ran on cuda; a 1.5B zero-shot re-run on MPS matched the L4 run on 266/270 decisions, so the device effect is small but not zero.
- 'qwen Qwen2.5-1.5B few-shot-only [debias4-calib]' ran on mps but its debias4 baseline ran on cuda; a 1.5B zero-shot re-run on MPS matched the L4 run on 266/270 decisions, so the device effect is small but not zero.
- 'qwen Qwen2.5-1.5B contrastive [debias4-calib]' ran on mps but its debias4 baseline ran on cuda; a 1.5B zero-shot re-run on MPS matched the L4 run on 266/270 decisions, so the device effect is small but not zero.
- The in-sample best Qwen council on the 45 alarms is the 8-alarm headline council (council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B) zero-shot), so it is listed once, under its headline name.

**Sanity check:** recomputed means match each file's `avg_weighted_score` to 4 dp for 48/48 rows.

## 1. Mean score and action accuracy with 95% CIs

| Backend | Mean score | 95% CI | Actions | 95% bootstrap CI | 95% exact (Clopper-Pearson) |
|---|---|---|---|---|---|
| jev zero-shot | 0.7656 | [0.706, 0.823] | 29/45 | [0.511, 0.778] | [0.488, 0.781] |
| strands zero-shot | 0.7203 | [0.677, 0.763] | 31/45 | [0.556, 0.822] | [0.534, 0.818] |
| strands few-shot | 0.7203 | [0.677, 0.763] | 31/45 | [0.556, 0.822] | [0.534, 0.818] |
| rules v2 | 0.6914 | [0.640, 0.741] | 33/45 | [0.600, 0.867] | [0.581, 0.854] |
| bert | 0.6842 | [0.626, 0.742] | 31/45 | [0.556, 0.822] | [0.534, 0.818] |
| logreg | 0.6700 | [0.614, 0.723] | 33/45 | [0.600, 0.867] | [0.581, 0.854] |
| strands contrastive | 0.6647 | [0.613, 0.716] | 33/45 | [0.600, 0.867] | [0.581, 0.854] |
| gboost | 0.6597 | [0.604, 0.713] | 33/45 | [0.600, 0.867] | [0.581, 0.854] |
| jevos zero-shot | 0.6536 | [0.599, 0.709] | 20/45 | [0.289, 0.600] | [0.296, 0.600] |
| rules v1 | 0.6469 | [0.589, 0.704] | 25/45 | [0.422, 0.711] | [0.400, 0.704] |
| rules v3 | 0.6314 | [0.579, 0.682] | 33/45 | [0.600, 0.867] | [0.581, 0.854] |
| qwen council 0.5B+3B+reranker zero-shot [8-alarm headline] | 0.6244 | [0.569, 0.680] | 24/45 | [0.378, 0.689] | [0.379, 0.683] |
| qwen Qwen2.5-3B zero-shot | 0.5989 | [0.544, 0.654] | 25/45 | [0.400, 0.711] | [0.400, 0.704] |
| qwen cascade 1.5B→3B τ=0.6 zero-shot | 0.5967 | [0.546, 0.647] | 26/45 | [0.422, 0.711] | [0.422, 0.723] |
| qwen Qwen2.5-3B few-shot | 0.5906 | [0.534, 0.648] | 22/45 | [0.333, 0.644] | [0.337, 0.642] |
| qwen Qwen2.5-1.5B few-shot [nodebias] | 0.5878 | [0.525, 0.649] | 21/45 | [0.333, 0.622] | [0.317, 0.621] |
| kev zero-shot | 0.5828 | [0.531, 0.636] | 17/45 | [0.244, 0.511] | [0.238, 0.535] |
| qwen Qwen2.5-3B few-shot-only | 0.5797 | [0.530, 0.628] | 16/45 | [0.222, 0.489] | [0.219, 0.512] |
| qwen Qwen2.5-1.5B zero-shot [nodebias] | 0.5797 | [0.519, 0.639] | 22/45 | [0.333, 0.623] | [0.337, 0.642] |
| qwen cascade 1.5B→3B τ=0.6 few-shot-only | 0.5797 | [0.530, 0.628] | 16/45 | [0.222, 0.489] | [0.219, 0.512] |
| kev few-shot | 0.5728 | [0.520, 0.627] | 16/45 | [0.222, 0.489] | [0.219, 0.512] |
| qwen Qwen2.5-3B contrastive | 0.5631 | [0.510, 0.617] | 20/45 | [0.311, 0.600] | [0.296, 0.600] |
| qwen cascade 1.5B→3B τ=0.6 few-shot | 0.5625 | [0.512, 0.615] | 23/45 | [0.356, 0.667] | [0.358, 0.663] |
| qwen Qwen2.5-1.5B few-shot-only | 0.5622 | [0.499, 0.625] | 16/45 | [0.222, 0.489] | [0.219, 0.512] |
| qwen Qwen2.5-1.5B zero-shot | 0.5617 | [0.509, 0.615] | 25/45 | [0.400, 0.689] | [0.400, 0.704] |
| qwen Qwen2.5-1.5B zero-shot [debias4-calib] | 0.5583 | [0.506, 0.609] | 18/45 | [0.267, 0.556] | [0.257, 0.557] |
| qwen Qwen2.5-1.5B few-shot-only [nodebias] | 0.5578 | [0.502, 0.616] | 16/45 | [0.222, 0.489] | [0.219, 0.512] |
| qwen Qwen2.5-1.5B few-shot [debias4-calib] | 0.5572 | [0.504, 0.611] | 18/45 | [0.267, 0.556] | [0.257, 0.557] |
| kev few-shot-only | 0.5442 | [0.489, 0.598] | 12/45 | [0.156, 0.400] | [0.146, 0.419] |
| qwen Qwen2.5-1.5B contrastive [debias4-calib] | 0.5375 | [0.487, 0.589] | 20/45 | [0.311, 0.578] | [0.296, 0.600] |
| qwen Qwen2.5-1.5B contrastive [nodebias] | 0.5311 | [0.468, 0.593] | 17/45 | [0.244, 0.511] | [0.238, 0.535] |
| qwen Qwen2.5-1.5B few-shot | 0.5308 | [0.482, 0.581] | 22/45 | [0.333, 0.623] | [0.337, 0.642] |
| qwen Qwen2.5-1.5B few-shot-only [debias4-calib] | 0.5292 | [0.473, 0.586] | 6/45 | [0.044, 0.244] | [0.051, 0.268] |
| qwen Qwen2.5-0.5B zero-shot [debias4-calib] | 0.4836 | [0.420, 0.546] | 16/45 | [0.222, 0.489] | [0.219, 0.512] |
| qwen cascade 1.5B→3B τ=0.6 contrastive | 0.4761 | [0.429, 0.526] | 20/45 | [0.311, 0.578] | [0.296, 0.600] |
| reranker Qwen3-Reranker-0.6B contrastive | 0.4758 | [0.417, 0.536] | 18/45 | [0.267, 0.556] | [0.257, 0.557] |
| nli ModernBERT-large-zeroshot-v2.0 zero-shot | 0.4686 | [0.411, 0.527] | 18/45 | [0.267, 0.556] | [0.257, 0.557] |
| qwen Qwen2.5-0.5B few-shot-only | 0.4617 | [0.419, 0.507] | 15/45 | [0.200, 0.467] | [0.200, 0.490] |
| qwen Qwen2.5-0.5B few-shot-only [debias4-calib] | 0.4581 | [0.411, 0.507] | 11/45 | [0.133, 0.378] | [0.129, 0.395] |
| qwen Qwen2.5-0.5B few-shot [debias4-calib] | 0.4456 | [0.391, 0.503] | 15/45 | [0.200, 0.467] | [0.200, 0.490] |
| qwen Qwen2.5-1.5B contrastive | 0.4411 | [0.389, 0.493] | 19/45 | [0.289, 0.578] | [0.277, 0.578] |
| reranker Qwen3-Reranker-0.6B zero-shot | 0.4369 | [0.387, 0.486] | 17/45 | [0.244, 0.511] | [0.238, 0.535] |
| laya | 0.4211 | [0.379, 0.465] | 15/45 | [0.200, 0.467] | [0.200, 0.490] |
| reranker Qwen3-Reranker-0.6B few-shot-only | 0.4022 | [0.353, 0.451] | 6/45 | [0.044, 0.244] | [0.051, 0.268] |
| reranker Qwen3-Reranker-0.6B few-shot | 0.3986 | [0.349, 0.447] | 11/45 | [0.133, 0.378] | [0.129, 0.395] |
| qwen Qwen2.5-0.5B few-shot | 0.3792 | [0.331, 0.429] | 6/45 | [0.044, 0.244] | [0.051, 0.268] |
| qwen Qwen2.5-0.5B zero-shot | 0.3736 | [0.329, 0.420] | 6/45 | [0.044, 0.244] | [0.051, 0.268] |
| qwen Qwen2.5-0.5B contrastive | 0.3592 | [0.316, 0.404] | 5/45 | [0.022, 0.222] | [0.037, 0.241] |
| qwen Qwen2.5-0.5B contrastive [debias4-calib] | 0.3589 | [0.301, 0.417] | 10/45 | [0.111, 0.356] | [0.112, 0.371] |
| qwen Qwen2.5-0.5B contrastive [nodebias] | 0.2714 | [0.230, 0.313] | 5/45 | [0.022, 0.200] | [0.037, 0.241] |
| qwen Qwen2.5-0.5B few-shot-only [nodebias] | 0.2706 | [0.229, 0.312] | 5/45 | [0.022, 0.200] | [0.037, 0.241] |
| qwen Qwen2.5-0.5B zero-shot [nodebias] | 0.2681 | [0.228, 0.308] | 5/45 | [0.022, 0.200] | [0.037, 0.241] |
| qwen Qwen2.5-0.5B few-shot [nodebias] | 0.2625 | [0.222, 0.304] | 5/45 | [0.022, 0.200] | [0.037, 0.241] |

## 2. Paired tests (A − B, per-alarm weighted score)

| Family | A | B | Diff | 95% paired-bootstrap CI | p (exact sign-flip) | p Holm | W/T/L | Δ action acc |
|---|---|---|---|---|---|---|---|---|
| jev zero-shot vs every other single backend | jev zero-shot | strands zero-shot | +0.0453 | [-0.007, 0.099] | 0.1060 | 0.1297 | 23/5/17 | -0.044 |
| jev zero-shot vs every other single backend | jev zero-shot | rules v2 | +0.0742 | [-0.000, 0.151] | 0.0649 | 0.1297 | 20/11/14 | -0.089 |
| jev zero-shot vs every other single backend | jev zero-shot | bert | +0.0814 | [0.008, 0.156] | 0.0409 | 0.1226 | 22/8/15 | -0.044 |
| jev zero-shot vs every other single backend | jev zero-shot | logreg | +0.0956 | [0.017, 0.176] | 0.0244 | 0.0978 | 28/4/13 | -0.089 |
| jev zero-shot vs every other single backend | jev zero-shot | strands contrastive | +0.1008 | [0.036, 0.165] | 0.0039 | 0.0284 | 31/1/13 | -0.089 |
| jev zero-shot vs every other single backend | jev zero-shot | gboost | +0.1058 | [0.031, 0.185] | 0.0114 | 0.0568 | 27/5/13 | -0.089 |
| jev zero-shot vs every other single backend | jev zero-shot | jevos zero-shot | +0.1119 | [0.036, 0.190] | 0.0073 | 0.0441 | 26/7/12 | +0.200 |
| jev zero-shot vs every other single backend | jev zero-shot | rules v1 | +0.1186 | [0.044, 0.193] | 0.0036 | 0.0284 | 26/7/12 | +0.089 |
| jev zero-shot vs every other single backend | jev zero-shot | rules v3 | +0.1342 | [0.058, 0.213] | 0.0016 | 0.0143 | 28/6/11 | -0.089 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-3B zero-shot | +0.1667 | [0.095, 0.237] | 0.0001 | 0.0006 | 33/1/11 | +0.089 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-3B few-shot | +0.1750 | [0.099, 0.248] | 0.0001 | 0.0006 | 35/0/10 | +0.156 |
| jev zero-shot vs every other single backend | jev zero-shot | kev zero-shot | +0.1828 | [0.112, 0.254] | 0.0000 | 0.0002 | 31/3/11 | +0.267 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-3B few-shot-only | +0.1858 | [0.115, 0.253] | 0.0000 | 0.0002 | 36/0/9 | +0.289 |
| jev zero-shot vs every other single backend | jev zero-shot | kev few-shot | +0.1928 | [0.119, 0.266] | 0.0000 | 0.0002 | 31/3/11 | +0.289 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-3B contrastive | +0.2025 | [0.133, 0.271] | 0.0000 | 0.0000 | 37/1/7 | +0.200 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-1.5B few-shot-only | +0.2033 | [0.124, 0.282] | 0.0000 | 0.0002 | 34/0/11 | +0.289 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-1.5B zero-shot | +0.2039 | [0.141, 0.267] | 0.0000 | 0.0000 | 37/0/8 | +0.089 |
| jev zero-shot vs every other single backend | jev zero-shot | kev few-shot-only | +0.2214 | [0.153, 0.290] | 0.0000 | 0.0000 | 36/2/7 | +0.378 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-1.5B few-shot | +0.2347 | [0.169, 0.301] | 0.0000 | 0.0000 | 37/0/8 | +0.156 |
| jev zero-shot vs every other single backend | jev zero-shot | reranker Qwen3-Reranker-0.6B contrastive | +0.2897 | [0.209, 0.369] | 0.0000 | 0.0000 | 38/1/6 | +0.244 |
| jev zero-shot vs every other single backend | jev zero-shot | nli ModernBERT-large-zeroshot-v2.0 zero-shot | +0.2969 | [0.227, 0.367] | 0.0000 | 0.0000 | 37/1/7 | +0.244 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-0.5B few-shot-only | +0.3039 | [0.233, 0.372] | 0.0000 | 0.0000 | 40/0/5 | +0.311 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-1.5B contrastive | +0.3244 | [0.251, 0.395] | 0.0000 | 0.0000 | 42/0/3 | +0.222 |
| jev zero-shot vs every other single backend | jev zero-shot | reranker Qwen3-Reranker-0.6B zero-shot | +0.3286 | [0.246, 0.409] | 0.0000 | 0.0000 | 40/0/5 | +0.267 |
| jev zero-shot vs every other single backend | jev zero-shot | laya | +0.3444 | [0.276, 0.409] | 0.0000 | 0.0000 | 40/2/3 | +0.311 |
| jev zero-shot vs every other single backend | jev zero-shot | reranker Qwen3-Reranker-0.6B few-shot-only | +0.3633 | [0.285, 0.443] | 0.0000 | 0.0000 | 41/0/4 | +0.511 |
| jev zero-shot vs every other single backend | jev zero-shot | reranker Qwen3-Reranker-0.6B few-shot | +0.3669 | [0.285, 0.449] | 0.0000 | 0.0000 | 42/0/3 | +0.400 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-0.5B few-shot | +0.3864 | [0.325, 0.447] | 0.0000 | 0.0000 | 43/0/2 | +0.511 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-0.5B zero-shot | +0.3919 | [0.334, 0.449] | 0.0000 | 0.0000 | 44/0/1 | +0.511 |
| jev zero-shot vs every other single backend | jev zero-shot | qwen Qwen2.5-0.5B contrastive | +0.4064 | [0.348, 0.466] | 0.0000 | 0.0000 | 43/0/2 | +0.533 |
| qwen prompt variant vs zero-shot | qwen Qwen2.5-0.5B few-shot | qwen Qwen2.5-0.5B zero-shot | +0.0056 | [-0.021, 0.033] | 0.7060 | 1.0000 | 16/13/16 | +0.000 |
| qwen prompt variant vs zero-shot | qwen Qwen2.5-1.5B few-shot | qwen Qwen2.5-1.5B zero-shot | -0.0308 | [-0.051, -0.014] | 0.0000 | 0.0001 | 0/28/17 | -0.067 |
| qwen prompt variant vs zero-shot | qwen Qwen2.5-3B few-shot | qwen Qwen2.5-3B zero-shot | -0.0083 | [-0.028, 0.009] | 0.4531 | 1.0000 | 2/38/5 | -0.067 |
| qwen prompt variant vs zero-shot | qwen Qwen2.5-0.5B few-shot-only | qwen Qwen2.5-0.5B zero-shot | +0.0881 | [0.040, 0.137] | 0.0013 | 0.0092 | 27/6/12 | +0.200 |
| qwen prompt variant vs zero-shot | qwen Qwen2.5-1.5B few-shot-only | qwen Qwen2.5-1.5B zero-shot | +0.0006 | [-0.079, 0.082] | 0.9946 | 1.0000 | 20/1/24 | -0.200 |
| qwen prompt variant vs zero-shot | qwen Qwen2.5-3B few-shot-only | qwen Qwen2.5-3B zero-shot | -0.0192 | [-0.073, 0.031] | 0.4799 | 1.0000 | 16/14/15 | -0.200 |
| qwen prompt variant vs zero-shot | qwen Qwen2.5-0.5B contrastive | qwen Qwen2.5-0.5B zero-shot | -0.0144 | [-0.048, 0.018] | 0.4152 | 1.0000 | 16/10/19 | -0.022 |
| qwen prompt variant vs zero-shot | qwen Qwen2.5-1.5B contrastive | qwen Qwen2.5-1.5B zero-shot | -0.1206 | [-0.166, -0.077] | 0.0000 | 0.0000 | 4/8/33 | -0.133 |
| qwen prompt variant vs zero-shot | qwen Qwen2.5-3B contrastive | qwen Qwen2.5-3B zero-shot | -0.0358 | [-0.071, -0.002] | 0.0492 | 0.2953 | 7/26/12 | -0.111 |
| qwen ablation: nodebias vs debias4 | qwen Qwen2.5-0.5B zero-shot [nodebias] | qwen Qwen2.5-0.5B zero-shot | -0.1056 | [-0.161, -0.051] | 0.0007 | 0.0035 | 12/4/29 | -0.022 |
| qwen ablation: nodebias vs debias4 | qwen Qwen2.5-0.5B few-shot [nodebias] | qwen Qwen2.5-0.5B few-shot | -0.1167 | [-0.173, -0.060] | 0.0003 | 0.0023 | 12/5/28 | -0.022 |
| qwen ablation: nodebias vs debias4 | qwen Qwen2.5-0.5B few-shot-only [nodebias] | qwen Qwen2.5-0.5B few-shot-only | -0.1911 | [-0.239, -0.143] | 0.0000 | 0.0000 | 5/4/36 | -0.222 |
| qwen ablation: nodebias vs debias4 | qwen Qwen2.5-0.5B contrastive [nodebias] | qwen Qwen2.5-0.5B contrastive | -0.0878 | [-0.132, -0.044] | 0.0004 | 0.0023 | 9/10/26 | +0.000 |
| qwen ablation: nodebias vs debias4 | qwen Qwen2.5-1.5B zero-shot [nodebias] | qwen Qwen2.5-1.5B zero-shot | +0.0181 | [-0.029, 0.066] | 0.4648 | 0.9297 | 20/8/17 | -0.067 |
| qwen ablation: nodebias vs debias4 | qwen Qwen2.5-1.5B few-shot [nodebias] | qwen Qwen2.5-1.5B few-shot | +0.0569 | [0.014, 0.102] | 0.0163 | 0.0490 | 22/11/12 | -0.022 |
| qwen ablation: nodebias vs debias4 | qwen Qwen2.5-1.5B few-shot-only [nodebias] | qwen Qwen2.5-1.5B few-shot-only | -0.0044 | [-0.030, 0.021] | 0.8003 | 0.9297 | 9/26/10 | +0.000 |
| qwen ablation: nodebias vs debias4 | qwen Qwen2.5-1.5B contrastive [nodebias] | qwen Qwen2.5-1.5B contrastive | +0.0900 | [0.034, 0.145] | 0.0036 | 0.0145 | 28/2/15 | -0.044 |
| qwen ablation: debias4-calib vs debias4 | qwen Qwen2.5-0.5B zero-shot [debias4-calib] | qwen Qwen2.5-0.5B zero-shot | +0.1100 | [0.040, 0.180] | 0.0042 | 0.0291 | 23/8/14 | +0.222 |
| qwen ablation: debias4-calib vs debias4 | qwen Qwen2.5-0.5B few-shot [debias4-calib] | qwen Qwen2.5-0.5B few-shot | +0.0664 | [-0.006, 0.139] | 0.0847 | 0.5081 | 23/5/17 | +0.200 |
| qwen ablation: debias4-calib vs debias4 | qwen Qwen2.5-0.5B few-shot-only [debias4-calib] | qwen Qwen2.5-0.5B few-shot-only | -0.0036 | [-0.036, 0.030] | 0.8442 | 1.0000 | 18/1/26 | -0.089 |
| qwen ablation: debias4-calib vs debias4 | qwen Qwen2.5-0.5B contrastive [debias4-calib] | qwen Qwen2.5-0.5B contrastive | -0.0003 | [-0.062, 0.064] | 1.0000 | 1.0000 | 20/0/25 | +0.111 |
| qwen ablation: debias4-calib vs debias4 | qwen Qwen2.5-1.5B zero-shot [debias4-calib] | qwen Qwen2.5-1.5B zero-shot | -0.0033 | [-0.053, 0.047] | 0.9056 | 1.0000 | 22/3/20 | -0.156 |
| qwen ablation: debias4-calib vs debias4 | qwen Qwen2.5-1.5B few-shot [debias4-calib] | qwen Qwen2.5-1.5B few-shot | +0.0264 | [-0.021, 0.073] | 0.2859 | 1.0000 | 25/3/17 | -0.089 |
| qwen ablation: debias4-calib vs debias4 | qwen Qwen2.5-1.5B few-shot-only [debias4-calib] | qwen Qwen2.5-1.5B few-shot-only | -0.0331 | [-0.093, 0.025] | 0.2844 | 1.0000 | 28/0/17 | -0.222 |
| qwen ablation: debias4-calib vs debias4 | qwen Qwen2.5-1.5B contrastive [debias4-calib] | qwen Qwen2.5-1.5B contrastive | +0.0964 | [0.050, 0.141] | 0.0003 | 0.0020 | 32/2/11 | +0.022 |
| qwen model size (zero-shot) | qwen Qwen2.5-1.5B zero-shot | qwen Qwen2.5-0.5B zero-shot | +0.1881 | [0.129, 0.244] | 0.0000 | 0.0000 | 39/1/5 | +0.422 |
| qwen model size (zero-shot) | qwen Qwen2.5-3B zero-shot | qwen Qwen2.5-1.5B zero-shot | +0.0372 | [-0.022, 0.099] | 0.2481 | 0.2481 | 25/1/19 | +0.000 |
| qwen model size (zero-shot) | qwen Qwen2.5-3B zero-shot | qwen Qwen2.5-0.5B zero-shot | +0.2253 | [0.168, 0.283] | 0.0000 | 0.0000 | 38/0/7 | +0.422 |
| cascade vs its members | qwen cascade 1.5B→3B τ=0.6 zero-shot | qwen Qwen2.5-1.5B zero-shot | +0.0350 | [-0.009, 0.083] | 0.1490 | 0.8329 | 14/21/10 | +0.022 |
| cascade vs its members | qwen cascade 1.5B→3B τ=0.6 zero-shot | qwen Qwen2.5-3B zero-shot | -0.0022 | [-0.044, 0.039] | 0.9278 | 1.0000 | 9/25/11 | +0.022 |
| cascade vs its members | qwen cascade 1.5B→3B τ=0.6 few-shot | qwen Qwen2.5-1.5B few-shot | +0.0317 | [-0.006, 0.074] | 0.1388 | 0.8329 | 11/26/8 | +0.022 |
| cascade vs its members | qwen cascade 1.5B→3B τ=0.6 few-shot | qwen Qwen2.5-3B few-shot | -0.0281 | [-0.077, 0.019] | 0.2688 | 1.0000 | 11/19/15 | +0.022 |
| cascade vs its members | qwen cascade 1.5B→3B τ=0.6 few-shot-only | qwen Qwen2.5-1.5B few-shot-only | +0.0175 | [-0.024, 0.056] | 0.4129 | 1.0000 | 26/6/13 | +0.000 |
| cascade vs its members | qwen cascade 1.5B→3B τ=0.6 few-shot-only | qwen Qwen2.5-3B few-shot-only | +0.0000 | [0.000, 0.000] | 1.0000 | 1.0000 | 0/45/0 | +0.000 |
| cascade vs its members | qwen cascade 1.5B→3B τ=0.6 contrastive | qwen Qwen2.5-1.5B contrastive | +0.0350 | [-0.002, 0.076] | 0.0996 | 0.6973 | 8/33/4 | +0.022 |
| cascade vs its members | qwen cascade 1.5B→3B τ=0.6 contrastive | qwen Qwen2.5-3B contrastive | -0.0869 | [-0.136, -0.038] | 0.0016 | 0.0128 | 8/12/25 | +0.000 |
| 8-alarm headline Qwen configs on 45 | qwen council 0.5B+3B+reranker zero-shot [8-alarm headline] | qwen Qwen2.5-3B zero-shot | +0.0256 | [-0.003, 0.055] | 0.1009 | 0.2017 | 15/21/9 | -0.022 |
| 8-alarm headline Qwen configs on 45 | qwen council 0.5B+3B+reranker zero-shot [8-alarm headline] | jev zero-shot | -0.1411 | [-0.214, -0.065] | 0.0007 | 0.0021 | 12/1/32 | -0.111 |
| 8-alarm headline Qwen configs on 45 | qwen cascade 1.5B→3B τ=0.6 few-shot | qwen Qwen2.5-3B few-shot | -0.0281 | [-0.077, 0.019] | 0.2688 | 0.2688 | 11/19/15 | +0.022 |
| 8-alarm headline Qwen configs on 45 | qwen cascade 1.5B→3B τ=0.6 few-shot | jev zero-shot | -0.2031 | [-0.264, -0.141] | 0.0000 | 0.0000 | 10/0/35 | -0.133 |
| best qwen vs reference backends | qwen Qwen2.5-3B zero-shot | strands zero-shot | -0.1214 | [-0.186, -0.058] | 0.0006 | 0.0024 | 15/2/28 | -0.133 |
| best qwen vs reference backends | qwen Qwen2.5-3B zero-shot | rules v2 | -0.0925 | [-0.159, -0.024] | 0.0120 | 0.0240 | 16/2/27 | -0.178 |
| best qwen vs reference backends | qwen Qwen2.5-3B zero-shot | logreg | -0.0711 | [-0.132, -0.008] | 0.0305 | 0.0305 | 15/1/29 | -0.178 |
| best qwen vs reference backends | qwen Qwen2.5-3B zero-shot | bert | -0.0853 | [-0.139, -0.032] | 0.0039 | 0.0118 | 15/1/29 | -0.133 |

## 3. Honest cascades: leave-one-alarm-out τ selection

τ ∈ {0.30, 0.35, …, 0.90}; for each held-out alarm τ is chosen on the other 44 (max mean score, ties → smaller τ). Optimistic = best τ chosen on all 45. Tag debias4; small = fewer parameters.

| Pair | Variant | Small alone | Big alone | Optimistic τ | Optimistic score | LOO score | Optimism gap |
|---|---|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B→Qwen2.5-3B | zero-shot | 0.4369 | 0.5989 | 0.65 (42/45 deferred) | 0.6031 | 0.5928 | +0.0103 |
| Qwen2.5-1.5B→Qwen2.5-3B | zero-shot | 0.5617 | 0.5989 | 0.70 (45/45 deferred) | 0.5989 | 0.5656 | +0.0333 |
| Qwen2.5-0.5B→Qwen2.5-3B | zero-shot | 0.3736 | 0.5989 | 0.45 (45/45 deferred) | 0.5989 | 0.5953 | +0.0036 |
| Qwen3-Reranker-0.6B→Qwen2.5-3B | few-shot | 0.3986 | 0.5906 | 0.70 (42/45 deferred) | 0.5964 | 0.5964 | +0.0000 |
| Qwen2.5-1.5B→Qwen2.5-3B | few-shot | 0.5308 | 0.5906 | 0.65 (34/45 deferred) | 0.5933 | 0.5714 | +0.0219 |
| Qwen2.5-0.5B→Qwen2.5-3B | few-shot | 0.3792 | 0.5906 | 0.50 (45/45 deferred) | 0.5906 | 0.5867 | +0.0039 |
| Qwen3-Reranker-0.6B→Qwen2.5-3B | few-shot-only | 0.4022 | 0.5797 | 0.75 (41/45 deferred) | 0.5853 | 0.5772 | +0.0081 |
| Qwen2.5-1.5B→Qwen2.5-3B | few-shot-only | 0.5622 | 0.5797 | 0.60 (45/45 deferred) | 0.5797 | 0.5797 | +0.0000 |
| Qwen2.5-0.5B→Qwen2.5-3B | few-shot-only | 0.4617 | 0.5797 | 0.40 (45/45 deferred) | 0.5797 | 0.5797 | +0.0000 |
| Qwen2.5-1.5B→Qwen2.5-3B | contrastive | 0.4411 | 0.5631 | 0.70 (40/45 deferred) | 0.5686 | 0.5469 | +0.0217 |
| Qwen2.5-0.5B→Qwen2.5-3B | contrastive | 0.3592 | 0.5631 | 0.40 (45/45 deferred) | 0.5631 | 0.5631 | +0.0000 |
| Qwen3-Reranker-0.6B→Qwen2.5-1.5B | zero-shot | 0.4369 | 0.5617 | 0.80 (44/45 deferred) | 0.5625 | 0.5608 | +0.0017 |
| Qwen2.5-0.5B→Qwen2.5-1.5B | few-shot-only | 0.4617 | 0.5622 | 0.40 (45/45 deferred) | 0.5622 | 0.5522 | +0.0100 |
| Qwen3-Reranker-0.6B→Qwen2.5-1.5B | few-shot-only | 0.4022 | 0.5622 | 0.85 (45/45 deferred) | 0.5622 | 0.5444 | +0.0178 |
| Qwen2.5-0.5B→Qwen2.5-1.5B | zero-shot | 0.3736 | 0.5617 | 0.45 (45/45 deferred) | 0.5617 | 0.5533 | +0.0083 |
| Qwen3-Reranker-0.6B→Qwen2.5-3B | contrastive | 0.4758 | 0.5631 | 0.90 (39/45 deferred) | 0.5425 | 0.5425 | +0.0000 |
| Qwen3-Reranker-0.6B→Qwen2.5-1.5B | few-shot | 0.3986 | 0.5308 | 0.70 (42/45 deferred) | 0.5325 | 0.5308 | +0.0017 |
| Qwen2.5-0.5B→Qwen2.5-1.5B | few-shot | 0.3792 | 0.5308 | 0.50 (45/45 deferred) | 0.5308 | 0.5267 | +0.0042 |
| Qwen2.5-0.5B→Qwen3-Reranker-0.6B | contrastive | 0.3592 | 0.4758 | 0.40 (45/45 deferred) | 0.4758 | 0.4694 | +0.0064 |
| Qwen3-Reranker-0.6B→Qwen2.5-1.5B | contrastive | 0.4758 | 0.4411 | 0.30 (0/45 deferred) | 0.4758 | 0.4697 | +0.0061 |
| Qwen2.5-0.5B→Qwen3-Reranker-0.6B | few-shot-only | 0.4617 | 0.4022 | 0.35 (30/45 deferred) | 0.4583 | 0.4206 | +0.0378 |
| Qwen2.5-0.5B→Qwen2.5-1.5B | contrastive | 0.3592 | 0.4411 | 0.40 (45/45 deferred) | 0.4411 | 0.4356 | +0.0056 |
| Qwen2.5-0.5B→Qwen3-Reranker-0.6B | zero-shot | 0.3736 | 0.4369 | 0.45 (45/45 deferred) | 0.4369 | 0.4342 | +0.0028 |
| Qwen2.5-0.5B→Qwen3-Reranker-0.6B | few-shot | 0.3792 | 0.3986 | 0.50 (45/45 deferred) | 0.3986 | 0.3944 | +0.0042 |

**Joint selection of (pair, variant, τ)** over all 312 cascade candidates: optimistic `Qwen3-Reranker-0.6B→Qwen2.5-3B zero-shot τ=0.65` = 0.6031; leave-one-alarm-out = 0.5725 (gap +0.0306).

## 4. Honest Qwen councils: leave-one-alarm-out selection

| Scope | Candidates | Optimistic pick | Optimistic score | LOO score | Optimism gap |
|---|---|---|---|---|---|
| zero-shot | 11 | council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B) zero-shot | 0.6244 | 0.6244 | +0.0000 |
| few-shot | 11 | council(Qwen2.5-3B+Qwen3-Reranker-0.6B) few-shot | 0.6231 | 0.6231 | +0.0000 |
| few-shot-only | 11 | council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B) few-shot-only | 0.5739 | 0.5531 | +0.0208 |
| contrastive | 11 | council(Qwen2.5-3B+Qwen3-Reranker-0.6B) contrastive | 0.5778 | 0.5778 | +0.0000 |
| all variants | 44 | council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B) zero-shot | 0.6244 | 0.5928 | +0.0317 |

Resolution: mean-score CIs here are 0.08–0.13 wide (vs 0.16–0.38 on the 8 alarms), and action accuracy moves in 1/45 steps.
