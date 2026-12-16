# Significance of the 8-alarm decision-backend benchmark

All backends were scored on the same 8 alarms. CIs: 10,000 bootstrap resamples of the alarms (seed 20261122), 95% percentile. Tests: exact two-sided paired sign-flip permutation (2^8 = 256 sign patterns; smallest possible p = 2/256 = 0.0078 when all 8 differences are non-zero, larger when some alarms tie). Rows marked post-hoc were built from saved probabilities.

**Data notes**

- jev_selective_results.json has no per-alarm scores (it is a top_two_probability_margin coverage/risk curve over 9 thresholds), so it is not a backend row.
- results/laya_results.json (older VM retrain) has the same mean (0.5047) but different per-alarm scores on ALR-CH6-004, ALR-MP1-002; legacy8/laya_eval_results.json is used.
- Qwen2.5-0.5B-Instruct|v2-fewshot|nodebias: rescore() from the stored (4-dp rounded) probabilities gives 0.45 on ALR-MP1-002 vs stored 0.6 because failure_code labels ['FC001', 'FC002'] tie at 0.3611 after rounding and argmax picks the first, while the original run picked the other. Stored per-alarm scores are used for this row (they match the summary); qwen_analysis.json reports this config lower because it uses rescore(). This row is not used in any council or cascade.
- 'strands few-shot' and 'strands few-shot-only' have identical per-alarm scores on all 8 alarms (same file); they are effectively one data point, not two.

**Sanity check:** recomputed means match each file's `avg_weighted_score` to 4 dp for 25/25 single-model rows.

## 1. Mean score and action accuracy with 95% bootstrap CIs

| Backend | Mean score | 95% CI | Action acc | 95% bootstrap CI | 95% exact (Clopper-Pearson) |
|---|---|---|---|---|---|
| strands few-shot | 0.8578 | [0.761, 0.947] | 8/8 | [1.000, 1.000] | [0.631, 1.000] |
| strands few-shot-only | 0.8578 | [0.761, 0.947] | 8/8 | [1.000, 1.000] | [0.631, 1.000] |
| qwen cascade 1.5B→3B τ=0.6 few-shot | 0.7922 | [0.666, 0.911] | 6/8 | [0.375, 1.000] | [0.349, 0.968] |
| jev zero-shot | 0.7906 | [0.645, 0.930] | 6/8 | [0.375, 1.000] | [0.349, 0.968] |
| strands zero-shot | 0.7656 | [0.669, 0.853] | 7/8 | [0.625, 1.000] | [0.473, 0.997] |
| qwen best council(Qwen2.5-0.5B+Qwen2.5-3B) few-shot [selected in-sample] | 0.7578 | [0.622, 0.878] | 6/8 | [0.375, 1.000] | [0.349, 0.968] |
| qwen Qwen2.5-3B few-shot | 0.7516 | [0.631, 0.870] | 6/8 | [0.375, 1.000] | [0.349, 0.968] |
| kev few-shot-only | 0.7484 | [0.528, 0.906] | 6/8 | [0.375, 1.000] | [0.349, 0.968] |
| qwen Qwen2.5-1.5B few-shot-only | 0.7078 | [0.602, 0.816] | 5/8 | [0.250, 0.875] | [0.245, 0.915] |
| kev zero-shot | 0.6641 | [0.511, 0.802] | 3/8 | [0.125, 0.750] | [0.085, 0.755] |
| qwen Qwen2.5-1.5B zero-shot | 0.6531 | [0.542, 0.772] | 4/8 | [0.125, 0.875] | [0.157, 0.843] |
| qwen Qwen2.5-1.5B few-shot-only [nodebias] | 0.6516 | [0.539, 0.777] | 4/8 | [0.125, 0.875] | [0.157, 0.843] |
| qwen Qwen2.5-1.5B few-shot | 0.6500 | [0.498, 0.803] | 3/8 | [0.125, 0.750] | [0.085, 0.755] |
| qwen Qwen2.5-0.5B few-shot-only | 0.6469 | [0.559, 0.730] | 4/8 | [0.125, 0.875] | [0.157, 0.843] |
| reranker Qwen3-Reranker-0.6B few-shot-only | 0.6375 | [0.520, 0.767] | 5/8 | [0.250, 0.875] | [0.245, 0.915] |
| qwen Qwen2.5-1.5B few-shot [nodebias] | 0.6125 | [0.466, 0.756] | 3/8 | [0.125, 0.750] | [0.085, 0.755] |
| qwen Qwen2.5-3B zero-shot | 0.6000 | [0.466, 0.709] | 5/8 | [0.250, 0.875] | [0.245, 0.915] |
| qwen Qwen2.5-1.5B zero-shot [nodebias] | 0.5844 | [0.498, 0.675] | 3/8 | [0.125, 0.750] | [0.085, 0.755] |
| reranker Qwen3-Reranker-0.6B zero-shot | 0.5141 | [0.408, 0.614] | 2/8 | [0.000, 0.625] | [0.032, 0.651] |
| kev few-shot | 0.5125 | [0.364, 0.681] | 1/8 | [0.000, 0.375] | [0.003, 0.527] |
| qwen Qwen2.5-0.5B few-shot | 0.5078 | [0.386, 0.622] | 1/8 | [0.000, 0.375] | [0.003, 0.527] |
| laya | 0.5047 | [0.361, 0.634] | 4/8 | [0.125, 0.875] | [0.157, 0.843] |
| qwen Qwen2.5-0.5B few-shot-only [nodebias] | 0.4969 | [0.409, 0.573] | 2/8 | [0.000, 0.625] | [0.032, 0.651] |
| qwen Qwen2.5-0.5B few-shot [nodebias] | 0.4828 | [0.398, 0.556] | 2/8 | [0.000, 0.625] | [0.032, 0.651] |
| nli ModernBERT-large-zeroshot-v2.0 zero-shot | 0.4422 | [0.309, 0.580] | 2/8 | [0.000, 0.625] | [0.032, 0.651] |
| qwen Qwen2.5-0.5B zero-shot | 0.4047 | [0.314, 0.497] | 1/8 | [0.000, 0.375] | [0.003, 0.527] |
| qwen Qwen2.5-0.5B zero-shot [nodebias] | 0.4047 | [0.309, 0.495] | 1/8 | [0.000, 0.375] | [0.003, 0.527] |

## 2. Paired tests (A − B, per-alarm weighted score)

| Family | A | B | Diff | 95% paired-bootstrap CI | p (exact sign-flip) | p Holm (within family) | W/T/L | Δ action acc |
|---|---|---|---|---|---|---|---|---|
| strands few-shot vs top backends | strands few-shot | qwen cascade 1.5B→3B τ=0.6 few-shot | +0.0656 | [-0.030, 0.169] | 0.2656 | 0.5859 | 4/1/3 | +0.250 |
| strands few-shot vs top backends | strands few-shot | jev zero-shot | +0.0672 | [-0.050, 0.217] | 0.5000 | 0.5859 | 4/0/4 | +0.250 |
| strands few-shot vs top backends | strands few-shot | strands zero-shot | +0.0922 | [0.017, 0.159] | 0.0625 | 0.3750 | 5/2/1 | +0.125 |
| strands few-shot vs top backends | strands few-shot | qwen best council(Qwen2.5-0.5B+Qwen2.5-3B) few-shot [selected in-sample] | +0.1000 | [0.003, 0.197] | 0.1172 | 0.5859 | 6/0/2 | +0.250 |
| strands few-shot vs top backends | strands few-shot | qwen Qwen2.5-3B few-shot | +0.1062 | [-0.000, 0.222] | 0.1172 | 0.5859 | 6/0/2 | +0.250 |
| strands few-shot vs top backends | strands few-shot | kev few-shot-only | +0.1094 | [0.005, 0.263] | 0.1719 | 0.5859 | 5/1/2 | +0.250 |
| strands few-shot vs top backends | strands few-shot | qwen Qwen2.5-1.5B few-shot-only | +0.1500 | [0.073, 0.244] | 0.0156 | 0.1719 | 7/1/0 | +0.375 |
| strands few-shot vs top backends | strands few-shot | kev zero-shot | +0.1937 | [0.108, 0.275] | 0.0156 | 0.1719 | 7/0/1 | +0.625 |
| strands few-shot vs top backends | strands few-shot | qwen Qwen2.5-1.5B zero-shot | +0.2047 | [0.119, 0.281] | 0.0156 | 0.1719 | 7/1/0 | +0.500 |
| strands few-shot vs top backends | strands few-shot | qwen Qwen2.5-1.5B few-shot-only [nodebias] | +0.2062 | [0.112, 0.302] | 0.0156 | 0.1719 | 7/1/0 | +0.500 |
| strands few-shot vs top backends | strands few-shot | qwen Qwen2.5-1.5B few-shot | +0.2078 | [0.095, 0.312] | 0.0312 | 0.2188 | 6/1/1 | +0.625 |
| jev vs best qwen single | jev zero-shot | qwen Qwen2.5-3B few-shot | +0.0391 | [-0.148, 0.208] | 0.7188 | 0.7188 | 4/1/3 | +0.000 |
| cascade vs jev | qwen cascade 1.5B→3B τ=0.6 few-shot | jev zero-shot | +0.0016 | [-0.158, 0.177] | 1.0000 | 1.0000 | 3/2/3 | +0.000 |
| debias4 vs nodebias | qwen Qwen2.5-0.5B zero-shot | qwen Qwen2.5-0.5B zero-shot [nodebias] | +0.0000 | [-0.100, 0.100] | 1.0000 | 1.0000 | 4/0/4 | +0.000 |
| debias4 vs nodebias | qwen Qwen2.5-0.5B few-shot | qwen Qwen2.5-0.5B few-shot [nodebias] | +0.0250 | [-0.050, 0.094] | 0.6250 | 1.0000 | 4/2/2 | -0.125 |
| debias4 vs nodebias | qwen Qwen2.5-0.5B few-shot-only | qwen Qwen2.5-0.5B few-shot-only [nodebias] | +0.1500 | [0.037, 0.250] | 0.0781 | 0.4688 | 6/1/1 | +0.250 |
| debias4 vs nodebias | qwen Qwen2.5-1.5B zero-shot | qwen Qwen2.5-1.5B zero-shot [nodebias] | +0.0688 | [-0.031, 0.188] | 0.3750 | 1.0000 | 4/1/3 | +0.125 |
| debias4 vs nodebias | qwen Qwen2.5-1.5B few-shot | qwen Qwen2.5-1.5B few-shot [nodebias] | +0.0375 | [0.000, 0.094] | 0.5000 | 1.0000 | 2/6/0 | +0.000 |
| debias4 vs nodebias | qwen Qwen2.5-1.5B few-shot-only | qwen Qwen2.5-1.5B few-shot-only [nodebias] | +0.0563 | [0.019, 0.113] | 0.2500 | 1.0000 | 3/5/0 | +0.125 |

**Pooled debias4 − nodebias ablation** (0.5B and 1.5B × 3 variants = 48 paired alarm differences): mean diff +0.0563, alarm-cluster bootstrap 95% CI [0.028, 0.090], W/T/L 23/15/10; exact sign-flip p = 0.0059 treating the 48 as independent, p = 0.0156 clustered by alarm (8 alarm-mean differences). The 48-pair test treats every (model, variant, alarm) difference as independent; the 6 differences on one alarm share that alarm, so the alarm-clustered test (mean diff per alarm, 256 sign patterns) is the conservative one.

## 3. Honest cascades: leave-one-alarm-out τ selection

τ ∈ {0.30, 0.35, …, 0.90}; for each held-out alarm τ is chosen on the other 7 (max mean score, ties → smaller τ) and applied to the held-out alarm. Optimistic = best τ chosen on all 8 alarms. Tag debias4; small = fewer parameters.

| Pair | Variant | Small alone | Big alone | Optimistic τ | Optimistic score | LOO score | Optimism gap | LOO τ per alarm |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B→Qwen2.5-3B | few-shot | 0.6500 | 0.7516 | 0.60 (5/8 deferred) | 0.7922 | 0.7922 | +0.0000 | 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60 |
| Qwen2.5-0.5B→Qwen2.5-3B | few-shot | 0.5078 | 0.7516 | 0.50 (8/8 deferred) | 0.7516 | 0.7516 | +0.0000 | 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50 |
| Qwen3-Reranker-0.6B→Qwen2.5-1.5B | few-shot-only | 0.6375 | 0.7078 | 0.90 (7/8 deferred) | 0.7203 | 0.6750 | +0.0453 | 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.60 |
| Qwen2.5-0.5B→Qwen2.5-1.5B | few-shot-only | 0.6469 | 0.7078 | 0.50 (8/8 deferred) | 0.7078 | 0.6203 | +0.0875 | 0.50, 0.35, 0.50, 0.50, 0.45, 0.45, 0.50, 0.45 |
| Qwen2.5-0.5B→Qwen3-Reranker-0.6B | few-shot-only | 0.6469 | 0.6375 | 0.35 (1/8 deferred) | 0.6969 | 0.6188 | +0.0781 | 0.45, 0.35, 0.35, 0.30, 0.35, 0.35, 0.35, 0.35 |
| Qwen2.5-0.5B→Qwen2.5-1.5B | zero-shot | 0.4047 | 0.6531 | 0.45 (8/8 deferred) | 0.6531 | 0.6063 | +0.0469 | 0.45, 0.45, 0.45, 0.40, 0.45, 0.45, 0.45, 0.45 |
| Qwen2.5-1.5B→Qwen2.5-3B | zero-shot | 0.6531 | 0.6000 | 0.30 (0/8 deferred) | 0.6531 | 0.6531 | +0.0000 | 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30 |
| Qwen3-Reranker-0.6B→Qwen2.5-1.5B | zero-shot | 0.5141 | 0.6531 | 0.55 (8/8 deferred) | 0.6531 | 0.6438 | +0.0094 | 0.55, 0.55, 0.50, 0.55, 0.55, 0.55, 0.55, 0.55 |
| Qwen2.5-0.5B→Qwen2.5-1.5B | few-shot | 0.5078 | 0.6500 | 0.50 (8/8 deferred) | 0.6500 | 0.6500 | +0.0000 | 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50 |
| Qwen3-Reranker-0.6B→Qwen2.5-3B | zero-shot | 0.5141 | 0.6000 | 0.50 (6/8 deferred) | 0.6094 | 0.5859 | +0.0234 | 0.50, 0.50, 0.55, 0.50, 0.50, 0.50, 0.50, 0.50 |
| Qwen2.5-0.5B→Qwen2.5-3B | zero-shot | 0.4047 | 0.6000 | 0.45 (8/8 deferred) | 0.6000 | 0.5797 | +0.0203 | 0.45, 0.45, 0.45, 0.40, 0.45, 0.45, 0.45, 0.45 |
| Qwen2.5-0.5B→Qwen3-Reranker-0.6B | zero-shot | 0.4047 | 0.5141 | 0.45 (8/8 deferred) | 0.5141 | 0.4984 | +0.0156 | 0.45, 0.45, 0.45, 0.40, 0.45, 0.45, 0.45, 0.45 |

**Joint selection of (pair, variant, τ)** over all 156 cascade candidates: optimistic `Qwen2.5-1.5B→Qwen2.5-3B few-shot τ=0.60` = 0.7922; leave-one-alarm-out = 0.7922 (gap +0.0000).

## 4. Honest councils: leave-one-alarm-out council selection

| Scope | Candidates | Optimistic pick | Optimistic score | LOO score | Optimism gap |
|---|---|---|---|---|---|
| zero-shot | 11 | council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B) zero-shot | 0.7266 | 0.7266 | +0.0000 |
| few-shot | 4 | council(Qwen2.5-0.5B+Qwen2.5-3B) few-shot | 0.7578 | 0.7172 | +0.0406 |
| few-shot-only | 4 | council(Qwen2.5-0.5B+Qwen2.5-1.5B) few-shot-only | 0.6813 | 0.6359 | +0.0453 |
| all variants | 19 | council(Qwen2.5-0.5B+Qwen2.5-3B) few-shot | 0.7578 | 0.6672 | +0.0906 |

## 5. What is and isn't significant with n=8

- strands few-shot is top on the mean (0.8578, CI [0.761, 0.947]). Of the 11 other backends with mean ≥ 0.65 it beats 5 at unadjusted p < 0.05 (qwen Qwen2.5-1.5B few-shot-only, kev zero-shot, qwen Qwen2.5-1.5B zero-shot, qwen Qwen2.5-1.5B few-shot-only [nodebias], qwen Qwen2.5-1.5B few-shot; all p ≥ 0.0156), and 0 after Holm correction across those 11 comparisons. It is NOT distinguishable from qwen cascade 1.5B→3B τ=0.6 few-shot (p=0.266), jev zero-shot (p=0.500), strands zero-shot (p=0.062), qwen best council(Qwen2.5-0.5B+Qwen2.5-3B) few-shot [selected in-sample] (p=0.117), qwen Qwen2.5-3B few-shot (p=0.117), kev few-shot-only (p=0.172). (strands few-shot-only is identical to few-shot on every alarm, so it is one data point, not a replication.)
- jev zero-shot (0.7906) vs the best single Qwen (qwen Qwen2.5-3B few-shot, 0.7516): diff +0.0391, CI [-0.148, 0.208], p = 0.719. Cascade 1.5B→3B τ=0.6 few-shot vs jev: diff +0.0016, CI [-0.158, 0.177], p = 1.000. These three are statistically tied; no ordering among them is supported.
- The debias4-vs-nodebias ablation holds up only when pooled: no single debias4-vs-nodebias pair is significant (p 0.078–1.000), but over the 48 paired alarms the mean gain is +0.0563 (W/T/L 23/15/10), alarm-cluster CI [0.028, 0.090], p = 0.0156 clustered by alarm (0.0059 if the 48 are wrongly treated as independent). It is a small effect (~0.06) on 0.5B/1.5B only.
- Selecting on the test alarms inflates scores: for τ alone the in-sample best beats LOO by +0.0000 to +0.0875 (mean +0.0272) across 12 pairs; the headline Qwen2.5-1.5B→Qwen2.5-3B few-shot cascade (0.7922) keeps the same score under LOO because every fold picks the same τ. Choosing pair+variant+τ jointly: 0.7922 in-sample vs 0.7922 LOO. Choosing a council across variants: 0.7578 vs 0.6672 LOO.
- Resolution: with 8 alarms the minimum attainable p is 0.0078; the smallest observed is 0.0156. Mean-score CIs are 0.16–0.38 wide; the largest non-significant difference here is +0.1500 and the smallest significant one 0.1500, so a gap of ~0.15 is the threshold zone, not a safe margin. Action accuracy moves in 1/8 steps; even 8/8 has an exact 95% CI of [0.631, 1.000] (the bootstrap CI [1, 1] is degenerate), so even a perfect 8/8 cannot rule out a true action accuracy as low as ~63%.
