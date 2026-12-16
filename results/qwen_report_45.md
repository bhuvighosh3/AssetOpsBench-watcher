# Qwen / open-LLM decision backend — results

Benchmark: the 45-alarm test set (few-shot examples come only from the separate 8-alarm few-shot pool), ground truths, prompts and weights as the Strands v2 / Kev evals. Yes/No threshold 0.5. Councils are post-hoc probability averages. Escalation assumes the Investigator resolves every escalated alarm correctly (upper bound). Latency mixes hardware (each run's `device` is in the eval JSON), so compare it within a model, not across.

| Config | Score | Actions | Latency/alarm | ECE ↓ | Brier ↓ | Conf. AUROC | Auto-resolved @ ≥75% acc | Cost/alarm |
|---|---|---|---|---|---|---|---|---|
| `council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-zeroshot|debias4` | 0.6244 | 24/45 | 3.64s | 0.108 | 0.585 | 0.51 | 4/45 (τ=0.45, acc 0.75) | $0.273 |
| `council(Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-fewshot|debias4` | 0.6231 | 22/45 | 2.28s | 0.145 | 0.597 | 0.68 | 5/45 (τ=0.55, acc 0.80) | $0.267 |
| `council(Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-zeroshot|debias4` | 0.6117 | 22/45 | 2.26s | 0.064 | 0.585 | 0.56 | 4/45 (τ=0.6, acc 0.75) | $0.273 |
| `Qwen2.5-3B-Instruct|v2-zeroshot|debias4` | 0.5989 | 25/45 | 0.59s | 0.336 | 0.733 | 0.25 | — | $0.300 |
| `council(Qwen2.5-1.5B+Qwen2.5-3B)|v2-fewshot|debias4` | 0.5981 | 21/45 | 0.93s | 0.136 | 0.624 | 0.64 | — | $0.300 |
| `council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-fewshot|debias4` | 0.5936 | 23/45 | 3.64s | 0.079 | 0.596 | 0.67 | 13/45 (τ=0.4, acc 0.77) | $0.213 |
| `council(Qwen2.5-0.5B+Qwen2.5-3B)|v2-zeroshot|debias4` | 0.5919 | 24/45 | 1.96s | 0.074 | 0.604 | 0.30 | 1/45 (τ=0.6, acc 1.00) | $0.293 |
| `Qwen2.5-3B-Instruct|v2-fewshot|debias4` | 0.5906 | 22/45 | 0.60s | 0.336 | 0.722 | 0.42 | — | $0.300 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen2.5-3B)|v2-fewshot|debias4` | 0.5881 | 22/45 | 2.29s | 0.128 | 0.601 | 0.65 | — | $0.300 |
| `council(Qwen2.5-1.5B+Qwen2.5-3B)|v2-zeroshot|debias4` | 0.5878 | 19/45 | 0.92s | 0.147 | 0.624 | 0.69 | — | $0.300 |
| `council(Qwen2.5-0.5B+Qwen2.5-3B)|v2-fewshot|debias4` | 0.5817 | 23/45 | 1.95s | 0.085 | 0.605 | 0.38 | 1/45 (τ=0.6, acc 1.00) | $0.293 |
| `Qwen2.5-3B-Instruct|v2-fewshot-only|debias4` | 0.5797 | 16/45 | 0.45s | 0.376 | 0.789 | 0.49 | — | $0.300 |
| `council(Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-contrastive|debias4` | 0.5778 | 18/45 | 3.42s | 0.116 | 0.611 | 0.65 | — | $0.300 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B)|v2-zeroshot|debias4` | 0.5750 | 25/45 | 1.71s | 0.130 | 0.682 | 0.64 | 20/45 (τ=0.4, acc 0.75) | $0.167 |
| `council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-fewshot-only|debias4` | 0.5739 | 17/45 | 2.56s | 0.061 | 0.618 | 0.26 | 1/45 (τ=0.5, acc 1.00) | $0.293 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen2.5-3B)|v2-fewshot-only|debias4` | 0.5728 | 16/45 | 1.80s | 0.103 | 0.606 | 0.43 | — | $0.300 |
| `council(Qwen2.5-0.5B+Qwen2.5-3B)|v2-contrastive|debias4` | 0.5719 | 21/45 | 2.68s | 0.105 | 0.604 | 0.34 | — | $0.300 |
| `council(Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-fewshot-only|debias4` | 0.5717 | 17/45 | 1.47s | 0.172 | 0.673 | 0.34 | 1/45 (τ=0.6, acc 1.00) | $0.293 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen2.5-3B)|v2-contrastive|debias4` | 0.5697 | 19/45 | 3.12s | 0.083 | 0.603 | 0.58 | — | $0.300 |
| `council(Qwen2.5-1.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-zeroshot|debias4` | 0.5692 | 23/45 | 2.60s | 0.090 | 0.600 | 0.64 | 13/45 (τ=0.5, acc 0.77) | $0.213 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-zeroshot|debias4` | 0.5689 | 25/45 | 3.97s | 0.056 | 0.595 | 0.69 | 4/45 (τ=0.5, acc 0.75) | $0.273 |
| `council(Qwen2.5-1.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-fewshot|debias4` | 0.5686 | 23/45 | 2.62s | 0.082 | 0.615 | 0.67 | 5/45 (τ=0.6, acc 0.80) | $0.267 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen2.5-3B)|v2-zeroshot|debias4` | 0.5683 | 18/45 | 2.29s | 0.140 | 0.598 | 0.75 | — | $0.300 |
| `council(Qwen2.5-1.5B+Qwen2.5-3B)|v2-fewshot-only|debias4` | 0.5672 | 16/45 | 0.72s | 0.233 | 0.675 | 0.53 | — | $0.300 |
| `council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-contrastive|debias4` | 0.5667 | 18/45 | 5.29s | 0.038 | 0.589 | 0.64 | — | $0.300 |
| `cascade(Qwen2.5-0.5B→Qwen2.5-3B,τ=0.5)|v2-zeroshot|debias4` | 0.5989 | 25/45 | 1.96s | 0.336 | 0.733 | 0.25 | — | $0.300 |
| `cascade(Qwen2.5-0.5B→Qwen2.5-3B,τ=0.6)|v2-zeroshot|debias4` | 0.5989 | 25/45 | 1.96s | 0.336 | 0.733 | 0.25 | — | $0.300 |
| `cascade(Qwen2.5-1.5B→Qwen2.5-3B,τ=0.6)|v2-zeroshot|debias4` | 0.5967 | 26/45 | 0.65s | 0.282 | 0.761 | 0.39 | — | $0.300 |
| `cascade(Qwen2.5-0.5B→Qwen2.5-3B,τ=0.4)|v2-zeroshot|debias4` | 0.5953 | 25/45 | 1.95s | 0.333 | 0.733 | 0.25 | — | $0.300 |
| `cascade(Qwen3-Reranker-0.6B→Qwen2.5-3B,τ=0.6)|v2-zeroshot|debias4` | 0.5939 | 27/45 | 2.18s | 0.317 | 0.733 | 0.36 | — | $0.300 |
| `cascade(Qwen2.5-0.5B→Qwen2.5-3B,τ=0.5)|v2-fewshot|debias4` | 0.5906 | 22/45 | 1.95s | 0.336 | 0.722 | 0.42 | — | $0.300 |
| `cascade(Qwen2.5-0.5B→Qwen2.5-3B,τ=0.6)|v2-fewshot|debias4` | 0.5906 | 22/45 | 1.95s | 0.336 | 0.722 | 0.42 | — | $0.300 |
| `cascade(Qwen2.5-1.5B→Qwen2.5-3B,τ=0.6)|v2-fewshot-only|debias4` | 0.5797 | 16/45 | 0.72s | 0.376 | 0.789 | 0.49 | — | $0.300 |
