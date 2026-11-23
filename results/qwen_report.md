# Qwen / open-LLM decision backend — results

Benchmark: same 8 real triage alarms, ground truths, prompts and weights as the Strands v2 / Kev evals. Yes/No threshold 0.5. Councils are post-hoc probability averages. Escalation assumes the Investigator resolves every escalated alarm correctly (upper bound).

| Config | Score | Actions | Latency/alarm | ECE ↓ | Brier ↓ | Conf. AUROC | Auto-resolved @ ≥75% acc | Cost/alarm |
|---|---|---|---|---|---|---|---|---|
| `council(Qwen2.5-0.5B+Qwen2.5-3B)|v2-fewshot|debias4` | 0.7578 | 6/8 | 48.96s | 0.179 | 0.403 | 0.83 | 8/8 (τ=0.25, acc 0.75) | $0.000 |
| `council(Qwen2.5-1.5B+Qwen2.5-3B)|v2-fewshot|debias4` | 0.7531 | 6/8 | 52.21s | 0.091 | 0.426 | 0.67 | 8/8 (τ=0.25, acc 0.75) | $0.000 |
| `Qwen2.5-3B-Instruct|v2-fewshot|debias4` | 0.7516 | 6/8 | 47.31s | 0.106 | 0.362 | 0.92 | 8/8 (τ=0.25, acc 0.75) | $0.000 |
| `council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-zeroshot|debias4` | 0.7266 | 7/8 | 11.10s | 0.142 | 0.515 | 0.14 | 8/8 (τ=0.25, acc 0.88) | $0.000 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen2.5-3B)|v2-fewshot|debias4` | 0.7250 | 6/8 | 53.85s | 0.184 | 0.430 | 0.67 | 8/8 (τ=0.25, acc 0.75) | $0.000 |
| `Qwen2.5-1.5B-Instruct|v2-fewshot-only|debias4` | 0.7078 | 5/8 | 3.95s | 0.250 | 0.599 | 0.80 | 5/8 (τ=0.55, acc 0.80) | $0.112 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B)|v2-fewshot-only|debias4` | 0.6813 | 4/8 | 5.27s | 0.147 | 0.495 | 0.94 | 4/8 (τ=0.45, acc 0.75) | $0.150 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B)|v2-fewshot-only|nodebias` | 0.6813 | 4/8 | 3.42s | 0.053 | 0.515 | 0.88 | 3/8 (τ=0.6, acc 1.00) | $0.188 |
| `Qwen2.5-1.5B-Instruct|v2-zeroshot|debias4` | 0.6531 | 4/8 | 4.32s | 0.154 | 0.671 | 0.50 | — | $0.300 |
| `Qwen2.5-1.5B-Instruct|v2-fewshot-only|nodebias` | 0.6516 | 4/8 | 2.69s | 0.297 | 0.630 | 0.91 | — | $0.300 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-zeroshot|debias4` | 0.6516 | 5/8 | 15.42s | 0.107 | 0.511 | 0.53 | — | $0.300 |
| `Qwen2.5-1.5B-Instruct|v2-fewshot|debias4` | 0.6500 | 3/8 | 4.89s | 0.252 | 0.651 | 0.67 | 2/8 (τ=0.7, acc 1.00) | $0.225 |
| `council(Qwen2.5-1.5B+Qwen3-Reranker-0.6B)|v2-fewshot-only|debias4` | 0.6500 | 6/8 | 7.65s | 0.205 | 0.538 | 1.00 | 8/8 (τ=0.25, acc 0.75) | $0.000 |
| `Qwen2.5-0.5B-Instruct|v2-fewshot-only|debias4` | 0.6469 | 4/8 | 1.31s | 0.177 | 0.565 | 0.81 | 4/8 (τ=0.45, acc 0.75) | $0.150 |
| `council(Qwen2.5-0.5B+Qwen3-Reranker-0.6B)|v2-fewshot-only|debias4` | 0.6469 | 5/8 | 5.00s | 0.060 | 0.508 | 0.87 | 6/8 (τ=0.45, acc 0.83) | $0.075 |
| `council(Qwen2.5-1.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-zeroshot|debias4` | 0.6391 | 4/8 | 13.90s | 0.065 | 0.514 | 0.31 | 1/8 (τ=0.45, acc 1.00) | $0.263 |
| `Qwen3-Reranker-0.6B|v2-fewshot-only|debias4` | 0.6375 | 5/8 | 3.69s | 0.272 | 0.637 | 0.87 | 6/8 (τ=0.5, acc 0.83) | $0.075 |
| `council(Qwen2.5-3B+Qwen3-Reranker-0.6B)|v2-zeroshot|debias4` | 0.6281 | 4/8 | 9.58s | 0.088 | 0.524 | 0.50 | 1/8 (τ=0.5, acc 1.00) | $0.263 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen3-Reranker-0.6B)|v2-fewshot-only|debias4` | 0.6234 | 5/8 | 8.96s | 0.116 | 0.485 | 0.87 | 5/8 (τ=0.45, acc 0.80) | $0.112 |
| `council(Qwen2.5-1.5B+Qwen2.5-3B)|v2-zeroshot|debias4` | 0.6203 | 4/8 | 12.09s | 0.097 | 0.563 | 0.75 | 3/8 (τ=0.5, acc 1.00) | $0.188 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen2.5-3B)|v2-zeroshot|debias4` | 0.6203 | 4/8 | 13.60s | 0.076 | 0.535 | 0.75 | 3/8 (τ=0.4, acc 1.00) | $0.188 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B)|v2-zeroshot|debias4` | 0.6156 | 4/8 | 5.84s | 0.180 | 0.587 | 0.75 | 3/8 (τ=0.4, acc 1.00) | $0.188 |
| `Qwen2.5-1.5B-Instruct|v2-fewshot|nodebias` | 0.6125 | 3/8 | 3.58s | 0.295 | 0.638 | 0.87 | 2/8 (τ=0.75, acc 1.00) | $0.225 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B)|v2-fewshot|nodebias` | 0.6125 | 3/8 | 4.59s | 0.125 | 0.530 | 0.87 | 2/8 (τ=0.55, acc 1.00) | $0.225 |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B)|v2-zeroshot|nodebias` | 0.6031 | 3/8 | 3.34s | 0.192 | 0.557 | 0.93 | 4/8 (τ=0.45, acc 0.75) | $0.150 |
| `cascade(Qwen2.5-1.5B→Qwen2.5-3B,τ=0.6)|v2-fewshot|debias4` | 0.7922 | 6/8 | 19.88s | 0.098 | 0.382 | 1.00 | 8/8 (τ=0.25, acc 0.75) | $0.000 |
| `cascade(Qwen2.5-0.5B→Qwen2.5-3B,τ=0.5)|v2-fewshot|debias4` | 0.7516 | 6/8 | 48.96s | 0.106 | 0.362 | 0.92 | 8/8 (τ=0.25, acc 0.75) | $0.000 |
| `cascade(Qwen2.5-0.5B→Qwen2.5-3B,τ=0.6)|v2-fewshot|debias4` | 0.7516 | 6/8 | 48.96s | 0.106 | 0.362 | 0.92 | 8/8 (τ=0.25, acc 0.75) | $0.000 |
| `cascade(Qwen2.5-1.5B→Qwen2.5-3B,τ=0.5)|v2-fewshot|debias4` | 0.7203 | 4/8 | 17.41s | 0.196 | 0.536 | 1.00 | 5/8 (τ=0.7, acc 0.80) | $0.112 |
| `cascade(Qwen2.5-0.5B→Qwen2.5-1.5B,τ=0.5)|v2-fewshot-only|debias4` | 0.7078 | 5/8 | 5.27s | 0.250 | 0.599 | 0.80 | 5/8 (τ=0.55, acc 0.80) | $0.112 |
| `cascade(Qwen2.5-0.5B→Qwen2.5-1.5B,τ=0.6)|v2-fewshot-only|debias4` | 0.7078 | 5/8 | 5.27s | 0.250 | 0.599 | 0.80 | 5/8 (τ=0.55, acc 0.80) | $0.112 |
| `cascade(Qwen3-Reranker-0.6B→Qwen2.5-1.5B,τ=0.6)|v2-fewshot-only|debias4` | 0.6922 | 6/8 | 5.23s | 0.249 | 0.674 | 0.67 | 8/8 (τ=0.25, acc 0.75) | $0.000 |
| `cascade(Qwen3-Reranker-0.6B→Qwen2.5-1.5B,τ=0.5)|v2-fewshot-only|debias4` | 0.6875 | 6/8 | 4.72s | 0.278 | 0.675 | 0.75 | 8/8 (τ=0.25, acc 0.75) | $0.000 |
