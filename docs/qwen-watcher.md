# Qwen / Open-LLM Decision Backend for the Watcher

### Any instruction-tuned LLM as a typed decision model, with no text generation

| Provider | Description |
|---|---|
| `qwen` | Any HF instruct LLM (default `Qwen/Qwen2.5-1.5B-Instruct`) scored via option-letter log-probs, 4-way permutation debiasing |
| `qwen-fewshot` | `qwen` with retrieved training examples added to the state (same `FewShotBackend` wrapper as `strands-fewshot`) |
| `qwen-calibrated` | `qwen` with contextual calibration against a content-free alarm state |
| `qwen-cascade` | `CascadeBackend`: Qwen2.5-1.5B answers first; if its action confidence is below τ = 0.6, the alarm is re-scored by Qwen2.5-3B. The big model is loaded only when needed. Env: `QWEN_CASCADE_SMALL`, `QWEN_CASCADE_BIG`, `QWEN_CASCADE_TAU` |
| `qwen-council` | Ensemble of Qwen2.5 0.5B / 1.5B / 3B, averaging their probability distributions |
| `qwen-reranker` | `Qwen/Qwen3-Reranker-0.6B`, pointwise option scoring (no position bias) |
| `nli` | `MoritzLaurer/ModernBERT-large-zeroshot-v2.0` zero-shot NLI: each option becomes a hypothesis scored by entailment against the alarm state (396M, CPU-friendly, 8k context) |
| `hf:<model-id>` | Same backend as `qwen`, with any Hugging Face causal LM (e.g. `Qwen/Qwen3-4B-Instruct-2507`, `ibm-granite/granite-4.0-micro`) |

Code: `src/jev/qwen_backend.py` (`QwenDecisionBackend`, `CouncilBackend`, `RerankerDecisionBackend`) and `src/jev/nli_backend.py` (`NLIDecisionBackend`), registered in `src/jev/factory.py`. Evaluation: `src/evaluation/qwen_eval.py`, `qwen_analysis.py`, `qwen_bench_cache.py`.

---

## Motivation

The Strands and Kev backends show that a small open model can triage alarms well, but each needs its own decision-model checkpoint and serving stack. This backend asks a narrower question: **can any off-the-shelf instruct LLM be turned into a typed decision model without generating text?**

- **No generation, no parsing.** Each triage question is rendered as a lettered option list. The backend reads the next-token log-probabilities of the valid answer tokens and normalises over those tokens only. Nothing is decoded, so there are no parse failures and no malformed JSON.
- **Full distributions, not just a label.** Every question returns a probability distribution over its options. That is what the Watcher's escalation gate needs: it auto-resolves when action confidence is at least τ and otherwise wakes the Investigator.
- **Model-agnostic.** Swap the model with `QWEN_MODEL=...` or `--provider hf:<model-id>`. The state engineering (equipment profiles, decision rules, history) is reused from the Strands backend, so results are directly comparable.
- **Runs locally.** CUDA, Apple Silicon (MPS) or CPU, picked automatically or set with `QWEN_DEVICE`.

---

## Open-source models and licenses

Every model is open-weight and ungated on Hugging Face: no API key, no vendor lock-in, $0 per alarm, and it runs locally on CUDA, MPS or CPU. Licenses were checked on Hugging Face on 2026-11-22.

| Model | Params | License | Role |
|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | 0.5B | Apache-2.0 | `qwen`, council |
| Qwen/Qwen2.5-1.5B-Instruct | 1.5B | Apache-2.0 | `qwen` default, cascade |
| Qwen/Qwen2.5-3B-Instruct | 3.1B | Qwen Research (non-commercial) | `qwen`, cascade |
| Qwen/Qwen3-Reranker-0.6B | 0.6B | Apache-2.0 | `qwen-reranker` |
| MoritzLaurer/ModernBERT-large-zeroshot-v2.0 | 0.4B | Apache-2.0 | `nli` |
| Qwen/Qwen3-4B-Instruct-2507 | 4.0B | Apache-2.0 | `hf:` (not yet evaluated) |
| ibm-granite/granite-4.0-micro | 3.4B | Apache-2.0 | `hf:` (not yet evaluated) |
| microsoft/Phi-4-mini-instruct | 3.8B | MIT | `hf:` (not yet evaluated) |

The best cascade uses Qwen2.5-3B, which is research-only. For a fully permissive stack, swap it for Qwen3-4B-Instruct-2507 or Granite-4.0-micro with `hf:<model-id>`; no code changes are needed.

---

## How It Works

```mermaid
flowchart LR
    A["Alarm state<br/>(Strands state engineering)"] --> B["Shared prefix<br/>system prompt + ALARM STATE<br/>KV cache computed once"]
    B --> C["Batched question suffixes<br/>6 questions x K permutations<br/>one forward pass"]
    C --> D["Option-letter / digit<br/>next-token log-probs"]
    D --> E["Debias: average over permutations<br/>in label space<br/>(optional) contextual calibration"]
    E --> F["Per-question probability<br/>distribution"]
    F --> G{"Escalation gate<br/>action conf >= τ ?"}
    G -- yes --> H["Watcher resolves"]
    G -- no --> I["Wake LLM Investigator"]
```

1. **Shared-prefix KV cache.** The alarm state is rendered once as the prompt prefix. Its KV cache is computed a single time and reused by every question, so each alarm costs one long forward pass plus N short ones.
2. **Batched suffixes.** All question blocks, across all permutations, are scored in **one batched forward pass** over the cached prefix.
3. **Option-letter log-probs.** Multiple-choice questions are shown as `A. ignore`, `B. keep watching`, and so on, followed by `Answer with a single letter (A, B, C, D).` Failure codes get descriptive labels (e.g. `FC005: excessive vibration`). The log-probs of the valid letters are normalised into a distribution.
4. **Permutation debiasing.** Small LLMs have a strong letter/position bias ("always A"). Each choice question is shown in up to K cyclic orders (`n_permutations`, default 4, capped at the number of options; shifts spread evenly). The probabilities are mapped back to labels and averaged, which cancels the bias without removing the real signal.
5. **Contextual calibration** (Zhao et al., 2021, *Calibrate Before Use*). With `calibrate=True`, every suffix is also scored against a content-free state: the alarm-specific block is replaced with `(no information available: N/A)`, while the decision rules and few-shot examples are kept, so the divided-out prior comes from the same prompt minus the evidence. Those null log-probs are subtracted before normalising, so the answer reflects evidence in the alarm rather than the model's default preference. This doubles the scoring work.
6. **Ratings use digits.** Urgency is an ordinal scale, so it is shown in natural order and scored from the leading digit token (`Answer with a single digit.`). It is not permuted.
7. **Yes/No as a two-order lettered question.** `covered_by_wo` and `same_root_cause` are shown as `A. Yes / B. No` *and* `A. No / B. Yes` (K = 2), then averaged. The answer is "yes" when P(yes) ≥ `yes_threshold` (default 0.5).

---

## Reranker Variant (`qwen-reranker`)

`RerankerDecisionBackend` uses a cross-encoder reranker (default `Qwen/Qwen3-Reranker-0.6B`). Each option is scored **pointwise** as an independent (query, document) pair: the query is the alarm state plus the question, and the document is the option. The score is `log P(yes) − log P(no)`, and a softmax across options gives the distribution. Options never appear side by side, so there is **no letter or position bias** to correct (`n_permutations` defaults to 1). The alarm state is still the shared prefix, so every question × option pair runs in one cached batch.

## Council & Cascade

- **Council** (`CouncilBackend`, `qwen-council`): a weighted average of the members' per-question distributions. Yes/No still uses the 0.5 threshold. `qwen_analysis.py` also builds every council of two or more models **post hoc** from the saved probabilities in `results/qwen_eval_results.json`, so it needs no extra inference.
- **Cascade** (`CascadeBackend`, `qwen-cascade`, plus post hoc in the analysis): a small model answers first. If its action confidence is below τ ∈ {0.4, 0.5, 0.6}, the alarm is re-scored by a bigger model, and latency is counted as small + big on the deferred alarms. The report records how many alarms were deferred.

---

## HPML Angle: Shared-Prefix KV Caching

For one alarm the Watcher scores 6 questions × their permutations, and every variant shares the same long alarm state. `qwen_bench_cache.py` compares naive scoring (a full forward pass of prefix + suffix per variant) with the backend's path (prefix encoded once, all suffixes in one batch over the cached prefix). The measurement is on `ALR-CH6-001`, `v2-fewshot`, K = 4, median of 3 repeats after warm-up.

From `results/qwen_cache_benchmark.json`:

| Model | Device | Variants/alarm | Prefix tokens | Mean suffix tokens | Naive | Prefix cache + batch | Speedup | Argmax agreement | Max abs log-prob diff |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | MPS | 17 | 1669 | 87 | 11.516s | 1.818s | **6.33x** | 1.0 | 0.0 |

The prefix is about 19x longer than the average suffix, so most of the naive cost is re-encoding the same alarm state 17 times. Both paths give the same argmax on every variant. The log-probs match to 4 decimal places.

---

## Usage

**Install** (torch + transformers; the `laya` / `tsfm` dependency groups already include them):

```bash
uv pip install torch transformers        # or: uv sync --group laya
```

**Run triage**

```bash
uv run watcher-agent --provider qwen            "Triage alarm ALR-CH6-001"
uv run watcher-agent --provider qwen-fewshot    "Triage alarm ALR-CH6-001"
uv run watcher-agent --provider qwen-calibrated "Triage alarm ALR-CH6-001"
uv run watcher-agent --provider qwen-council    "Triage alarm ALR-CH6-001"
uv run watcher-agent --provider qwen-reranker   "Triage alarm ALR-CH6-001"
uv run watcher-agent --provider hf:Qwen/Qwen2.5-3B-Instruct "Triage alarm ALR-CH6-001"

QWEN_MODEL=Qwen/Qwen2.5-0.5B-Instruct uv run watcher-agent --provider qwen "Triage alarm ALR-CH6-001"
```

**Environment variables**

| Variable | Default |
|---|---|
| `QWEN_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` |
| `QWEN_DEVICE` | auto (`cuda` → `mps` → `cpu`); bfloat16 on GPU/MPS, float32 on CPU |

**Evaluate.** This uses the same 8 alarms, ground truths, state engineering, question wording and weights as the Strands v2 / Kev evals. Results merge into `results/qwen_eval_results.json`, keyed by `<model>|<variant>|<tag>`, with variants `v2-zeroshot`, `v2-fewshot` and `v2-fewshot-only`.

```bash
uv run python src/evaluation/qwen_eval.py --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct
uv run python src/evaluation/qwen_eval.py --models Qwen/Qwen2.5-0.5B-Instruct --perms 1 --tag nodebias        # no debiasing
uv run python src/evaluation/qwen_eval.py --models Qwen/Qwen2.5-0.5B-Instruct --calibrate --tag debias4-calib  # + calibration
```

Other flags: `--variants`, `--device`.

**Analyse and benchmark**

```bash
uv run python src/evaluation/qwen_analysis.py      # councils, cascades, ECE/Brier, escalation -> results/qwen_analysis.json + qwen_report.md
uv run python src/evaluation/qwen_bench_cache.py --models Qwen/Qwen2.5-0.5B-Instruct --repeats 3
uv run pytest src/jev/tests/test_qwen_backend.py -v   # stub scorer, no model download
```

---

## Results

Same 8 real triage alarms, ground truths, prompts and scoring weights as the Strands v2 / Kev evals (`results/strands_v2_results.json`, `results/kev_all_variants_results.json`). For reference: strands few-shot 0.858, strands zero-shot 0.766, kev few-shot-only 0.748, laya 0.505. Full auto-generated table with calibration and escalation-gate columns: [`results/qwen_report.md`](../results/qwen_report.md).

### Best configuration per model / ensemble

| Model | Best variant | Avg Score | Actions | ECE | Latency/alarm (M-series MPS) |
|---|---|---|---|---|---|
| `council(Qwen2.5-0.5B+Qwen2.5-3B)` | v2-fewshot | **0.758** | 6/8 | 0.179 | 48.96s |
| `council(Qwen2.5-1.5B+Qwen2.5-3B)` | v2-fewshot | **0.753** | 6/8 | 0.091 | 52.21s |
| `Qwen2.5-3B-Instruct` (3.086B) | v2-fewshot | **0.752** | 6/8 | 0.106 | 47.31s |
| `council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)` | v2-zeroshot | **0.727** | 7/8 | 0.142 | 11.10s |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen2.5-3B)` | v2-fewshot | **0.725** | 6/8 | 0.184 | 53.85s |
| `Qwen2.5-1.5B-Instruct` (1.544B) | v2-fewshot-only | **0.708** | 5/8 | 0.250 | 3.95s |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B)` | v2-fewshot-only | **0.681** | 4/8 | 0.147 | 5.27s |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)` | v2-zeroshot | **0.652** | 5/8 | 0.107 | 15.42s |
| `council(Qwen2.5-1.5B+Qwen3-Reranker-0.6B)` | v2-fewshot-only | **0.650** | 6/8 | 0.205 | 7.65s |
| `Qwen2.5-0.5B-Instruct` (0.494B) | v2-fewshot-only | **0.647** | 4/8 | 0.177 | 1.31s |
| `council(Qwen2.5-0.5B+Qwen3-Reranker-0.6B)` | v2-fewshot-only | **0.647** | 5/8 | 0.060 | 5.00s |
| `council(Qwen2.5-1.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B)` | v2-zeroshot | **0.639** | 4/8 | 0.065 | 13.90s |
| `Qwen3-Reranker-0.6B` (0.596B) | v2-fewshot-only | **0.637** | 5/8 | 0.272 | 3.69s |
| `council(Qwen2.5-3B+Qwen3-Reranker-0.6B)` | v2-zeroshot | **0.628** | 4/8 | 0.088 | 9.58s |
| `council(Qwen2.5-0.5B+Qwen2.5-1.5B+Qwen3-Reranker-0.6B)` | v2-fewshot-only | **0.623** | 5/8 | 0.116 | 8.96s |
| `ModernBERT-large-zeroshot-v2.0` (0.396B) | v2-zeroshot | **0.442** | 2/8 | 0.125 | 26.55s |

Latencies were measured on a 16 GB M-series Mac with ~19 GB of swap in use by other workloads, so the 3B few-shot runs are swap-bound (3B zero-shot: 7.8 s/alarm). Treat them as upper bounds.

### Cascades (small model defers low-confidence alarms to a bigger one)

| Cascade | Score | Actions | Deferred to big | Latency/alarm |
|---|---|---|---|---|
| `cascade(Qwen2.5-1.5B→Qwen2.5-3B,τ=0.6)|v2-fewshot|debias4` | 0.792 | 6/8 | 5/8 | 19.9s |
| `cascade(Qwen2.5-0.5B→Qwen2.5-3B,τ=0.5)|v2-fewshot|debias4` | 0.752 | 6/8 | 8/8 | 49.0s |
| `cascade(Qwen2.5-0.5B→Qwen2.5-3B,τ=0.6)|v2-fewshot|debias4` | 0.752 | 6/8 | 8/8 | 49.0s |
| `cascade(Qwen2.5-1.5B→Qwen2.5-3B,τ=0.5)|v2-fewshot|debias4` | 0.720 | 4/8 | 3/8 | 17.4s |
| `cascade(Qwen2.5-0.5B→Qwen2.5-1.5B,τ=0.5)|v2-fewshot-only|debias4` | 0.708 | 5/8 | 8/8 | 5.3s |
| `cascade(Qwen2.5-0.5B→Qwen2.5-1.5B,τ=0.6)|v2-fewshot-only|debias4` | 0.708 | 5/8 | 8/8 | 5.3s |

The **1.5B→3B cascade at τ=0.6 scores 0.792**, the highest of the Qwen configurations here, and keeps that score under leave-one-out threshold selection (see *Statistical significance*). Pros: the 3B model runs only on uncertain alarms. Cons: deferred alarms pay for both models, and the gain over 3B alone (0.752) is within the noise at n = 8. It is better than either model alone: the 1.5B model resolves its confident alarms, and on the alarms it is unsure about, the 3B model is more often right.

### Ablations: permutation debiasing and contextual calibration

| Config | Score | Actions | ECE ↓ | Brier ↓ |
|---|---|---|---|---|
| `Qwen2.5-0.5B` v2-zeroshot — no debias | 0.405 | 1/8 | 0.288 | 0.765 |
| `Qwen2.5-0.5B` v2-zeroshot — debias ×4 | 0.405 | 1/8 | 0.129 | 0.676 |
| `Qwen2.5-0.5B` v2-zeroshot — debias ×4 + calib | 0.588 | 4/8 | 0.109 | 0.618 |
| `Qwen2.5-0.5B` v2-fewshot — no debias | 0.464 | 2/8 | 0.214 | 0.688 |
| `Qwen2.5-0.5B` v2-fewshot — debias ×4 | 0.508 | 1/8 | 0.139 | 0.619 |
| `Qwen2.5-0.5B` v2-fewshot — debias ×4 + calib | 0.408 | 2/8 | 0.103 | 0.657 |
| `Qwen2.5-0.5B` v2-fewshot-only — no debias | 0.497 | 2/8 | 0.293 | 0.727 |
| `Qwen2.5-0.5B` v2-fewshot-only — debias ×4 | 0.647 | 4/8 | 0.177 | 0.565 |
| `Qwen2.5-0.5B` v2-fewshot-only — debias ×4 + calib | 0.491 | 5/8 | 0.078 | 0.650 |
| `Qwen2.5-1.5B` v2-zeroshot — no debias | 0.584 | 3/8 | 0.248 | 0.660 |
| `Qwen2.5-1.5B` v2-zeroshot — debias ×4 | 0.653 | 4/8 | 0.154 | 0.671 |
| `Qwen2.5-1.5B` v2-zeroshot — debias ×4 + calib | 0.520 | 2/8 | 0.158 | 0.634 |
| `Qwen2.5-1.5B` v2-fewshot — no debias | 0.613 | 3/8 | 0.295 | 0.638 |
| `Qwen2.5-1.5B` v2-fewshot — debias ×4 | 0.650 | 3/8 | 0.252 | 0.651 |
| `Qwen2.5-1.5B` v2-fewshot-only — no debias | 0.652 | 4/8 | 0.297 | 0.630 |
| `Qwen2.5-1.5B` v2-fewshot-only — debias ×4 | 0.708 | 5/8 | 0.250 | 0.599 |

- **Debiasing** helps at both sizes, in score and in calibration: 1.5B zero-shot goes from 0.584 to 0.653, 1.5B few-shot-only from 0.652 to 0.708, and 0.5B few-shot-only from 0.497 to 0.647.
- **Contextual calibration** gives mixed results. It helps 0.5B zero-shot, where the prior bias is the dominant error, and hurts on longer few-shot prompts and on 1.5B. It stays off by default.

### Shared-prefix KV cache benchmark

| Model | Device | Variants/alarm | Prefix tokens | Naive | Prefix cache + batch | Speedup | Argmax agreement |
|---|---|---|---|---|---|---|---|
| `Qwen2.5-0.5B-Instruct` | mps | 17 | 1669 | 11.516s | 1.818s | **6.33×** | 100% |

## Statistical significance (n = 8)

`src/evaluation/significance.py` (stdlib only, under 1 s) puts every backend's numbers in context. It reports 95% bootstrap CIs over the 8 alarms and exact paired sign-flip tests. It also re-selects the cascade threshold and council with leave-one-alarm-out (LOO), so they are no longer tuned on the test alarms. Full tables are in [`results/significance.md`](../results/significance.md).

| Backend | Mean score | 95% CI |
|---|---|---|
| strands few-shot | 0.858 | [0.761, 0.947] |
| qwen cascade 1.5B→3B (τ=0.6), few-shot | 0.792 | [0.666, 0.911] |
| jev zero-shot | 0.791 | [0.645, 0.930] |
| qwen Qwen2.5-3B, few-shot | 0.752 | [0.631, 0.870] |
| kev few-shot-only | 0.748 | [0.528, 0.906] |

- **No ranking among the top backends is significant.** Strands few-shot vs Jev: +0.067, p = 0.50. Cascade vs Jev: +0.002, p = 1.0. Jev vs Qwen 3B: +0.039, p = 0.72. None of the strands-vs-others comparisons survive Holm correction.
- **Debiasing is the one effect that holds up.** No single debias-vs-no-debias pair is significant on its own. Pooled over all 6 ablation pairs, though, it adds **+0.056 (95% CI [0.028, 0.090], p = 0.016**, grouped by alarm).
- **The 1.5B→3B cascade score holds under leave-one-out selection.** LOO selection of τ (and even of pair + variant + τ together) still gives 0.792. Every fold picks the same τ.
- **Council selection does not survive.** The best council (0.758) drops to **0.667** under LOO, so it should be treated as in-sample.
- **Resolution limit:** with 8 alarms the smallest attainable p is 0.0078, and gaps of about 0.15 are the threshold zone. Even 8/8 actions has an exact 95% CI of [0.63, 1.00]. A larger alarm set is the most valuable next step.

## Limitations

- **8 alarms only.** Every score, ECE and escalation figure comes from 8 alarms (48 decisions). A single alarm can move the average score by up to 0.125, and AUROC values such as 1.00 on zero-shot rest on one correct action.
- **MPS latency.** All numbers were measured on a memory-constrained 16 GB Apple Silicon Mac (MPS), from about 1.3 s/alarm (0.5B) to 4 s (1.5B) and 8 s (3B zero-shot); the 3B few-shot runs were swap-bound. That is far from the ~100 ms Strands reports on GPU. CUDA numbers have not been measured yet.
- **Yes/No threshold.** `covered_by_wo` and `same_root_cause` use a fixed P(yes) ≥ 0.5. The threshold has not been tuned per question or per model.
- **Not yet measured or incomplete:** Qwen3-4B-Instruct-2507, Granite-4.0-micro and Phi-4-mini are wired up (`hf:<model-id>`) but did not finish under memory pressure before the deadline. The same goes for 3B few-shot-only, NLI few-shot and the 1.5B calibrated few-shot variants. Councils and cascades are post-hoc only. Rerun `qwen_eval.py` on a GPU box to fill these in.
