# Qwen / Open-LLM Decision Backend for the Watcher

### Any instruction-tuned LLM as a typed decision model, with no text generation

| Provider | Description |
|---|---|
| `qwen` | Any HF instruct LLM (default `Qwen/Qwen2.5-1.5B-Instruct`) scored via option-letter log-probs, 4-way permutation debiasing |
| `qwen-fewshot` | `qwen` with retrieved training examples added to the state (same `FewShotBackend` wrapper as `strands-fewshot`) |
| `qwen-calibrated` | `qwen` with contextual calibration against a content-free alarm state |
| `qwen-council` | Ensemble of Qwen2.5 0.5B / 1.5B / 3B, averaging their probability distributions |
| `qwen-reranker` | `Qwen/Qwen3-Reranker-0.6B`, pointwise option scoring (no position bias) |
| `hf:<model-id>` | Same backend as `qwen`, with any Hugging Face causal LM |

Code: `src/jev/qwen_backend.py` (`QwenDecisionBackend`, `CouncilBackend`, `RerankerDecisionBackend`), registered in `src/jev/factory.py`. Evaluation: `src/evaluation/qwen_eval.py`, `qwen_analysis.py`, `qwen_bench_cache.py`.

---

## Motivation

The Strands and Kev backends show that a small open model can triage alarms well, but each needs its own decision-model checkpoint and serving stack. This backend asks a narrower question: **can any off-the-shelf instruct LLM be turned into a typed decision model without generating text?**

- **No generation, no parsing.** Each triage question is rendered as a lettered option list. The backend reads the next-token log-probabilities of the valid answer tokens and normalises over those tokens only. Nothing is decoded, so there are no parse failures and no malformed JSON.
- **Full distributions, not just a label.** Every question returns a probability distribution over its options. That is what the Watcher's escalation gate needs: it auto-resolves when action confidence is at least τ and otherwise wakes the Investigator.
- **Model-agnostic.** Swap the model with `QWEN_MODEL=...` or `--provider hf:<model-id>`. The state engineering (equipment profiles, decision rules, history) is reused from the Strands backend, so results are directly comparable.
- **Runs locally.** CUDA, Apple Silicon (MPS) or CPU, picked automatically or set with `QWEN_DEVICE`.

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
5. **Contextual calibration** (Zhao et al., 2021, *Calibrate Before Use*). With `calibrate=True`, every suffix is also scored against a content-free state (`(no information available: N/A)`). Those null log-probs are subtracted before normalising, so the answer reflects evidence in the alarm rather than the model's default preference. This doubles the scoring work.
6. **Ratings use digits.** Urgency is an ordinal scale, so it is shown in natural order and scored from the leading digit token (`Answer with a single digit.`). It is not permuted.
7. **Yes/No as a two-order lettered question.** `covered_by_wo` and `same_root_cause` are shown as `A. Yes / B. No` *and* `A. No / B. Yes` (K = 2), then averaged. The answer is "yes" when P(yes) ≥ `yes_threshold` (default 0.5).

---

## Reranker Variant (`qwen-reranker`)

`RerankerDecisionBackend` uses a cross-encoder reranker (default `Qwen/Qwen3-Reranker-0.6B`). Each option is scored **pointwise** as an independent (query, document) pair: the query is the alarm state plus the question, and the document is the option. The score is `log P(yes) − log P(no)`, and a softmax across options gives the distribution. Options never appear side by side, so there is **no letter or position bias** to correct (`n_permutations` defaults to 1). The alarm state is still the shared prefix, so every question × option pair runs in one cached batch.

## Council & Cascade

- **Council** (`CouncilBackend`, `qwen-council`): a weighted average of the members' per-question distributions. Yes/No still uses the 0.5 threshold. `qwen_analysis.py` also builds every council of two or more models **post hoc** from the saved probabilities in `results/qwen_eval_results.json`, so it needs no extra inference.
- **Cascade** (analysis only): a small model answers first. If its action confidence is below τ ∈ {0.4, 0.5, 0.6}, the alarm is re-scored by a bigger model, and latency is counted as small + big on the deferred alarms. The report records how many alarms were deferred.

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

> **Auto-generated table: see `results/qwen_report.md`.** More models are still being evaluated, so these numbers will be refreshed.

Benchmark: the same 8 real triage alarms and scoring weights as the Strands v2 / Kev evals, Yes/No threshold 0.5, run on MPS. ECE and Brier are computed over all 48 typed decisions (8 alarms × 6 questions). "Auto-resolved" is the escalation-gate operating point that resolves the most alarms while keeping auto-resolution accuracy at or above 75%. Cost/alarm assumes $0.30 per Investigator call for escalated alarms.

| Config | Score | Actions | Latency/alarm | ECE ↓ | Brier ↓ | Conf. AUROC | Auto-resolved @ ≥75% acc | Cost/alarm |
|---|---|---|---|---|---|---|---|---|
| `Qwen2.5-0.5B-Instruct\|v2-fewshot-only\|debias4` | 0.6469 | 4/8 | 1.33s | 0.177 | 0.565 | 0.81 | 4/8 (τ=0.45, acc 0.75) | $0.150 |
| `Qwen2.5-0.5B-Instruct\|v2-fewshot-only\|debias4-calib` | 0.6438 | 4/8 | 2.38s | 0.185 | 0.604 | 0.12 | — | $0.300 |
| `Qwen2.5-0.5B-Instruct\|v2-fewshot\|debias4-calib` | 0.5406 | 1/8 | 2.68s | 0.107 | 0.622 | 0.57 | — | $0.300 |
| `Qwen2.5-0.5B-Instruct\|v2-zeroshot\|debias4-calib` | 0.5156 | 2/8 | 2.43s | 0.098 | 0.626 | 0.67 | — | $0.300 |
| `Qwen2.5-0.5B-Instruct\|v2-fewshot\|debias4` | 0.5078 | 1/8 | 1.66s | 0.139 | 0.619 | 0.43 | — | $0.300 |
| `Qwen2.5-0.5B-Instruct\|v2-fewshot-only\|nodebias` | 0.4969 | 2/8 | 0.80s | 0.293 | 0.727 | 0.42 | — | $0.300 |
| `Qwen2.5-0.5B-Instruct\|v2-fewshot\|nodebias` | 0.4641 | 2/8 | 1.05s | 0.214 | 0.688 | 0.58 | — | $0.300 |
| `Qwen2.5-0.5B-Instruct\|v2-zeroshot\|debias4` | 0.4047 | 1/8 | 1.53s | 0.129 | 0.676 | 1.00 | 1/8 (τ=0.4, acc 1.00) | $0.263 |
| `Qwen2.5-0.5B-Instruct\|v2-zeroshot\|nodebias` | 0.4047 | 1/8 | 0.89s | 0.288 | 0.765 | 1.00 | 1/8 (τ=0.65, acc 1.00) | $0.263 |

**Qwen2.5-1.5B-Instruct**: raw scores from `results/qwen_eval_results.json`. These rows are not yet in the analysis report, so ECE and escalation figures are pending.

| Config | Score | Actions | Latency/alarm |
|---|---|---|---|
| `v2-fewshot-only\|debias4` | **0.7078** | 5/8 | 3.82s |
| `v2-fewshot-only\|debias4-calib` | 0.6813 | 4/8 | 6.81s |
| `v2-zeroshot\|debias4` | 0.6531 | 4/8 | 3.96s |
| `v2-fewshot\|debias4` | 0.6500 | 3/8 | 4.51s |
| `v2-fewshot\|debias4-calib` | 0.6188 | 2/8 | 7.78s |
| `v2-zeroshot\|debias4-calib` | 0.5875 | 3/8 | 6.91s |

**Reference (same benchmark, from the README):** `strands-fewshot` 0.858, `strands` zero-shot 0.766, `kev` fewshot-only 0.748, `kev` zero-shot 0.664, `laya` 0.505.

### Ablation findings so far

- **Permutation debiasing works on the smallest model.** On Qwen2.5-0.5B `v2-fewshot-only`, going from no debiasing to 4 permutations raised the score from 0.497 to 0.647 and actions from 2/8 to 4/8. ECE dropped from 0.293 to 0.177. Debiasing lowered ECE in all three 0.5B variants.
- **Contextual calibration helps 0.5B zero-shot.** On 0.5B `v2-zeroshot`, adding calibration to debias4 raised the score from 0.405 to 0.516 and ECE dropped from 0.129 to 0.098. It did not help 0.5B fewshot-only (0.647 → 0.644). On 1.5B it lowered every variant (e.g. fewshot-only 0.708 → 0.681), and it adds roughly 60-80% latency.
- **Scale helps.** Qwen2.5-1.5B `v2-fewshot-only|debias4` is the best Qwen config so far: 0.708 with 5/8 actions. It is still below `kev` fewshot-only (0.748) and `strands-fewshot` (0.858).
- **Escalation gate.** The best 0.5B config can auto-resolve 4/8 alarms at 75% accuracy (τ = 0.45). That halves the modelled Investigator cost ($0.300 → $0.150 per alarm).

---

## Limitations

- **8 alarms only.** Every score, ECE and escalation figure comes from 8 alarms (48 decisions). A single alarm can move the average score by up to 0.125, and AUROC values such as 1.00 on zero-shot rest on one correct action.
- **MPS latency.** All numbers were measured on Apple Silicon MPS: 0.8 to 2.7s per alarm for 0.5B and 3.8 to 7.8s for 1.5B. That is far from the ~100ms Strands reports on GPU. CUDA numbers have not been measured yet.
- **Yes/No threshold.** `covered_by_wo` and `same_root_cause` use a fixed P(yes) ≥ 0.5. The threshold has not been tuned per question or per model.
- **Not yet measured:** `qwen-reranker`, `qwen-council` with 3B, and live councils/cascades (the current ones are post-hoc only). Those results will appear in `results/qwen_report.md` once runs complete.
