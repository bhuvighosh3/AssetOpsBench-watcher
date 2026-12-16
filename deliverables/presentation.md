# Fast Alarm Triage with Typed Decision Models

> Final Project | High-Performance Machine Learning | Fall 2026

**Typed decision models replace 5–30 s LLM calls with sub-second structured inference, achieving 0.794 weighted score (35/45 actions) via a post-hoc council — 15% above the best rule baseline.**

| | |
|---|---|
| **Team** | 4 |
| **Members** | Nitish Ramaraj (nr3061), Gultaj Seyid (gs3511), Amy Nyemah (ahn2126), Bhuvi Ghosh (bpg2131) |
| **GitHub** | https://github.com/bhuvighosh3/AssetOpsBench-watcher |

**Workflow:** Baseline → Measure → Find the bottleneck → Hypothesis → Optimize → Re-measure → Validate → Explain

---

## Slide 2: How we worked through the problem

We followed the course workflow; each part of this talk covers some of its steps.

| Motivation and setup | Bottleneck and plan | Results and checks | Lessons |
|---|---|---|---|
| Slides 3–4 | Slides 5–7 | Slides 8–10 | Slides 11–13 |

- **Question:** Can typed decision models match LLM-quality alarm triage at 100x lower latency and $0 cost?
- **Answer:** Yes — a Strands+Jev council scores 0.794 at ~0.2 s/alarm vs 5–30 s and $0.10–$0.50 for a full LLM Investigator.

---

## Slide 3: Why this workload matters

Industrial alarm systems generate thousands of alerts per shift. Human operators suffer alarm fatigue; missed critical alarms cause equipment damage and safety incidents.

| Input | Model | Hardware |
|---|---|---|
| 45 real industrial alarms, 6 equipment types | 7 decision backends (0.4B–3B params) | NVIDIA L4 GPU (24 GB), Apple Silicon (16 GB), CPU |

**Bottleneck:** The current approach sends every alarm to a large LLM "Investigator" that takes 5–30 seconds and costs $0.10–$0.50 per alarm. At 500+ alarms/day, this is too slow and too expensive.

**Goal:** Sub-second triage at $0/alarm for local backends, with accuracy within 5% of the Investigator.

---

## Slide 4: Model, data and hardware

Everything needed to reproduce the baseline.

| | |
|---|---|
| **Dataset** | 45 hand-labeled industrial alarms across 6 equipment types (chillers, pumps, motors, fans, AHUs, compressors). 4 categories of rule-breaking test cases. |
| **Models** | Strands (2B), Jev (hosted API), Kev (0.8B), Laya (ModernBERT 421M fine-tuned), plain ModernBERT (395M), Qwen (1.5B–3B), jevos (OpenVINO int8), logreg, gboost |
| **Framework** | PyTorch, HuggingFace Transformers, Strands SDK, OpenVINO |
| **Hardware** | NVIDIA L4 GPU (GCE), Apple M-series (Kev via MLX), Colab T4/CPU |

**Baseline configuration:** Rule-based triage using severity + equipment state → deterministic action mapping.

**Changes from upstream:** Extended IBM/AssetOpsBench with 7 decision backends, 45-alarm benchmark, shared eval framework.

---

## Slide 5: Baseline — where the time goes

The rule baseline runs in <1 ms per alarm but cannot answer 5 of 6 triage questions (failure mode, failure code, urgency, work order coverage, root cause).

| Stage | Rule baseline | LLM Investigator |
|---|---|---|
| Alarm parsing | <1 ms | <1 ms |
| Decision inference | <1 ms | 5,000–30,000 ms |
| Total | **<1 ms** | **5–30 s** |
| Cost per alarm | $0 | $0.10–$0.50 |

**Measurement:** Single run per backend (deterministic or temperature=0). Latency is wall-clock per alarm averaged over 45 alarms. GPU warm-up: 1 alarm discarded.

**The gap:** Rules score 0.691 overall but answer only the action question. Models must fill the diagnostic gap without inheriting the Investigator's latency.

---

## Slide 6: The bottleneck

The bottleneck is **inference latency and cost**, not compute or memory bandwidth.

| Backend | Latency/alarm | Bottleneck |
|---|---|---|
| Rule baseline | <1 ms | No diagnostic capability |
| Strands (2B, L4) | ~100 ms | GPU memory (4 GB), acceptable |
| Jev (API) | 98 ms | Network round-trip |
| Qwen (3B, L4) | ~600 ms | KV cache + 6 questions × 4 permutations |
| Kev (0.8B, local) | 4 s | Apple Silicon inference |
| jevos (CPU) | 21 s | CPU-only OpenVINO |
| LLM Investigator | 5–30 s | Full text generation, API cost |

**Evidence:** Qwen spends 85% of time in KV-cache allocation for the 24-permutation debiasing sweep. Strands is memory-bound on the 2B model but fits in L4's 24 GB.

---

## Slide 7: From hypothesis to optimization

Each change starts from the bottleneck and predicts a measurable effect.

| Hypothesis | Change | Predicted effect |
|---|---|---|
| Rules can't answer diagnostic questions because they lack domain knowledge | Add equipment profiles + decision rules to zero-shot prompts (Strands) | Better generalization than fine-tuning |
| Shared-prefix KV cache can batch all 6 questions | Encode alarm state once, run all questions as one batch over cached prefix | ~6x faster Qwen inference |
| Permutation debiasing removes position bias in small LLMs | Show options in 4 cyclic orders, average in label space | +10–15% score on 1.5B |
| Averaging probability distributions across backends cancels per-model errors | Post-hoc council: average saved probabilities, no extra inference | +5–10% over best single backend |
| Fine-tuning on synthetic data captures domain patterns | Fine-tune ModernBERT on 30k synthetic examples (Laya) | High accuracy on real alarms |

---

## Slide 8: What the profiler shows before and after

### Qwen KV-cache optimization

| | Before | After |
|---|---|---|
| Method | Naive: 6 questions × 4 permutations = 24 separate forward passes | Shared-prefix: encode alarm once, batch all 24 as suffix completions |
| Latency (0.5B, MPS) | 11.5 s/alarm | **1.8 s/alarm** |
| Speedup | — | **6.3x** |

The alarm context (~1,700 tokens) is encoded once into the KV cache. All 6 questions × 4 permutations reuse the cached prefix. Batch size adapts to a KV-memory budget (matters on 16 GB unified-memory Macs).

### Strands structured prompting vs Laya fine-tuning

| | Laya (fine-tuned 421M) | Strands (zero-shot 2B) |
|---|---|---|
| Score | 0.421 | **0.720** |
| Actions | 15/45 | 31/45 |
| Why | Synthetic-to-real domain gap: 83% synthetic val → 33% real actions | Decision rules + equipment profiles in prompt provide domain knowledge |

---

## Slide 9: Results

**Headline:** Strands+Jev council achieves 0.794 (35/45 actions) — 15% above rule baseline, at sub-second latency.

| Backend | Score | Actions | Latency | Cost |
|---|---|---|---|---|
| **Council: Strands+Jev** | **0.794** | **35/45 (77.8%)** | ~0.2 s | API |
| Council: Strands+Jev+Kev | 0.792 | 38/45 (84.4%) | ~4 s | API |
| Jev zero-shot | 0.766 | 29/45 (64.4%) | 0.098 s | API |
| Strands zero-shot | 0.720 | 31/45 (68.9%) | ~0.1 s | $0 |
| Rule baseline v2 | 0.691 | 33/45 (73.3%) | <1 ms | $0 |
| BERT (plain ModernBERT) | 0.684 | 31/45 (68.9%) | ~90 ms | $0 |
| Logistic regression | 0.670 | 33/45 (73.3%) | ~2 ms | $0 |
| Qwen 3B zero-shot | 0.599 | 25/45 (55.6%) | ~0.6 s | $0 |
| Laya (fine-tuned 421M) | 0.421 | 15/45 (33.3%) | ~0.3 s | $0 |

---

## Slide 10: Is the optimized version still correct?

All backends scored against the same 45 hand-labeled ground truths using identical weights and scoring rules.

| Check | Method | Result |
|---|---|---|
| Deterministic anchor | Rule baselines score exactly 33/45 on action across all runs | Pass |
| Statistical significance | Bootstrap CIs (10k resamples) + Monte Carlo sign-flip tests (100k) | Council vs Strands: p=0.001 |
| Cross-validation | Council selected via leave-one-out on 8-alarm subset, validated on 45 | 0.794 on full set |
| Calibration | ECE measured for all backends on 45 real alarms | BERT: 0.261, jevos: 0.078 (best) |

**Tolerance:** Council score (0.794) exceeds rule baseline (0.691) by +0.103, with 95% CI excluding zero. The improvement is not explained by chance.

**Scoring weights:** action 25%, failure mode 20%, failure code 15%, urgency 15%, covered by WO 15%, same root cause 10%.

---

## Slide 11: Trade-offs

| Optimization | Gain | Cost |
|---|---|---|
| **Strands zero-shot prompting** | 0.720 score, $0, 100 ms | Requires 2B model + L4 GPU (4 GB) |
| **Jev API** | 0.766 score, 98 ms | Requires network; not $0 |
| **Council (Strands+Jev)** | 0.794 score, best overall | Requires both backends running; API dependency |
| **Shared-prefix KV cache** | 6.3x Qwen speedup | Implementation complexity; memory budget tuning |
| **Permutation debiasing** | +10% score on small LLMs | 4x more forward passes (amortized by batching) |
| **Fine-tuning (Laya)** | 83% on synthetic data | Catastrophic domain gap: 33% on real alarms |
| **Few-shot examples** | +3% on 8 alarms (Strands) | 0% gain on 45 alarms — leakage inflated legacy scores |
| **Contrastive pairs** | +2 actions (Strands) | −0.055 overall score — displaces equipment context |

**When NOT to use:** Don't fine-tune when you have <50 real examples. Don't add few-shot examples to rule-breaking benchmarks.

---

## Slide 12: Demo

**What to watch for:**

1. A single alarm enters the Watcher
2. Strands backend produces a typed decision in ~100 ms (action, failure mode, failure code, urgency, WO coverage, root cause)
3. Each answer includes a confidence score from the probability distribution
4. Low-confidence alarms are flagged for human review

```bash
# Run a single alarm through the Watcher
uv run watcher-agent --provider strands "Triage alarm ALR-CH6-001"

# Run the full 45-alarm evaluation
PYTHONPATH=src python src/evaluation/strands_eval.py --all --variant v2-zeroshot
```

**Live comparison:** Rule baseline returns only the action in <1 ms. Strands returns all 6 answers with probabilities in 100 ms.

---

## Slide 13: What we learned

### What worked, and why

- **Structured prompting > fine-tuning in small-data regimes.** Strands zero-shot (0.720) beats Laya fine-tuned on 30k examples (0.421) because decision rules and equipment profiles in the prompt provide domain knowledge that synthetic data cannot capture.
- **Post-hoc council is free and significant.** Averaging saved probability distributions across backends costs zero extra inference and yields the best result (0.794, p=0.001).
- **A 2 ms logistic regression matches models on action.** logreg gets 33/45 actions (tied with rule baseline) — models earn their keep on the 5 diagnostic questions.
- **Fixed-label heads close the domain gap.** Plain ModernBERT (0.684) ties with Strands by using one head per question with fixed labels, eliminating Laya's dynamic-option confusion.

### What did not work

- **Laya fine-tuning:** 83% synthetic accuracy → 33% real action accuracy. The synthetic-to-real gap is catastrophic.
- **Few-shot leakage:** Strands few-shot dropped from 0.858 (8 alarms) to 0.720 (45 alarms) after proper train/test separation.
- **Qwen cascade (1.5B→3B):** Dropped from 0.792 (8 alarms) to 0.580 (45 alarms). Confidence-based deferral doesn't help on harder alarms.

---

## Slide 14: Next steps

1. **Run NLI, Qwen3-Reranker, and 0.5B models on 45 alarms** — currently only evaluated on 8-alarm legacy set.
2. **Updated significance analysis on 45-alarm results** — Monte Carlo sign-flip ready for n>25.
3. **HPML metrics** — throughput (alarms/sec), peak GPU memory, scaling across batch sizes.
4. **Watcher + Investigator integrated pipeline** — route low-confidence alarms to the Investigator with cost tracking.
5. **Stateful learning curve** — accuracy vs number of accumulated decisions over time.

---

## Slide 15: Who did what

| Member | Contribution | Key files | Workflow steps |
|---|---|---|---|
| **Nitish Ramaraj** | Qwen/open-LLM backend, permutation debiasing, KV cache optimization (6.3x), council/cascade ensembles, statistical significance | `src/jev/qwen_backend.py`, `src/evaluation/qwen_eval.py`, `src/evaluation/significance.py` | 04, 05, 06, 07 |
| **Gultaj Seyid** | Plain ModernBERT baseline, classical baselines (logreg, gboost), jevos integration, unified `decision_eval.py`, MCP E2E tests | `src/bert_baseline/`, `src/classical_baseline/`, `src/evaluation/decision_eval.py` | 01, 02, 05, 06 |
| **Amy Nyemah** | Kev 0.8B backend, Jev API client, Kev/Jev 45-alarm evaluation, selective automation analysis | `src/jev/kev_backend.py`, `src/evaluation/kev_eval.py`, `src/evaluation/jev_eval.py` | 02, 05, 06, 07 |
| **Bhuvi Ghosh** | Watcher architecture, Laya training pipeline, Strands backend, 45-alarm benchmark design, evaluation framework, project lead | `src/laya/`, `src/evaluation/strands_eval.py`, `src/evaluation/alarm_loader.py` | 01, 02, 03, 05, 08 |

**How we worked:** Weekly syncs, async on GitHub PRs, each member owns their backend end-to-end.

---

## Slide 16: Questions

| | |
|---|---|
| **GitHub** | https://github.com/bhuvighosh3/AssetOpsBench-watcher |
| **Report** | Interactive comparison dashboard (link in README) |
| **Team** | 4 |

---

## Slide 17: Backup — experimental setup

| Setting | Rule baseline | Strands (best local) | Jev (best single) | Council (best overall) |
|---|---|---|---|---|
| Backend type | Deterministic rules | 2B open model (zero-shot) | Hosted typed decision API | Post-hoc ensemble (avg probs) |
| Parameters | 0 | 2B | Unknown (API) | Strands 2B + Jev |
| Precision | N/A | FP16 | API | Mixed |
| Hardware | Any CPU | NVIDIA L4 (24 GB) | API | L4 + API |
| Latency/alarm | <1 ms | ~100 ms | 98 ms | ~200 ms |
| Cost/alarm | $0 | $0 | ~$0.002 | ~$0.002 |
| Score | 0.691 | 0.720 | 0.766 | **0.794** |
| Actions | 33/45 | 31/45 | 29/45 | 35/45 |
| Framework | Python | PyTorch + Strands SDK | HTTP client | Post-hoc (no extra inference) |
| Eval set | 45 alarms, 6 equipment types, 4 rule-breaking categories |||||
| Scoring | Weighted: action 25%, failure mode 20%, failure code 15%, urgency 15%, WO 15%, root cause 10% |||||
