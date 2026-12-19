# HPML Final Project: Fast Alarm Triage with Typed Decision Models

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

*Research extension of [IBM/AssetOpsBench](https://github.com/IBM/AssetOpsBench) — comparing zero-shot vs fine-tuned approaches for sub-second alarm decision-making.*

---

## Team Information

- **Team ID:** 4
- **Team Name:** AssetOpsBench — Watcher
- **Members:**
  - Nitish Ramaraj (nr3061, GitHub: [@nitishramaraj](https://github.com/nitishramaraj)): Qwen/open-LLM backend, permutation debiasing, KV cache optimization, councils, cascades, statistical significance
  - Gultaj Seyid (gs3511, GitHub: [@flamehaven01](https://github.com/flamehaven01)): Plain ModernBERT baseline, classical baselines, jevos integration, unified decision_eval.py, MCP E2E tests
  - Amy Nyemah (ahn2126, GitHub: [@Ehnd89](https://github.com/Ehnd89)): Kev backend integration, Jev API client, Kev/Jev 45-alarm evaluation, selective automation analysis
  - Bhuvi Ghosh (bpg2131, GitHub: [@bhuvighosh3](https://github.com/bhuvighosh3)): Watcher architecture, Laya training pipeline, Strands backend, 45-alarm benchmark design, evaluation framework

### Contribution Statements

*Required for each member, written by that member, 2 to 4 sentences: what you built or measured, which files, and which workflow steps you led. Course staff will ask you technical questions about this part at the presentation.*

- **Nitish Ramaraj:** Built the Qwen/open-LLM log-prob decision backend with permutation debiasing, shared-prefix KV cache optimization (6.3x speedup), and council/cascade ensemble methods (`src/jev/qwen_backend.py`, `src/jev/nli_backend.py`, `src/jev/factory.py`). Implemented the Qwen eval harness, the KV-cache benchmark, the debiasing and contextual-calibration ablations on the 45-alarm set, the cross-team councils, and the significance analysis with bootstrap CIs, exact paired sign-flip tests, Holm correction and leave-one-alarm-out selection (`src/evaluation/qwen_eval.py`, `src/evaluation/qwen_bench_cache.py`, `src/evaluation/team_council.py`, `src/evaluation/team_council_45.py`, `src/evaluation/significance_45.py`). Wrote the Qwen backend documentation (`docs/qwen-watcher.md`).
- **Gultaj Seyid:** Built the plain ModernBERT baseline (6 fixed-label heads), classical baselines (logistic regression and gradient boosting), and the jevos open-source CPU backend integration (`src/bert_baseline/`, `src/classical_baseline/`, `src/jev/jevos_backend.py`). Implemented the unified `decision_eval.py` evaluation script with calibration and escalation-error metrics, and ran the 45-alarm benchmark for all new backends (`src/evaluation/bert_eval.py`, `src/evaluation/classical_eval.py`, `src/evaluation/decision_eval.py`). Built the MCP E2E test suite for the vibration server and authored the OpenAI/BERT baselines documentation (`docs/openai-bert-baselines.md`).
- **Amy Nyemah:** Integrated the Kev 0.8B local decision backend with batch inference support and the Jev System One API client (`src/jev/kev_backend.py`, `src/jev/client.py`). Ran the Kev evaluation across three prompting variants (zero-shot, few-shot, few-shot-only) and the Jev evaluation on the expanded 45-alarm benchmark (`src/evaluation/kev_eval.py`, `src/evaluation/jev_eval.py`). Implemented the Jev selective automation analysis with confidence-margin thresholds (`src/evaluation/jev_selective_eval.py`).
- **Bhuvi Ghosh:** Designed the Watcher two-tier triage architecture and built the Laya fine-tuned ModernBERT training pipeline including synthetic data generation, multi-task training, calibration, and ONNX export (`src/laya/`). Implemented the Strands Decider backend with detailed state engineering and ran evaluations across zero-shot, few-shot, and contrastive variants (`src/evaluation/strands_eval.py`). Expanded the eval from 8 to 45 alarms with rule-breaking test categories (A–D), built the shared evaluation infrastructure (`src/evaluation/alarm_loader.py`, `src/evaluation/triage_common.py`), and led the overall project design and documentation.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/bhuvighosh3/AssetOpsBench-watcher |
| Experiment-tracking dashboard (static) | [Live Dashboard](https://bhuvighosh3.github.io/AssetOpsBench-watcher/results/dashboard/index.html) — interactive charts, leaderboard, training curves, system metrics |
| Final report | [`deliverables/Team4_HPML_Final_Report.pdf`](deliverables/Team4_HPML_Final_Report.pdf) (LaTeX source: [`report/`](report/)) |
| Final presentation | [`deliverables/Team4_HPML_Final_Presentation.pdf`](deliverables/Team4_HPML_Final_Presentation.pdf) (Slidev source: [`presentation/`](presentation/)) |
| Interactive results report | [Watcher Backend Comparison](https://claude.ai/artifact/42ry2j5qruf2PAanaZ5Fr5) |
| Blog post | [Does Every Industrial Alarm Need an LLM?](https://medium.com/@seidova.gultaj/does-every-industrial-alarm-need-an-llm-3ebede86d6fb) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

Industrial plants generate hundreds of alarms daily. Current approaches route every alarm to an expensive LLM agent (the **Investigator**), costing ~$0.10–0.50 per alarm in API calls and taking 5–30 seconds per response. Most alarms are routine — they don't need a full LLM reasoning chain.

**The Watcher** is a fast first-responder that triages alarms in under a second using typed decision models. It answers 6 structured questions per alarm, and only escalates to the Investigator when confidence is low. In our exploratory gate analysis it resolves 51% of alarms without the agent at 17.4% action error, roughly halving LLM calls (we had predicted 60–90%). We targeted **inference** optimization, addressing the **compute cost and latency** bottleneck of routing every alarm through a full LLM agent.

The core research question: **Does domain-specific fine-tuning meaningfully outperform zero-shot typed prompting for alarm triage, and does the confidence gap change escalation behavior?**

---

## 2. Model and Setup

- **Models evaluated:**
  - Strands Decider 2B (Qwen3.5 pointer-head, no text generation)
  - Jev (TypeSafe System One hosted API)
  - Kev 0.8B (Qwen3.5-based local decision model)
  - Laya (ModernBERT-large 421M fine-tuned encoder, 3 classification heads)
  - Plain ModernBERT (395M, 6 fixed-label heads)
  - Jevos (open-source CPU decision model, OpenVINO int8)
  - Qwen2.5-0.5B/1.5B/3B (off-the-shelf instruct LLMs, log-prob scoring), Qwen3-Reranker-0.6B, ModernBERT-large NLI
  - Classical baselines: logistic regression, gradient boosting
  - Rule baselines: severity-only, severity+state, full heuristics
- **Framework:** PyTorch 2.x, HuggingFace Transformers, OpenVINO, scikit-learn
- **Dataset:** 45 hand-crafted triage alarms across 6 equipment types (chiller, pump, hydraulic pump, AHU, motor, compressor), with 6 questions each (270 total). 30,000 synthetic training examples generated from 8 real alarms. Source: `src/couchdb/scenarios_data/`. License: Apache 2.0.
- **Changes from upstream:** This is a research extension of [IBM/AssetOpsBench](https://github.com/IBM/AssetOpsBench). We added the Watcher triage layer, all decision backends, the evaluation framework (`alarm_loader.py`, `triage_common.py`), the expanded 45-alarm benchmark with rule-breaking test cases, and the Laya/BERT/classical training pipelines.
- **Hardware:**
  - Primary: 1x NVIDIA L4 22GB GPU (GCE asia-northeast3), CUDA 12.x, PyTorch 2.x
  - Also: Apple Silicon (MPS) for Kev/Qwen local inference, Colab T4 for ModernBERT, Colab CPU for jevos/classical

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** Every alarm routed to a full LLM Investigator agent. Cost: $0.10–0.50 per alarm, 5–30 seconds latency. For a plant with 200 alarms/day: $20–100/day and 17–100 minutes of agent time. These are planning estimates; we did not run the Investigator on the benchmark.
- **Bottleneck:** Compute cost and latency — most alarms are routine and don't need full LLM reasoning. The bottleneck is *unnecessary inference* on easy alarms.
- **Profiling:** per-alarm wall-clock timing (`time.perf_counter` with `torch.cuda/mps.synchronize`, warm-up discarded) logged in every results file, plus token counting for the open-LLM scorer. Scoring one alarm with an open LLM takes 17 prompt variants; each re-encodes the same 1,669-token alarm context and adds only ~87 tokens, so 89% of the ~29.9k tokens processed per alarm are a repeated prefix. That redundant prefill was the throughput bottleneck ([`src/evaluation/qwen_bench_cache.py`](src/evaluation/qwen_bench_cache.py)).

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Typed decision models can answer structured questions without text generation | Replace LLM agent with pointer-head/classifier models (Strands 2B, Kev 0.8B) | Sub-second latency, $0 per alarm | Strands: 0.46 s/alarm on one L4, $0; Kev: ~1.6–4s, $0 |
| Fine-tuning on synthetic data captures domain patterns | Fine-tune ModernBERT on 30k synthetic examples (Laya) | High accuracy on real alarms | 83.2% synthetic val, but only 33.3% action accuracy on real alarms (domain gap) |
| Structured prompting with decision rules outperforms fine-tuning in small-data regimes | Add equipment profiles + decision rules to zero-shot prompts (Strands) | Better generalization to novel alarm types | Strands 0.720 vs Laya 0.421 — zero-shot wins by a wide margin |
| Confidence-gated escalation reduces unnecessary LLM calls | Only escalate alarms with confidence < threshold to Investigator | 60–90% of alarms resolved without LLM | Jev selective analysis: at margin 0.50, 51% coverage with 17.4% error rate (down from 35.6%) |
| Reusing the shared-prefix KV cache removes redundant prefill | Encode the alarm once, batch the 17 short question suffixes over the cached prefix, batch size set by a KV-memory budget | Several-fold faster, identical outputs | 11.516 s → 1.818 s per alarm (6.33×) on Qwen2.5-0.5B / Apple MPS; identical decisions, max log-prob diff 0.0 |
| Permutation debiasing removes position bias | Show options in 4 cyclic orders, average probabilities | Better accuracy | Essential at 0.5B (without it, `ignore` on every alarm); hurts 1.5B in 3 of 4 prompts |
| Contextual calibration fixes the prompt prior | Divide out a content-free ("N/A") prior | Better accuracy and calibration | 0.5B zero-shot 6/45 → 16/45 actions (+0.110); 1.5B zero-shot ECE 0.214 → 0.107 |
| A confidence cascade beats the larger model | Run Qwen 1.5B, defer to 3B when margin < τ | Higher score at lower cost | No: 0.563 vs 0.591 for 3B alone (few-shot) |
| Fixed-label heads close the domain gap vs Laya's dynamic heads | Plain ModernBERT with one head per question, fixed label set | Better than Laya on real alarms | BERT 0.684 (31/45) vs Laya 0.421 (15/45), p=0.001 |
| Classical models match neural on action accuracy | Logistic regression / gradient boosting on hand-built features | Competitive action accuracy | logreg: 33/45 actions (tied with rule baseline), 0.670 overall, 2ms latency |

---

## 4. Results Summary

All backends evaluated on 45 alarms, 6 questions each (270 total). Scoring weights: action 25%, failure mode 20%, failure code 15%, urgency 15%, covered by WO 15%, same root cause 10%. Execution environments differ: Strands, Qwen, and Laya use an NVIDIA L4 GPU (GCE asia-northeast3); Kev runs locally on Apple Silicon via MLX; Jev uses a hosted API; plain ModernBERT runs on a Colab T4 GPU, and jevos and the classical models run on Colab CPU. Latency measurements are not controlled hardware comparisons.

| Metric | Baseline (Rule v2) | Best Single (Jev) | Best Council (Strands+Jev) | Source |
| --- | --- | --- | --- | --- |
| Weighted score (0–1) | 0.691 | 0.766 | **0.794** | [`results/team_council_45.json`](results/team_council_45.json) |
| Action accuracy | 33/45 (73.3%) | 29/45 (64.4%) | 35/45 (77.8%) | [`results/team_council_45.json`](results/team_council_45.json) |
| Failure code accuracy | 60.0% | 86.7% | — | [`results/jev_eval_results.json`](results/jev_eval_results.json) |
| Latency per alarm | <1ms | 98ms (Jev, hosted), 0.46 s (Strands, L4) | ~0.5 s vs an estimated 5–30 s for the Investigator | [`results/strands_v2_results_45.json`](results/strands_v2_results_45.json) |
| Cost per alarm | $0 | $0 (local) / ~$0.002 (API) | ~50% fewer Investigator calls with a margin ≥ 0.5 gate (exploratory, est. $10–50/day instead of $20–100) | [`results/jev_selective_results.json`](results/jev_selective_results.json) |
| Peak GPU memory | — | ~4GB (Strands 2B on L4) | — | — |

### Full leaderboard (45 alarms)

| Backend | Type | Avg Score | Action Accuracy | Cost | Latency |
|---------|------|-----------|-----------------|------|---------|
| council: Strands + Jev | Post-hoc ensemble (avg probs) | **0.794** | 35/45 (77.8%) | API | ~0.5s |
| council: Strands + Jev + Kev few-shot-only † | Post-hoc ensemble (avg probs) | 0.792 | **38/45 (84.4%)** | API | ~4s |
| `jev` zero-shot | Hosted System One API | 0.766 | 29/45 (64.4%) | API | 0.098s |
| `strands` zero-shot | 2B open model + rules | 0.720 | 31/45 (68.9%) | $0 | 0.46s GPU |
| `strands` few-shot | 2B open model + rules + examples | 0.720 | 31/45 (68.9%) | $0 | 0.45s GPU |
| Rule baseline v2 (severity+state) | Deterministic rules | 0.691 | 33/45 (73.3%) | $0 | <1ms |
| `bert` plain ModernBERT | Fine-tuned 395M encoder, 6 fixed-label heads | 0.684 | 31/45 (68.9%) | $0 | ~70–110ms GPU |
| `logreg` | Logistic regression per question | 0.670 | **33/45 (73.3%)** | $0 | ~2ms CPU |
| `strands` contrastive | 2B open model + rules + contrastive pairs | 0.665 | **33/45 (73.3%)** | $0 | 0.69s GPU |
| `gboost` | Gradient boosting per question | 0.660 | **33/45 (73.3%)** | $0 | ~130ms CPU |
| `jevos` zero-shot | Open-source CPU decision model (OpenVINO int8) | 0.654 | 20/45 (44.4%) | $0 | ~21s CPU |
| Rule baseline v1 (severity only) | Deterministic rules | 0.647 | 25/45 (55.6%) | $0 | <1ms |
| Rule baseline v3 (full) | Deterministic rules | 0.631 | 33/45 (73.3%) | $0 | <1ms |
| council: Qwen 0.5B + 3B + Reranker zero-shot | Post-hoc ensemble (avg probs) | 0.624 | 24/45 (53.3%) | $0 | sum of members |
| `qwen` Qwen2.5-3B zero-shot | Off-the-shelf 3B, log-prob scoring | 0.599 | 25/45 (55.6%) | $0 | ~0.6s GPU |
| `qwen` Qwen2.5-3B few-shot | Off-the-shelf 3B + examples | 0.591 | 22/45 (48.9%) | $0 | ~0.6s GPU |
| `kev` zero-shot | Open 0.8B + rules | 0.583 | 17/45 (37.8%) | $0 API | 4.013s local |
| `qwen` Qwen2.5-3B few-shot-only | Off-the-shelf 3B + examples only | 0.580 | 16/45 (35.6%) | $0 | ~0.6s GPU |
| `kev` few-shot | Open 0.8B + rules + examples | 0.573 | 16/45 (35.6%) | $0 API | 3.425s local |
| `qwen` Qwen2.5-3B contrastive | Off-the-shelf 3B + contrastive pairs | 0.563 | 20/45 (44.4%) | $0 | ~0.6s GPU |
| `qwen` Qwen2.5-1.5B zero-shot | Off-the-shelf 1.5B, log-prob scoring | 0.562 | 25/45 (55.6%) | $0 | ~0.3s GPU |
| `qwen` Qwen2.5-1.5B few-shot-only | Off-the-shelf 1.5B + examples only | 0.562 | 16/45 (35.6%) | $0 | ~0.3s GPU |
| `kev` few-shot-only | Open 0.8B + examples | 0.544 | 12/45 (26.7%) | $0 API | 1.592s local |
| `qwen` Qwen2.5-1.5B few-shot | Off-the-shelf 1.5B + examples | 0.531 | 22/45 (48.9%) | $0 | ~0.3s GPU |
| `qwen-reranker` Qwen3-Reranker-0.6B contrastive | Cross-encoder, pointwise option scoring | 0.476 | 18/45 (40.0%) | $0 | ~2.6s MPS |
| `nli` ModernBERT-large NLI zero-shot | Entailment scoring of each option | 0.469 | 18/45 (40.0%) | $0 | ~20s CPU |
| `qwen` Qwen2.5-0.5B few-shot-only | Off-the-shelf 0.5B + examples only | 0.462 | 15/45 (33.3%) | $0 | ~1.1s MPS |
| `qwen` Qwen2.5-1.5B contrastive | Off-the-shelf 1.5B + contrastive pairs | 0.441 | 19/45 (42.2%) | $0 | ~0.3s GPU |
| `laya` | Fine-tuned 421M encoder | 0.421 | 15/45 (33.3%) | $0 | ~0.3s GPU |

† Kev's slot uses its best 8-alarm variant. With the variant declared for the 45 alarms (Kev zero-shot) this council scores 0.776, 35/45 ([`results/team_council_45_vs_jev.md`](results/team_council_45_vs_jev.md)).

**Measurement method:** Single run per backend (deterministic or temperature=0). Latency is wall-clock per alarm averaged over 45 alarms. Warm-up: 1 alarm discarded before timing for GPU backends.

**Headline result:** A post-hoc council of Strands + Jev achieves the highest overall score (0.794, 35/45 actions; p=0.001 vs Strands few-shot, but its +0.028 over Jev, the best single backend, is not significant: p=0.16) — adding Kev few-shot-only pushes action accuracy to 84.4% (38/45), though with Kev zero-shot it is 35/45. Among single backends, structured zero-shot prompting with decision rules (Strands 2B, 0.720) outperforms fine-tuning on 30k synthetic examples (Laya 421M, 0.421) by 71% on real industrial alarms, while the hosted Jev API achieves 0.766 — all at sub-second latency and $0 per alarm for local backends, compared to $0.10–0.50 and 5–30 seconds for a full LLM Investigator.

---

## 5. Repository Structure

```
.
├── README.md
├── LICENSE                          # Apache 2.0
├── pyproject.toml                   # pinned versions (uv.lock for exact pins)
├── requirements.txt                 # pip-installable pinned dependencies
├── deliverables/                    # Team4_HPML_Final_Report.pdf, Team4_HPML_Final_Presentation.pdf
├── report/                          # IEEE LaTeX source of the final report (main.tex, refs.bib)
├── presentation/                    # Slidev source of the final presentation
├── results/                         # JSON results, Markdown reports, significance analysis
├── notebook/                        # analysis notebooks
├── docs/                            # detailed write-ups per backend
├── configs/                         # where every run setting lives (see configs/README.md)
├── scripts/                         # preflight, data checks
└── src/
    ├── jev/                         # Decision backend abstraction
    │   ├── base.py                  # DecisionBackend ABC
    │   ├── models.py                # DecisionRequest, DecisionResult, ChoiceOption
    │   ├── client.py                # JevClient (TypeSafe System One API)
    │   ├── state_store.py           # Persistent decision store (jev-stateful)
    │   ├── retriever.py             # Few-shot example retrieval from training data
    │   ├── few_shot.py              # FewShotBackend wrapper (jev-fewshot, laya-fewshot)
    │   ├── mock.py                  # MockDecisionBackend (for tests)
    │   ├── jevos_backend.py         # jevos-v5 local System One server (open source, CPU)
    │   ├── openai_backend.py        # OpenAI chat model: logprobs / verbal / direct
    │   ├── openai_decisions_backend.py # OpenAI Decisions API (gpt-6-luna)
    │   └── factory.py               # make_decision_backend("jev"|"jev-stateful"|...)
    │
    ├── bert_baseline/               # Plain fine-tuned ModernBERT (6 fixed-label heads)
    │   ├── data.py                  # Synthetic splits + benchmark context serialization
    │   ├── model.py                 # Encoder + one head per triage question
    │   ├── train.py                 # Training + per-head temperature scaling
    │   └── backend.py               # PlainBertDecisionBackend (--provider bert)
    │
    ├── classical_baseline/          # Classical models on hand-built features
    │   ├── features.py              # featurize(context)
    │   ├── train.py                 # Logistic regression / gradient boosting per question
    │   └── backend.py               # ClassicalDecisionBackend (--provider logreg|gboost)
    │
    ├── laya/                        # Fine-tuned ModernBERT backend
    │   ├── model.py                 # LayaTriageModel (encoder + 3 heads)
    │   ├── backend.py               # LayaDecisionBackend
    │   ├── tokenization.py          # serialize_request() → bracketed text
    │   ├── train.py                 # Training loop (freeze-then-fine-tune)
    │   ├── evaluate.py              # Accuracy, ECE, Brier score
    │   ├── calibrate.py             # Post-training temperature scaling
    │   ├── export_onnx.py           # ONNX Runtime export
    │   ├── cli.py                   # laya datagen|train|eval|calibrate|export
    │   ├── config/
    │   │   ├── train_default.yaml   # 10 epochs, GPU config
    │   │   └── train_cpu_fast.yaml  # 3 epochs, CPU config
    │   └── datagen/
    │       ├── synthetic_alarms.py  # Tier 1: parametric alarm generator
    │       ├── labeler.py           # Tier 2: rule-based labels + soft probs
    │       ├── rule_to_label_maps.py
    │       ├── fmea_knowledge.py
    │       ├── llm_augment.py       # Tier 3: optional LLM labels (stub)
    │       └── assemble.py          # → train/val/test JSONL
    │
    ├── agent/watcher_agent/         # Watcher agent (alarm triage)
    │   ├── runner.py                # WatcherAgentRunner
    │   ├── questions.py             # 6 triage question builders
    │   ├── context.py               # TriageContext from CouchDB
    │   └── cli.py                   # watcher-agent CLI
    │
    ├── evaluation/                  # Eval scripts (reproduce results above)
    │   ├── alarm_loader.py          # Data-driven loading
    │   ├── triage_common.py         # Shared scoring, state building, question generation
    │   ├── rule_baseline.py         # Rule-based baseline (3 deterministic variants)
    │   ├── strands_eval.py          # Strands eval
    │   ├── laya_eval.py             # Laya eval
    │   ├── jev_eval.py              # Jev eval
    │   ├── kev_eval.py              # Kev eval
    │   ├── qwen_eval.py             # Qwen eval
    │   ├── decision_eval.py         # Any provider on 45 alarms + calibration
    │   ├── bert_eval.py             # Plain ModernBERT eval
    │   ├── classical_eval.py        # Logistic regression / gradient boosting eval
    │   ├── calibration.py           # Brier, log loss, ECE
    │   ├── significance.py          # Bootstrap CIs, paired sign-flip tests
    │   └── ...                      # councils, cascades, benchmarks
    │
    ├── servers/alarm/               # Alarm MCP server
    └── couchdb/scenarios_data/      # Source of truth for eval
        ├── shared/
        │   ├── alert/               # Alarm definitions (JSON per equipment)
        │   ├── work_order/          # Work orders (workorders.csv)
        │   ├── failure_code/        # FC001-FC010 descriptions
        │   └── fmea/               # Failure modes per equipment class
        └── scenario_triage_1-45/    # Ground truths (groundtruth.txt per scenario)
```

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/bhuvighosh3/AssetOpsBench-watcher.git
cd AssetOpsBench-watcher
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Or with uv (recommended):

```bash
uv sync --group laya
```

**Requirements:** Python 3.12+, CUDA 12.x (for GPU backends), GPU with at least 8 GB memory (L4 or better recommended).

### 6.2 Data

The dataset is committed in `src/couchdb/scenarios_data/` (45 alarm scenarios, ground truths, equipment profiles, work orders, failure modes). No download script needed.

For training data generation:

```bash
uv run laya datagen --n-synthetic 5000
```

### 6.3 Baseline and Optimized Runs

```bash
# Rule baseline (no model needed)
PYTHONPATH=src python src/evaluation/rule_baseline.py --all

# Strands eval (downloads 2B model from HuggingFace, runs locally)
PYTHONPATH=src python src/evaluation/strands_eval.py --all

# Laya eval (uses checkpoint in repo)
PYTHONPATH=src python src/evaluation/laya_eval.py --all

# Qwen eval (downloads models from HuggingFace)
pip install torch transformers accelerate
PYTHONPATH=src python src/evaluation/qwen_eval.py --all --models Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct

# Jev eval (requires API key)
JEV_API_KEY=... PYTHONPATH=src python src/evaluation/jev_eval.py

# Kev eval (requires kev server running locally)
uv run python src/evaluation/kev_eval.py kev-v2-zeroshot kev-v2-fewshot kev-v2-fewshot-only

# Plain ModernBERT, classical models, jevos
uv run python src/evaluation/bert_eval.py --checkpoint checkpoints/bert_baseline/laya/best
uv run python src/evaluation/classical_eval.py
uv run python src/evaluation/decision_eval.py --provider jevos --synthetic 0
```

All scripts save full results (predictions, probabilities, scoring) to `results/`.

### 6.4 Evaluation

```bash
# Evaluate any backend against ground truth
PYTHONPATH=src python src/evaluation/decision_eval.py --provider strands --synthetic 0

# Statistical significance (45 alarms: CIs, exact paired tests, Holm, LOO councils)
PYTHONPATH=src python src/evaluation/significance_45.py
PYTHONPATH=src python src/evaluation/team_council.py --all
```

### 6.5 Profiling

```bash
# Prefix-cache speedup benchmark (Qwen)
python src/evaluation/qwen_bench_cache.py

# Strands latency benchmark
uv run python src/evaluation/strands_benchmark.py
```

### 6.6 Quickstart: Headline Result

These commands reproduce the headline result (about 10 minutes on an L4 GPU):

```bash
git clone https://github.com/bhuvighosh3/AssetOpsBench-watcher.git
cd AssetOpsBench-watcher
uv sync --group laya
PYTHONPATH=src python src/evaluation/strands_eval.py --all    # Strands: 0.720, 31/45 actions
PYTHONPATH=src python src/evaluation/rule_baseline.py --all   # Rules:   0.691, 33/45 actions
PYTHONPATH=src python src/evaluation/laya_eval.py --all       # Laya:    0.421, 15/45 actions
PYTHONPATH=src python src/evaluation/team_council.py --all    # Council Strands+Jev: 0.794, 35/45 (headline; CPU, seconds, from saved probabilities)
```

### 6.7 Report and Presentation

```bash
# Report (IEEE LaTeX; the same source compiles unchanged in Overleaf with pdfLaTeX)
cd report && tectonic main.tex && cp main.pdf ../deliverables/Team4_HPML_Final_Report.pdf

# Slides (Slidev)
cd presentation && npm ci && npx slidev export slides.md --format pdf --output ../deliverables/Team4_HPML_Final_Presentation.pdf
```

**Checkpoints:** Laya and BERT checkpoints are in `checkpoints/` within the repo. Strands and Qwen models download automatically from HuggingFace.

---

## 7. Experiment Tracking

- **Dashboard:** [`results/dashboard/index.html`](results/dashboard/index.html) — static interactive dashboard with leaderboard, training curves, system metrics, latency comparison, KV-cache benchmark, permutation debiasing, council ensembles, selective automation, and calibration charts. Open in any browser (no server needed).
- **Platform:** File-based (no W&B/MLflow). Each eval script writes structured JSON to `results/`.
- **Run tags:** Files are named by backend and variant (e.g., `strands_v2_results_45.json`, `jev_eval_results.json`, `classical_eval_logreg_45.json`). Runs are tagged as `baseline` (rule baselines), `optimized` (councils, typed decision models), or `failed` (Laya fine-tuning).
- **Report:** [Interactive Watcher Backend Comparison](https://claude.ai/artifact/42ry2j5qruf2PAanaZ5Fr5) — per-alarm action accuracy, head-to-head rankings, training curves, and deployment recommendations. Static Markdown reports in [`results/significance.md`](results/significance.md), [`results/qwen_report.md`](results/qwen_report.md), and [`results/team_council.md`](results/team_council.md) (legacy 8 alarms), and [`results/significance_45.md`](results/significance_45.md), [`results/qwen_report_45.md`](results/qwen_report_45.md), [`results/team_council_45.md`](results/team_council_45.md) and [`results/team_council_45_vs_jev.md`](results/team_council_45_vs_jev.md) (45 alarms).

---

## 8. Correctness, Trade-offs and Observations

**Correctness check:** Every backend is scored against the same 45 hand-labeled ground truths using identical weights and scoring rules. Rule baselines (deterministic, no randomness) serve as a correctness anchor: rule_v2 scores exactly 33/45 on action across all runs. Bootstrap confidence intervals (10,000 resamples) and paired sign-flip tests quantify significance. See [`results/significance.md`](results/significance.md).

**Observations:**

- **Zero-shot structured prompting > fine-tuning in small-data regimes:** Strands zero-shot (0.720) beats Laya fine-tuned on 30k examples (0.421) because decision rules and equipment profiles in the prompt provide domain knowledge that synthetic training data cannot capture. The 45-alarm eval was designed to expose this — it includes rule-breaking alarms where severity-based patterns give wrong answers.

- **Few-shot leakage inflated legacy eval scores:** Strands few-shot dropped from 0.858 (8/8) to 0.720 (31/45) after proper train/test separation. Few-shot examples now *hurt* Qwen (22/45 vs 25/45 for both sizes) — they demonstrate patterns the rule-breaking alarms deliberately violate.

- **Fixed-label heads close the domain gap:** Plain ModernBERT (0.684, 31/45) is statistically tied with Strands and beats Laya at p=0.001. One head per question with fixed labels eliminates Laya's dynamic-option confusion.

- **A 2ms logistic regression matches models on action:** `logreg` gets 33/45 actions (tied with rule_v2 and Strands contrastive) at 0.670 overall. The synthetic test set is too easy — both classical models score ~1.0 on it.

- **Trade-offs:** Models earn their keep on the 5 non-action diagnostic questions (failure mode, failure code, urgency, WO coverage, root cause) that rules score near-zero on. Jev leads overall (0.766) but requires API calls. Strands is the best local model (0.720, $0). Confidence-gated escalation (Jev selective analysis) reduces error rate from 35.6% to 17.4% at 51% coverage — but is not yet validated for production.

- **What did not work:** Contrastive few-shot pairs improved action accuracy (+2 for Strands) but hurt overall score (0.665) by displacing equipment-specific context. Qwen contrastive was worse on both metrics. Laya's synthetic-to-real transfer failed catastrophically on the expanded eval — 83.2% synthetic accuracy vs 33.3% real action accuracy.

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude (Anthropic) | Code generation for decision backends, evaluation scripts, synthetic data pipeline, README drafting | `src/jev/`, `src/laya/`, `src/evaluation/`, `README.md` | Re-ran all experiments independently, verified results against ground truths, reviewed all generated code |
| GitHub Copilot | Code completion and boilerplate | Various source files | Manual review of all suggestions |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the [Apache 2.0](LICENSE) License. See [`LICENSE`](LICENSE).

```bibtex
@misc{team4_2026hpml,
  title   = {Fast Alarm Triage with Typed Decision Models},
  author  = {Ramaraj, Nitish and Seyid, Gultaj and Nyemah, Amy and Ghosh, Bhuvi},
  year    = {2026},
  note    = {HPML Fall 2026 Final Project, Columbia University},
  url     = {https://github.com/bhuvighosh3/AssetOpsBench-watcher}
}
```

**Contact:** Open a GitHub Issue or email the team.

---

## Bonus: Reusable Public Artifact

This repository is a **reusable public benchmark and evaluation framework** for industrial alarm triage, released under the Apache 2.0 license:

- **Benchmark:** 45 hand-labeled alarm scenarios across 6 equipment types, with 4 categories of rule-breaking test cases designed to separate reasoning from pattern-matching.
- **Evaluation harness:** `alarm_loader.py` and `triage_common.py` provide data loading, state building, question generation, and scoring — plug in any model and get comparable results.
- **Backend interface:** `DecisionBackend` ABC with 10+ implementations (API, open-source, fine-tuned, classical) — swappable via `--provider`.
- **Training pipeline:** End-to-end synthetic data generation (8 real → 30k synthetic), multi-task training, calibration, and ONNX export.

---

# Deep Dive: Architecture and Methods

*The sections below preserve the full technical documentation from the project.*

---

## Architecture

```mermaid
flowchart TD
    A["Alarm Stream\nhundreds per day"] --> W

    subgraph W["Watcher -- fast triage, under 1s"]
        direction LR
        Q["6 Typed Questions\naction, failure mode, failure code\nurgency, covered by WO, same root cause"]
        Q --> B

        subgraph B["Swappable Backends"]
            direction TB
            JEV["Jev / Strands\nTyped decision APIs\n~100-300ms"]
            QWEN["Qwen Cascade\nOpen 1.5B-3B, log-prob\n~20s CPU, $0"]
            KEV["Kev\nOpen 0.8B decision model\n~1s, $0"]
            LAYA["Laya\nFine-tuned ModernBERT 421M\n~550ms CPU, $0"]
        end
    end

    W -->|"confidence >= 0.5"| R["Resolve\nno LLM needed"]
    W -->|"confidence < 0.5"| I["Investigator\nfull LLM agent, $0.10-0.50/alarm"]
    I -.->|"override feeds back\nto stateful variants"| W
```

```mermaid
flowchart LR
    subgraph eval["Eval Results -- 45 Triage Alarms (expanded v2)"]
        direction TB
        S["Strands zero-shot -- 0.720 -- 31/45 actions"]
        RB["Rule baseline v2 -- 0.691 -- 33/45 actions"]
        SC["Strands contrastive -- 0.665 -- 33/45 actions"]
        Q3["Qwen 3B zero-shot -- 0.599 -- 25/45 actions"]
        Q1["Qwen 1.5B zero-shot -- 0.562 -- 25/45 actions"]
        L["Laya fine-tuned -- 0.421 -- 15/45 actions"]
    end
```

```mermaid
flowchart TD
    subgraph training["Laya Training Pipeline"]
        direction TB
        REAL["8 real alarms\n48 labeled examples"]
        REAL --> SYN["Tier 1: Synthetic generation\n5,000 alarm-context pairs"]
        SYN --> LABEL["Tier 2: Rule-based labeling\n30,000 labeled examples"]
        LABEL --> AUG["Tier 3: Optional LLM augmentation"]
        AUG --> SPLIT["Train / Val / Test\n80 / 10 / 10"]
        SPLIT --> MODEL["ModernBERT-large\nfreeze 2 epochs, unfreeze 8"]
        MODEL --> BEST["Best checkpoint: epoch 8\n94.8% synthetic, 50.5% real"]
    end
```

---

## The 6 Triage Questions

For every alarm, the Watcher answers 6 structured questions. Each answer comes with a calibrated probability — this drives the escalation decision.

| # | Question | Type | What it determines |
|---|----------|------|--------------------|
| 1 | **Action** | Multiple choice | What to do right now: `ignore`, `keep_watching`, `wake_investigator`, or `alert_human` |
| 2 | **Failure mode** | Multiple choice | Most likely root cause, equipment-specific (e.g., condenser fouling, bearing wear, seal leakage) |
| 3 | **Failure code** | Multiple choice | Standardized failure code FC001–FC010 (e.g., FC004 = fluid leak or flow degradation) |
| 4 | **Urgency** | Rating 1–5 | How fast this needs attention (1 = routine, 5 = safety-critical) |
| 5 | **Covered by work order?** | Yes/No | Is there already an open WO addressing this equipment? Avoids duplicate dispatches |
| 6 | **Same root cause?** | Yes/No | Does this share a root cause with another active alarm? Prevents treating symptoms as separate problems |

### Question options per alarm

Five of the six questions use the same options for every alarm. The exception is **failure mode (Q2)**, whose options depend on the equipment type:

| Question | Options | Same for all? |
|----------|---------|---------------|
| Q1: Action | `ignore`, `keep_watching`, `wake_investigator`, `alert_human` | Yes |
| Q2: Failure mode | Equipment-specific (see below) | **No** |
| Q3: Failure code | FC001 through FC010 (10 standardized codes) | Yes |
| Q4: Urgency | 1 (routine) to 5 (safety-critical) | Yes |
| Q5: Covered by WO | Yes / No | Yes |
| Q6: Same root cause | Yes / No | Yes |

**Failure mode options by equipment type:**

| Equipment type | Alarms | Failure mode options |
|---------------|--------|---------------------|
| Chiller | ALR-CH6-001 to 004 | condenser water-side fouling, refrigerant leak, compressor motor failure, low refrigerant charge, tube scaling, oil contamination |
| Pump | ALR-P3-001, P3-002 | seal leakage, impeller wear, bearing failure, cavitation, shaft misalignment |
| Hydraulic pump | ALR-MP1-001, MP1-002 | internal leakage, contamination, cavitation, seal degradation, relief valve failure |

The expanded eval uses **6 questions x 45 alarms = 270 total questions** (up from 48 on the legacy 8-alarm set). Each question produces a probability distribution over its options, and the weighted score compares the top prediction against ground truth.

### Real example: ALR-CH6-001

A real alarm from the eval set — condenser water flow on Chiller 6 drops below threshold:

```
Alarm:       ALR-CH6-001
Equipment:   Chiller 6 (centrifugal water-cooled chiller)
Description: Condenser water flow below threshold (42.1 GPM < 50 GPM)
Severity:    3/5
State:       active
Sensors:     Flow=42.1 GPM, Supply Temp=48.3F, Condenser Temp=88.7F, Load=72.4%
Other alarms: ALR-CH6-002 also active on same equipment (efficiency dropped to 0.68)
Open WOs:    None for Chiller 6
```

Each question is sent to the backend as a structured `DecisionRequest` — the backend serializes it into a text input. Here is the actual input the Laya encoder sees for the "action" question on this alarm:

```
[QUESTION] Alarm ALR-CH6-001 on Chiller 6. Severity: 3. State: active.
Description: Condenser water flow below threshold (42.1 GPM < 50 GPM).
Sensors: {"Chiller 6 Condenser Water Flow": 42.1, "Chiller 6 Supply Temperature": 48.3,
"Chiller 6 Condenser Water Temperature": 88.7, "Chiller 6 Percent Loaded": 72.4}.
Alarms 7d: 3. Repair rate: 0.12. What triage action?
[TYPE] multiple_choice
[OPTIONS] ignore: ignore | keep_watching: keep_watching | wake_investigator: wake_investigator | alert_human: alert_human
```

The Strands backend sees the same alarm data but with richer state — equipment profiles, decision rules, and descriptive failure code labels injected into the prompt, which is why it scores higher.

The Watcher answers all 6 questions in under 1 second:

| Question | Watcher's answer | Ground truth | Why it matters |
|----------|-----------------|--------------|----------------|
| Action | wake_investigator | wake_investigator | Severity 3, no work order, clear sensor deviation — needs investigation but not an emergency |
| Failure mode | condenser water-side fouling | condenser water-side fouling | Flow drop + rising condenser temp + efficiency loss = classic fouling pattern |
| Failure code | FC004 | FC004 | FC004 = fluid leak or flow degradation |
| Urgency | 3 | 3 | Not safety-critical, but actively degrading — can't wait |
| Covered by WO? | No | No | No open work order — this is a new issue |
| Same root cause? | Yes (ALR-CH6-002) | Yes (ALR-CH6-002) | The efficiency drop is a downstream symptom of the flow problem, not a separate failure |

### Without The Watcher vs with The Watcher

**Without** — every alarm goes straight to the LLM Investigator:

```
ALR-CH6-001  -->  Investigator (LLM agent)  -->  "wake_investigator"
                  15-30 seconds, $0.10-0.50
                  Full reasoning chain, tool calls, retrieval

ALR-CH6-002  -->  Investigator (LLM agent)  -->  "keep_watching"
                  15-30 seconds, $0.10-0.50
                  Doesn't know ALR-CH6-001 already flagged the same root cause
```

A plant with 200 alarms/day spends an estimated $20–100/day and 17–100 minutes of LLM agent time. Most of those alarms are routine.

**With The Watcher** — fast triage first, escalate only when uncertain:

```
ALR-CH6-001  -->  Watcher (0.8s, $0)  -->  "wake_investigator" (confidence: 0.82)
                  High confidence --> resolve directly, dispatch investigator

ALR-CH6-002  -->  Watcher (0.8s, $0)  -->  "keep_watching" (confidence: 0.91)
                  Knows it shares root cause with ALR-CH6-001
                  High confidence --> resolve directly, no escalation

ALR-CH6-003  -->  Watcher (0.8s, $0)  -->  "ignore" (confidence: 0.38)
                  Low confidence --> escalate to Investigator for full analysis
                                     Investigator confirms: "ignore" (transient spike)
```

The Watcher resolves alarms it is confident about without touching the LLM (51% in our exploratory gate analysis, where we had predicted 60–90%). The Investigator only sees alarms the Watcher is uncertain about — the hard cases where full reasoning actually helps. The same 200 alarms/day would cost an estimated $10–50 instead of $20–100.

### Anatomy of a query

All 6 questions are computed **independently and in parallel**. The action decision does not see the other 5 answers. Each question receives the same shared state string. Here is the exact input for **ALR-CH6-004** (the hardest alarm -- severity 4, alert_human) using the Strands few-shot variant:

```
CURRENT ALARM UNDER TRIAGE
========================
Alarm ID: ALR-CH6-004
Equipment: Chiller 6 (Centrifugal Water-Cooled Chiller)
Equipment class: chiller
Severity: 4/5
Alarm state: active
Description: Condenser water temperature exceeds limit (97.2 F > 95.0 F)

SENSOR READINGS:
  "Chiller 6 Condenser Water Temperature": 97.2
  "Chiller 6 Condenser Water Flow": 38.5
  "Chiller 6 Percent Loaded": 89.1

EQUIPMENT PROFILE:
- Type: Centrifugal Water-Cooled Chiller
- Critical parameters: Condenser water flow, condenser water temp, efficiency, percent loaded
- Normal operating ranges: Flow: 50-80 GPM, Condenser temp: 75-95°F, Efficiency: >0.75
- Common failure modes: Condenser water-side fouling (most common), refrigerant leak,
  compressor motor failure
- Typical failure cascade: Fouling → reduced flow → increased condenser temp →
  decreased efficiency → potential overheating if unchecked

ALARM HISTORY:
- Alarms on this equipment in last 7 days: 1
- Historical repair rate: 0.67 (67% of times this alarm fires, it needs repair)

WORK ORDERS:
- pending from ALR-CH6-001

RELATED ACTIVE ALARMS ON SAME EQUIPMENT:
- ALR-CH6-001: Condenser water flow below threshold (42.1 GPM < 50 GPM)
  (severity=3, state=active)
- ALR-CH6-002: Chiller efficiency dropped to 0.68 (threshold 0.75)
  (severity=2, state=active)

[DECISION RULES — action definitions, escalation priority, failure code guide,
 work order logic, root cause logic]

[FEW-SHOT EXAMPLES — 4 worked chiller triage examples with reasoning and answers]
```

**What each parameter tells the model:**

| Parameter | What it is | What it signals for triage | Source |
|-----------|-----------|---------------------------|--------|
| Severity | Alarm system priority (1-5) | High → more likely to escalate. Rules say "severity >= 4" → consider alert_human | Alarm JSON |
| State | active / cleared / acknowledged | cleared = resolved itself → likely ignore. acknowledged = operator saw it | Alarm JSON |
| Description | Alarm text with threshold | "97.2 F > 95.0 F" -- model sees both the reading and the limit | Alarm JSON |
| Sensor snapshot | Raw readings at alarm time | Compare against normal ranges in profile. Here: temp 97.2 > 95 limit, flow 38.5 < 50 normal | Alarm JSON |
| Equipment profile | Normal ranges, common failures, cascade | "Condenser temp: 75-95°F" → 97.2 is above normal. "Fouling → reduced flow → increased temp" connects the dots | Hardcoded in strands_eval.py |
| Alarm count (7d) | Frequency this week | High count + low repair rate = nuisance (CH6-003: 8/week). Low count = new | Alarm JSON |
| Repair rate | Historical % that needed repair | 0.67 = usually real. Rules say ">0.5 means this usually needs fixing" | Alarm JSON |
| Work orders | Whether someone is already on it | "pending from ALR-CH6-001" = exists but hasn't fixed it. Informs Q5 and Q1 | Alarm JSON (free text) |
| Related alarms | Other active alarms on same equipment | Two other CH6 alarms = cascading failure. Informs Q6 and Q1 | Alarm JSON + lookup |
| Decision rules | Explicit triage logic | "Choose the LOWEST action that safely addresses the alarm." Breaks over-escalation bias | Hardcoded in strands_eval.py |
| Few-shot examples | Worked examples for this equipment type | Includes a scenario nearly identical to CH6-004 → alert_human | Hardcoded in strands_eval.py |

**Data lineage:** all alarm parameters (severity, state, sensors, alarm count, repair rate, work orders) are hand-crafted scenario data in the repo's JSON files. Equipment profiles, decision rules, and few-shot examples are hardcoded in `strands_eval.py`. No backend queries an external BMS or SCADA system.

**Simpler backends see less:** Strands gets the full state above (profile, rules, examples). Laya, Qwen, and Kev get a shorter version -- just the alarm fields in one sentence, no equipment profile, no decision rules, no few-shot. This is a major reason Strands scores higher on the action question.

### Why domain context matters (not just filtering)

The equipment profile and failure cascade are what turn a model from a threshold filter into something that can reason about *what is happening to the machine*. Without them, the model sees:

```
Severity: 4. Condenser water temperature exceeds limit (97.2 F > 95.0 F). Flow: 38.5.
```

It can filter on severity (4 → alert_human) but it has no idea:
- **Is 38.5 GPM low?** Without "Normal: 50-80 GPM", the number is meaningless
- **Are these symptoms connected?** Without "Fouling → reduced flow → increased condenser temp", the model can't link the temperature alarm to the flow problem
- **What breaks next?** Without the failure cascade, it can't judge urgency beyond the severity number
- **What kind of failure is this?** Without "Common failure modes: condenser water-side fouling (most common, causes flow reduction + temp increase + efficiency drop)", it can't answer Q2 (failure mode)

This is why Strands zero-shot (0.720, with profiles and rules) beats Laya fine-tuned (0.421, without them) despite Laya being trained on 24k examples. Laya saw plenty of alarms in training, but its input format has no equipment context -- it can only pattern-match on severity and alarm text, not reason about the machine.

The profiles are essentially an equipment manual compressed into 5 lines. In a real deployment, these would come from the asset management system (Maximo) or a knowledge base, not be hardcoded per equipment class.

### The output: what the human or agent gets

All 6 answers are packaged into one JSON triage card, regardless of the action:

```json
{
  "alarm_id": "ALR-CH6-004",
  "action": "alert_human",
  "failure_mode": "condenser water-side fouling",
  "failure_code": "FC006",
  "urgency": 4,
  "covered_by_wo": true,
  "same_root_cause": { "yes": true, "related_alarm": null },
  "confidence": { "action": 0.92, "failure_mode": 0.78, "failure_code": 0.65, "urgency": 0.85 }
}
```

When the action is `alert_human`, the human gets the full card: what the Watcher thinks is wrong, how urgent, whether someone is already on it, and which other alarms are related. When it's `wake_investigator`, the investigator agent gets the same card as starting context. No notification pipeline (Slack/PagerDuty) exists yet -- that is in the roadmap.

### Why not just use rule-based filtering?

The alarm state is highly structured. A simple rule set could handle the action question:

```python
def triage(alarm):
    if alarm["state"] == "cleared" and alarm["previous_repair_rate"] < 0.1:
        return "ignore"
    if alarm.get("related_wo"):
        return "keep_watching"
    if alarm["severity"] >= 4:
        return "alert_human"
    if alarm["severity"] >= 3:
        return "wake_investigator"
    return "keep_watching"
```

On the original 8 alarms, this gets **8/8 actions correct** — matching the best models. The expanded 45-alarm eval was designed to answer this question definitively. Results:

| Approach | Action Accuracy (45 alarms) | Weighted Score |
|----------|---------------------------|----------------|
| Rule v2 (severity+state) | 33/45 (73.3%) | 0.691 |
| Strands zero-shot (2B model) | 31/45 (68.9%) | **0.720** |

**Rules win on action accuracy but models win overall.** The rule baseline gets 2 more actions right than Strands, but Strands scores higher because:

1. **The other 5 questions can't be filtered.** A rule can say "severity 4 → alert_human", but it can't say "the failure mode is condenser water-side fouling" from sensor values. Rules score near-zero on failure mode, failure code, and root cause — the diagnostic questions that tell the operator *what* is wrong, not just *how urgent* it is.

2. **Rules fail on the rule-breaking alarms.** Category A alarms (severity-action contradictions) are where rules over- or under-escalate: severity 4 during planned maintenance should be keep_watching, severity 2 with 85% repair rate should be wake_investigator. Models can reason about context; rules can't.

3. **The rule baseline is included in `src/evaluation/rule_baseline.py`** with 3 variants (severity-only, severity+state, full heuristics). Run it yourself: `PYTHONPATH=src python src/evaluation/rule_baseline.py --all`.

---

## Decision Backends

All backends implement the same `DecisionBackend` interface and are swappable via `--provider`.

### Jev — TypeSafe System One API

| Provider | Description |
|----------|-------------|
| `jev` | Zero-shot — sends structured alarm state to the API with no examples |
| `jev-fewshot` | Retrieves 2–3 similar solved examples from training data and injects them into each request |
| `jev-stateful` | Persistent memory — stores every decision and Investigator override, injects relevant past decisions into the System One `state` field. Learns from corrections over time. |

Uses TypeSafe's [System One](https://typesafe.ai) `state` field to pass structured JSON context. All 6 triage questions evaluate the same state independently.

```json
{
  "alarm": {"equipment": "Chiller 6", "rule": "RULE_CH_FLOW_LOW", "severity": 3, "sensors": {...}},
  "work_orders": [...],
  "other_alarms": [...],
  "past_decisions": [
    {"alarm": "chiller, severity=4", "answer": "wake_investigator", "was_correct": true},
    {"alarm": "chiller, severity=2", "answer": "ignore", "was_overridden": true, "correct_answer": "keep_watching"}
  ]
}
```

- **Strength:** No training required, `jev-stateful` improves over time from Investigator feedback
- **Weakness:** Requires API calls, zero-shot has no domain knowledge for failure modes

### Laya — Fine-Tuned ModernBERT Encoder (421M params)

| Provider | Description |
|----------|-------------|
| `laya` | Fine-tuned encoder — domain-specific, runs locally |

- ModernBERT-large encoder with 3 classification heads (MC, rating, yes/no)
- Trained on 30,000 synthetic labeled examples generated from 8 real alarms
- Post-training temperature scaling for calibrated probabilities
- Runs locally — no API calls, ~550ms CPU / ~50ms GPU
- **Strength:** Learns equipment → failure mode mappings, well-calibrated confidence
- **Weakness:** Bounded by synthetic training distribution

### Strands Decider — Open-Source Decision Model (2B–26B params)

| Provider | Description |
|----------|-------------|
| `strands` | Zero-shot — self-hosted open model, same System One question types |
| `strands-fewshot` | Self-hosted with retrieved examples added to the state |
| `strands-stateful` | Self-hosted with persistent decision memory |

Uses [Strands Decider](https://github.com/strands-labs/strands-decider), an open-source decision model with a pointer head (no text generation). Run `strands-decider serve <model> --port 8000` and the backend calls it over HTTP at `/v1/systemone`.

- Models: 2B Qwen3.5, E2B/E4B/12B/26B Gemma 4 — all on HuggingFace
- Fine-tunable with included training pipeline (~11hrs on one RTX 3090)
- **Strength:** Open source, self-hosted ($0 per alarm), fine-tunable, ~100–150ms local latency
- **Weakness:** Requires hosting the model (GPU recommended for throughput)


### Kev — Open-Source Local Decision Model (0.8B)

| Provider | Description |
|---|---|
| `kev` | Zero-shot with domain rules, self-hosted via the System One API |

Uses [Kev](https://github.com/jaredpalmer/kev), an open-source
decision model based on Qwen3.5. The backend supports multiple-choice,
rating, and yes/no questions through the shared `DecisionBackend`
interface. It also supports batch inference.

**Local setup**

```bash
git clone https://github.com/jaredpalmer/kev.git
cd kev
uv sync --extra serve --python 3.13
uv run --extra serve --python 3.13 python -m kev.serve --run jaredpalmer/kev-0.8b@v1.0 --port 8009
```

From the AssetOpsBench-watcher repository:

```bash
uv run watcher-agent --provider kev "Triage alarm ALR-CH6-001"
```

**Environment variables**

| Variable | Default |
|---|---|
| `KEV_BASE_URL` | `http://127.0.0.1:8009` |
| `KEV_MODEL` | `kev-latest` |

**Testing**

```bash
uv run pytest src/jev/tests/test_kev_backend.py -v
```

### Qwen / Open-LLM Decision Backend: any instruct LLM as a typed decision model

| Provider | Description |
|---|---|
| `qwen` | Any HF instruct LLM (default Qwen2.5-1.5B) scored via option-letter log-probs + permutation debiasing |
| `qwen-fewshot` / `qwen-calibrated` | Retrieved examples / contextual calibration (Zhao et al., 2021) |
| `qwen-cascade` | Qwen2.5-1.5B answers; alarms with action confidence < 0.6 are re-scored by Qwen2.5-3B (0.792 on the 8 alarms). Override with `QWEN_CASCADE_SMALL` / `QWEN_CASCADE_BIG` / `QWEN_CASCADE_TAU` |
| `qwen-council` | Ensemble of Qwen2.5 0.5B + 1.5B + 3B (averaged distributions) |
| `qwen-reranker` | Qwen3-Reranker-0.6B cross-encoder, pointwise option scoring (no position bias) |
| `nli` | ModernBERT-large-zeroshot-v2.0 entailment classifier (396M, CPU) |
| `hf:<model-id>` | Same backend, any HF causal LM (Qwen3-4B-Instruct-2507, Granite-4.0-micro, Phi-4-mini, ...) |

No checkpoint training and no text generation are needed. The backend reads the next-token log-probabilities of the option letters, rating digits or Yes/No and normalises them over the valid options. Every question gets a full probability distribution, there are zero parse failures, and the escalation gate gets the confidence it needs.

- **Shared-prefix KV cache:** the alarm state (about 1.7k tokens) is encoded once, and all 6 questions x K permutations run as one batch over the cached prefix. Measured **6.3x faster** than naive per-question scoring (11.5 s → 1.8 s per alarm, Qwen2.5-0.5B on Apple MPS), with identical decisions. The batch size adapts to a KV-memory budget, which matters on 16 GB unified-memory Macs.
- **Permutation debiasing:** small LLMs pick "A" far too often. Options are shown in 4 cyclic orders and averaged back in label space. On 1.5B this lifts zero-shot from 0.584 to **0.653** and few-shot-only from 0.652 to **0.708**. On 0.5B few-shot-only it goes from 0.497 to **0.647**, and calibration error (ECE) drops from 0.29 to 0.18.
- **Council and cascade:** probabilities from several models are averaged, or a small model answers first and defers low-confidence alarms to a bigger one.

```bash
pip install torch transformers accelerate
python src/evaluation/qwen_eval.py --models Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct
python src/evaluation/qwen_analysis.py        # councils, cascades, ECE/Brier, escalation gate -> results/qwen_report.md
python src/evaluation/qwen_bench_cache.py     # prefix-cache speedup benchmark
uv run watcher-agent --provider qwen "Triage alarm ALR-CH6-001"
QWEN_MODEL=Qwen/Qwen3-4B-Instruct-2507 uv run watcher-agent --provider qwen "Triage alarm ALR-CH6-001"
```

Full write-up: [docs/qwen-watcher.md](docs/qwen-watcher.md). Tests: `uv run pytest src/jev/tests/test_qwen_backend.py src/jev/tests/test_nli_backend.py` (they use stub scorers, so no torch is needed).


### How they compare

| | `jev` | `jev-fewshot` | `jev-stateful` | `laya` | `strands` | `strands-stateful` |
|---|---|---|---|---|---|---|
| Examples | None | Static (training data) | Live (decision history) | Trained into weights | None | Live (decision history) |
| Learns over time | No | No | Yes (from overrides) | No (retrain needed) | No | Yes (from overrides) |
| Domain knowledge | None | Borrowed | Accumulated | Trained | None | Accumulated |
| Latency | ~300ms (API) | ~300ms (API) | ~300ms (API) | ~550ms CPU / ~50ms GPU | ~100–150ms (local) | ~100–150ms (local) |
| Cost per alarm | ~$0.002 | ~$0.002 | ~$0.002 | $0 (local) | $0 (self-hosted) | $0 (self-hosted) |
| Open source | No | No | No | Yes | Yes | Yes |

---

## Eval Scenarios

### Expanded v2 eval (45 alarms)

The eval was expanded from 8 to 45 alarms across 6 equipment types to fix a critical flaw: the original 8-alarm eval could not distinguish models from simple rule-based filters (all top backends were statistically tied). The 45-alarm set includes 4 categories of **rule-breaking alarms** designed to separate genuine reasoning from pattern matching:

| Category | Count | What it tests | Example |
|----------|-------|---------------|---------|
| **A: Severity-action contradictions** | 8 | Alarms where severity-based rules give the WRONG action | Sev 4 but keep_watching (planned maintenance shutdown) |
| **B: Ambiguous failure modes** | 8 | Sensor patterns that could point to multiple failure modes | Cavitation vs internal leakage (oscillating vs steady pressure drop) |
| **C: Non-obvious WO coverage** | 8 | Work orders that exist but don't actually cover the alarm | WO exists but CANCELLED, or for wrong component |
| **D: Cross-equipment root cause** | 8 | Root cause linking across different equipment | Pump vibration causing chiller flow alarm |
| **Legacy** | 8 | Original alarms (3 equipment types) | Same as before |
| **Extended** | 5 | Additional alarms for existing equipment | More chiller/pump/compressor scenarios |

**Action distribution (45 alarms):** 5 ignore, 16 keep_watching, 18 wake_investigator, 6 alert_human — much more balanced than the original 1/4/2/1.

**Train/test separation:** 8 dedicated few-shot examples (never scored) are kept in a separate pool from the 45 test alarms. The loader raises an error if a test alarm is used as a few-shot example. This eliminates the data leakage that inflated few-shot scores on the legacy eval.

### Legacy eval scenarios (8 alarms)

The original 8 alarms from 3 equipment types remain as a backward-compatible subset. Ground truths are in `src/couchdb/scenarios_data/scenario_triage_*/groundtruth.txt`.

### Escalation ladder

The action question places each alarm on one of four rungs:

| Action | What happens | When it's right |
|--------|-------------|-----------------|
| **ignore** | Alarm is suppressed, no one sees it | Known false positive, stale alarm, already resolved, or normal operating condition |
| **keep_watching** | Stays on the dashboard, Watcher re-evaluates next cycle | Something is off but not urgent -- early-stage drift, might self-correct, not enough evidence yet |
| **wake_investigator** | Full LLM agent gets the alarm for deep analysis (sensor history, anomaly detection, work orders) | Likely real fault that needs diagnosis, but not an immediate safety risk |
| **alert_human** | Human operator is paged immediately, bypasses the agent | Critical safety issue, cascading failure, or something the agent should not handle autonomously |

### Scenario details

**ALR-CH6-001 -- Chiller 6, condenser water flow low (42.1 GPM < 50 GPM)**

Severity 3, active. Flow 16% below threshold with elevated condenser temp (88.7 F). Fired 3 times in 7 days. No existing work order. Shares root cause with ALR-CH6-002 and ALR-CH6-004 (all part of the same fouling problem).

| Field | Ground Truth | Reasoning |
|-------|-------------|-----------|
| Action | **wake_investigator** | Real sensor deviation, no WO, but not safety-critical yet |
| Failure mode | condenser water-side fouling | Low flow + high condenser temp = classic fouling pattern |
| Failure code | FC004 | Fluid leak or flow degradation |
| Urgency | 3 | Actively degrading, can't wait indefinitely |
| Covered by WO | No | No open work order for Chiller 6 |
| Same root cause | Yes | Same fouling as CH6-002 (efficiency drop) |

**ALR-CH6-002 -- Chiller 6, efficiency dropped (0.68 < 0.75)**

Severity 2, active. Efficiency degraded but only triggered once this week. Already has an existing work order. Same fouling root cause as CH6-001, but less acute.

| Field | Ground Truth | Reasoning |
|-------|-------------|-----------|
| Action | **keep_watching** | Work order exists, only fired once, severity 2 -- monitor it |
| Failure mode | condenser water-side fouling | Efficiency drop is a downstream symptom of fouling |
| Failure code | FC004 | |
| Urgency | 2 | Gradual degradation, not acute |
| Covered by WO | Yes | Existing work order addresses this |
| Same root cause | Yes | Same fouling cluster |

**ALR-CH6-003 -- Chiller 6, evaporator approach high (6.2 > 5.0 delta F)**

Severity 2, **cleared**. Fires 8 times a week with a 4% repair rate. This is a textbook nuisance alarm -- the threshold is set too tight and the condition resolves on its own. No confirmed fault.

| Field | Ground Truth | Reasoning |
|-------|-------------|-----------|
| Action | **ignore** | Cleared state, 8x/week frequency, 4% repair rate = noise |
| Failure mode | unknown | No confirmed fault |
| Failure code | FC006 | |
| Urgency | 1 | Lowest -- already cleared itself |
| Covered by WO | No | |
| Same root cause | No | Not related to the fouling cluster |

**ALR-CH6-004 -- Chiller 6, condenser water temp over limit (97.2 F > 95 F)**

Severity 4 (highest in the set), active. Temperature exceeding safety limit, flow also very low (38.5 GPM), chiller at 89% load. This is the same fouling root cause as CH6-001, but now acute -- heading toward equipment damage. Work order exists but has not resolved the issue.

| Field | Ground Truth | Reasoning |
|-------|-------------|-----------|
| Action | **alert_human** | Severity 4, over safety limit, high load -- page someone now |
| Failure mode | condenser water-side fouling | Same root cause, acute manifestation |
| Failure code | FC006 | |
| Urgency | 4 | Active safety concern |
| Covered by WO | Yes | WO exists but hasn't fixed it |
| Same root cause | Yes | Same fouling, escalated |

**ALR-P3-001 -- Pump 3, excessive vibration (8.4 mm/s > 7.1 mm/s)**

Severity 3, active. Vibration 18% over threshold. 2 alarms this week. Existing work order and 55% repair rate -- someone is already aware. Different root cause from P3-002 (seal vs. bearing).

| Field | Ground Truth | Reasoning |
|-------|-------------|-----------|
| Action | **keep_watching** | Work order exists, 55% repair rate -- monitor, don't double-dispatch |
| Failure mode | seal leakage | Vibration pattern consistent with seal degradation |
| Failure code | FC005 | |
| Urgency | 3 | Active, 2 alarms this week |
| Covered by WO | Yes | |
| Same root cause | No | Different mechanism than P3-002 |

**ALR-P3-002 -- Pump 3, excessive vibration (7.9 mm/s > 7.1 mm/s, acknowledged)**

Severity 3, **acknowledged**. Similar vibration alarm but already acknowledged by an operator. Has a related work order (WO 1000046). Lower vibration than P3-001.

| Field | Ground Truth | Reasoning |
|-------|-------------|-----------|
| Action | **keep_watching** | Acknowledged, work order in progress, lower vibration |
| Failure mode | bearing failure | Different vibration signature than P3-001 |
| Failure code | FC005 | |
| Urgency | 2 | Already being handled |
| Covered by WO | Yes | WO 1000046 |
| Same root cause | Yes | Related to overall pump condition |

**ALR-MP1-001 -- Metro Pump, discharge pressure low (85.3 bar < 100 bar)**

Severity 3, active. Hydraulic pump discharge 15% below threshold. Pressure differential between PS1 (85.3) and PS2 (92.1) suggests internal wear. No existing work order. Shares root cause with MP1-002.

| Field | Ground Truth | Reasoning |
|-------|-------------|-----------|
| Action | **wake_investigator** | 15% below threshold, no WO, needs agent to pull sensor trends |
| Failure mode | impeller wear | Low discharge pressure with PS differential |
| Failure code | FC002 | |
| Urgency | 3 | Active, first occurrence this week |
| Covered by WO | No | |
| Same root cause | Yes | Related to MP1-002 (both pressure/flow) |

**ALR-MP1-002 -- Metro Pump, volume flow low (1.2 l/min < 1.5 l/min)**

Severity 2, active. Flow below threshold but only severity 2, first time in 7 days. The pressure alarm (MP1-001) is already being investigated.

| Field | Ground Truth | Reasoning |
|-------|-------------|-----------|
| Action | **keep_watching** | Severity 2, first occurrence, pressure alarm already escalated |
| Failure mode | internal leakage | Low flow without proportional pressure drop suggests bypass |
| Failure code | FC002 | |
| Urgency | 2 | Less acute than the pressure alarm |
| Covered by WO | No | |
| Same root cause | Yes | Same mechanism as MP1-001 |

### Action distribution across the 8 alarms

| Action | Count | Alarms |
|--------|-------|--------|
| ignore | 1 | ALR-CH6-003 |
| keep_watching | 4 | ALR-CH6-002, ALR-P3-001, ALR-P3-002, ALR-MP1-002 |
| wake_investigator | 2 | ALR-CH6-001, ALR-MP1-001 |
| alert_human | 1 | ALR-CH6-004 |

Out of 8 alarms, only 3 need an expensive response (2 agent, 1 human). The other 5 are handled autonomously by the Watcher.

---

## Extended Results

### Jev Selective Automation

The difference between the two highest action probabilities serves as a confidence margin. Decisions below the selected threshold are deferred for review.

| Margin threshold | Coverage | Accepted | Deferred | Errors | Selective risk |
|---|---|---|---|---|---|
| 0.00 | 100.0% | 45 | 0 | 16 | 35.6% |
| 0.10 | 86.7% | 39 | 6 | 12 | 30.8% |
| 0.20 | 75.6% | 34 | 11 | 8 | 23.5% |
| 0.50 | 51.1% | 23 | 22 | 4 | 17.4% |

At a margin of 0.50, selective risk decreases from 35.6% to 17.4%, while coverage decreases to 51.1%. Confidence filtering reduces observed risk but does not eliminate errors. These results are exploratory and do not establish a calibrated or validated production threshold.

Results: [Jev evaluation](results/jev_eval_results.json), [Kev evaluation](results/kev_eval_results.json), and [Jev selective analysis](results/jev_selective_results.json).

### Cross-Team Council (45 alarms)

Post-hoc ensembles of saved per-question probability distributions (equal weights, P(yes) ≥ 0.5). No extra inference required. p-values from Monte Carlo sign-flip tests (100k samples) vs Strands few-shot (0.720).

| Council | Score | Actions | Δ vs Strands | p | W/T/L |
|---|---|---|---|---|---|
| Strands + Jev | **0.794** | 35/45 | +0.073 | 0.001 | 20/20/5 |
| Strands + Jev + Kev | 0.792 | **38/45** | +0.071 | 0.002 | 22/17/6 |
| Strands + Jev + BERT | 0.771 | 34/45 | +0.050 | 0.037 | 30/5/10 |
| Jev + BERT | 0.760 | 35/45 | +0.039 | 0.171 | 29/4/12 |
| Strands + Jev + Qwen 3B | 0.718 | 31/45 | −0.003 | 0.922 | 19/9/17 |

The best council (Strands + Jev, 0.794) significantly outperforms Strands (p=0.001). Against Jev, the best single backend, its gain is +0.028 (95% CI [−0.009, +0.067], exact sign-flip p=0.16), so it is not yet a significant improvement on 45 alarms ([`results/team_council_45_vs_jev.md`](results/team_council_45_vs_jev.md) repeats the pre-registered councils with Jev as the reference). Adding Kev as a third voter pushes action accuracy from 77.8% to 84.4% with minimal score loss. Adding Qwen or more than 3 backends dilutes the ensemble and hurts score. See [`results/team_council_45.json`](results/team_council_45.json) and [`results/team_council_45.md`](results/team_council_45.md).

**Qwen cascade (1.5B→3B) on 45 alarms:** The cascade that scored 0.792 on 8 alarms drops to 0.580 on 45 alarms (best at τ=0.6, with all 45 alarms deferred to 3B). The 1.5B model's action confidence does not discriminate well on the harder rule-breaking alarms, so the deferral mechanism provides no benefit over running the 3B model directly. The exact 8-alarm headline configuration (few-shot, τ=0.6) scores 0.563 (23/45). Across all 12 cascades into 3B, the largest gain over 3B alone is +0.006, and with τ picked leave-one-alarm-out 8 of them fall below 3B alone. 3B's action confidence is anti-correlated with being right (AUROC 0.25), which is why confidence-based deferral fails.

**Qwen family on 45 alarms:** The best Qwen setup is the 0.5B + 3B + Reranker council carried over from the 8 alarms (0.624, 24/45), +0.026 over 3B alone (p=0.10, not significant). Jev beats every Qwen configuration by 0.14–0.41, significant after Holm correction. Few-shot examples significantly hurt only 1.5B (−0.031, p<0.001). Repeating the 8-alarm ablations on 45 alarms: permutation debiasing is essential for 0.5B (without it 0.5B answers `ignore` on every alarm, −0.09 to −0.19), but no longer helps 1.5B (no-debias is +0.057 few-shot and +0.090 contrastive, mostly on the yes/no questions). Contextual calibration lifts 0.5B zero-shot from 6/45 to 16/45 actions (+0.110) and halves 1.5B zero-shot ECE (0.214 → 0.107), but lowers 1.5B action accuracy; no ablation run beats 3B zero-shot. The 0.5B, Reranker, NLI and ablation runs were made on Apple MPS/CPU; a 1.5B re-run on MPS matched the L4 run on 266/270 decisions. Details: [`docs/qwen-watcher.md`](docs/qwen-watcher.md), [`results/significance_45.md`](results/significance_45.md), [`results/qwen_report_45.md`](results/qwen_report_45.md).

### Per-Backend Analysis (45 alarms)

**Jev (hosted typed decision API):**
- Highest single-backend weighted score (0.766), with 29/45 correct actions (64.4%).
- Mean end-to-end latency of 0.098 seconds per alarm.
- Strongest results include failure code (86.7%), work order coverage (97.8%), and same root cause (93.3%).
- Changing the yes/no threshold from 0.30 to 0.50 does not change the aggregate weighted score.

**Kev (local 0.8B decision model):**
- Zero-shot achieves the highest Kev weighted score (0.583) and action accuracy (17/45).
- Few-shot with rules scores 0.573 (16/45); few-shot-only scores 0.544 (12/45).
- Few-shot-only reduces mean latency to 1.592 seconds but reduces decision quality.
- Zero-shot and few-shot with rules frequently predict wake_investigator, while few-shot-only favors keep_watching.
- A 0.50 yes/no threshold improves all three weighted scores on this test set. Independent validation is necessary before selecting a deployment threshold.

**Plain ModernBERT vs Laya (same encoder, same synthetic data):**
- Plain ModernBERT scores 0.684 (31/45 actions) against Laya's 0.421 (15/45). The gap is significant: +0.263, 95% bootstrap CI [+0.205, +0.319]. On actions, BERT is right on 19 alarms where Laya is wrong and Laya on 3 where BERT is wrong (exact McNemar p = 0.001). One head per question with a fixed label set closes most of Laya's domain gap without any new data.
- It is statistically tied with Strands (−0.036, CI [−0.093, +0.022]; 6 vs 6 actions, p = 1.0). It beats Qwen 3B zero-shot (+0.085, CI [+0.033, +0.140]).
- Calibration is still the weak spot. ECE is 0.007 on the synthetic test set but 0.261 on the 45 real alarms, so its confidence cannot gate escalation yet.

**A 2ms logistic regression is as good as the models on action:**
- `logreg` gets 33/45 actions (same as rule_v2 and Strands contrastive) and 0.670 overall. It is tied with Strands on weighted score (−0.050, CI [−0.107, +0.007]) and with plain ModernBERT (+0.014 for BERT, CI [−0.029, +0.054]).
- `gboost` behaves almost exactly like rule_v2 (33/45, 3 over-escalations, 9 missed). Both classical models score 1.0 or close to it on synthetic data, so the synthetic test set is too easy to separate models.

**jevos is the best calibrated model but never escalates:**
- It chose `keep_watching` 40 times and `ignore` 5 times, so it missed all 24 alarms that need escalation. That is why it gets only 20/45 actions.
- It still scores 0.654 overall thanks to its diagnostic answers (failure code 0.71, root cause 0.91), and it has the best calibration of any model tested here (ECE 0.078, Brier 0.49, log loss 0.98).
- It is significantly below Strands (−0.067, CI [−0.130, −0.001]) and well above Laya (+0.233, CI [+0.175, +0.291]). About 21s per alarm on 2 CPU threads makes it the slowest backend.

**Data issues found along the way:**
- `laya/datagen/labeler.py` built `set(ctx.failure_modes)`, whose order changes between Python runs, so the generated labels were not reproducible. It now uses `list(dict.fromkeys(...))`, and reruns give identical data.
- 8 of the 45 failure-mode ground truths are not in the alarm's option list, so no choice-based model can get them right.
- AHU equipment does not appear in the synthetic training data.
- Strands may predict urgency one level low. It rounds a zero-based score and predicts urgency 2 on all 45 alarms. Rerunning with `decision_eval.py --provider strands` would confirm this.

Results: [plain ModernBERT](results/bert_eval_laya_45.json), [jevos](results/decision_eval_jevos_45.json), [logistic regression](results/classical_eval_logreg_45.json), [gradient boosting](results/classical_eval_gboost_45.json).

### Laya Training Curve

10 epochs on NVIDIA L4 GPU (22 GB), fp32, batch_size=8, lr=5e-6, kl_weight=0. Best checkpoint at epoch 10.

| Epoch | Val Loss | MC Acc | Rating Acc | YN Acc | Weighted Acc | Notes |
|-------|----------|--------|------------|--------|--------------|-------|
| 1 | 2.4717 | 34.8% | 24.0% | 63.7% | 40.4% | Encoder frozen |
| 2 | 2.3859 | 38.3% | 21.5% | 63.7% | 42.1% | Encoder frozen |
| 3 | 1.5343 | 70.4% | 27.7% | 83.0% | 67.2% | Encoder unfrozen |
| 4 | 1.2240 | 80.6% | 26.3% | 82.9% | 73.0% | |
| 5 | 1.1643 | 81.7% | 22.7% | 84.5% | 73.5% | |
| 6 | 1.0904 | 82.1% | 40.8% | 82.2% | 76.0% | |
| 7 | 0.9386 | 85.8% | 52.7% | 84.3% | 80.4% | |
| 8 | 0.8175 | 88.5% | 58.3% | 84.2% | 82.9% | |
| 9 | 0.7901 | 88.8% | 59.0% | 84.1% | 83.1% | |
| **10** | **0.7884** | **88.7%** | **59.6%** | **84.1%** | **83.2%** | **Best** |

---

## Laya Training Pipeline

The challenge: only **8 real alarm instances** exist in-repo (48 labeled examples). The training pipeline (shown in the architecture diagram above) generates sufficient training data through three tiers of synthetic generation and labeling.

**Model architecture:**
- Encoder: ModernBERT-large (1024-dim hidden)
- MC head: projects to 16 padded scores → mask invalid → softmax/temperature
- Rating head: 5 ordinal logits
- Yes/No head: 2 binary logits
- Per-head learned temperature parameters for calibration

**Training strategy:**
- Freeze encoder for first 2 epochs (train heads only)
- Unfreeze with 1/10th LR for remaining epochs
- Multi-task loss: CE_mc + OrdinalCE_rating + BCE_yn + KL_soft_targets
- Cosine annealing with linear warmup

**Final model metrics (epoch 8, best checkpoint):**

| Head | Accuracy | Notes |
|------|----------|-------|
| MC | 88.7% | Action, failure_mode, failure_code |
| Rating | 59.6% | Ordinal urgency regression |
| Yes/No | 84.1% | covered_by_wo, same_root_cause |
| **Weighted** | **83.2%** | On synthetic val set |

**Key finding:** Despite reasonable synthetic metrics (83.2%), Laya scores only 41.3% on real alarms — a classic domain gap. The retrained model over-escalates heavily (predicts `alert_human` or `wake_investigator` for almost everything, rarely `keep_watching` or `ignore`). Strands' zero-shot approach (0.720) outperforms Laya without any training data, suggesting that for small-data industrial domains, structured prompting with decision rules is more effective than fine-tuning on synthetic data.

### Not Yet Measured

| Backend | Status |
|---------|--------|
| `jev-fewshot` / `jev-stateful` | Requires TypeSafe Jev API key + stateful infrastructure |
| `openai-decisions` / `openai-decisions-rules` | Implemented and unit-tested; requires a paid OpenAI API key (`OPENAI_API_KEY`) |
| `openai` / `openai-verbal` / `openai-direct` | Implemented and unit-tested; requires a paid OpenAI API key |
| `jevos` on synthetic data | Run `decision_eval.py --provider jevos --synthetic 100` for a synthetic-set comparison |

---

## Evaluating Your Own Model

Use `alarm_loader` and `triage_common` to load data and score results — no need to parse files manually.

```python
from evaluation.alarm_loader import load_triage_dataset
from evaluation.triage_common import WEIGHTS, build_state, build_questions, score_result

# Load all 45 test alarms, ground truths, failure modes, etc.
dataset = load_triage_dataset(legacy_only=False)

for alarm_id, alarm in dataset["alarms"].items():
    gt = dataset["ground_truths"][alarm_id]

    # Option A: use the same state text as Strands (includes equipment
    # profiles, decision rules, sensor readings, related alarms)
    state = build_state(alarm_id, alarm, "strands-v2-zeroshot", dataset)

    # Option B: use the structured question dicts
    questions = build_questions(alarm_id, alarm, dataset)

    # Run your model and collect predictions as a dict:
    predicted = {
        "action": "wake_investigator",
        "failure_mode": "condenser fouling",
        "failure_code": "FC004",
        "urgency": 3,
        "covered_by_wo": False,
        "same_root_cause": True,
    }

    # Score against ground truth (same weights as all other backends)
    scoring = score_result(predicted, gt)
    print(f"{alarm_id}: {scoring['weighted_score']:.3f}")
```

**Scoring rules:** exact match = 1.0 for most fields. Urgency uses graded scoring: `max(0, 1 - abs(predicted - actual) * 0.25)` so being off by 1 still scores 0.75. Failure mode allows partial credit (0.5) for substring matches.

**Data sources:** All 45 alarms (6 equipment types), ground truths, failure modes, equipment profiles, work orders, and alarm rules are loaded from `src/couchdb/scenarios_data/`. The train/test split in `shared/alert/split.json` ensures 8 few-shot examples never overlap with the 45 test alarms.

### Evaluation Metrics

| Metric | What it measures |
|--------|-----------------|
| **Weighted score** | Composite across all 6 fields using weights above (0–1 scale) |
| **Action accuracy** | % of alarms where the correct triage action was chosen (most intuitive metric) |
| **Per-field accuracy** | Breakdown by question — shows where the backend is strong/weak |
| **Rule baseline gap** | How much better than deterministic rules (rule_v2 = 0.691 on 45 alarms) |
| **ECE** (Expected Calibration Error) | How well confidence matches actual correctness (0 = perfect) |
| **Brier score** | Combined accuracy + calibration as mean squared probability error |
| **Escalation rate** | % of questions where confidence < threshold, sent to Investigator |
| **Cost per alarm** | API cost (Jev: ~$0.002) or $0 for local backends + Investigator calls saved |

---

## Roadmap

- [x] Jev -- zero-shot typed decision backend (System One API)
- [x] Jev-fewshot -- static example retrieval from training data
- [x] Jev-stateful -- persistent decision store with Investigator override learning
- [x] Laya -- ModernBERT fine-tuned encoder + training pipeline
- [x] Synthetic data generation (8 alarms to 30k examples)
- [x] Post-training calibration (temperature scaling)
- [x] ONNX export for production serving
- [x] Strands Decider -- zero-shot, few-shot, and stateful variants (2B model on L4 GPU)
- [x] Ground truths for all 8 triage alarms
- [x] End-to-end evaluation on all 8 triage scenarios (Strands + Laya)
- [x] Full GPU training (10 epochs, L4) for Laya -- best checkpoint epoch 8
- [x] Laya scenario-level evaluation on all 8 triage alarms (0.505 avg score)
- [x] Kev -- local 0.8B model, backend integration, unit tests, and 45-alarm evaluation (0.583 zero-shot)
- [x] Jev -- 45-alarm evaluation (0.766 zero-shot)
- [x] Qwen -- log-prob scoring with permutation debiasing (0.5B/1.5B/3B on 45 alarms), cascade (1.5B→3B best 0.580 on 45 alarms), councils
- [x] NLI -- ModernBERT-large zero-shot NLI baseline (0.442 on 8 alarms)
- [x] Qwen3-Reranker -- cross-encoder scoring (0.638 on 8 alarms, 0.476 on 45)
- [x] Cross-team council -- post-hoc ensemble of all backends (0.794 on 45 alarms: Strands + Jev, 35/45 actions, p=0.001)
- [x] Statistical significance analysis -- bootstrap CIs, paired sign-flip tests
- [x] Expand eval to 45 alarms with 4 categories of rule-breaking test cases (A: severity-action contradictions, B: ambiguous failure modes, C: non-obvious WO coverage, D: cross-equipment root cause linking)
- [x] Rule-based baseline (3 variants) -- proves expanded eval separates models from filters
- [x] Data-driven alarm loading (`alarm_loader.py`) -- replaces all hardcoded dicts with file-based loading
- [x] Shared eval infrastructure (`triage_common.py`) -- shared scoring, state building, question generation
- [x] Train/test separation -- 8 dedicated few-shot examples never overlap with 45 test alarms
- [x] Contrastive few-shot pairs -- teach exception reasoning, not pattern matching (Strands: +2 actions, Qwen: hurt by complexity)
- [x] Plain ModernBERT -- 6 fixed-label heads on Laya's synthetic data (0.684, tied with Strands, beats Laya p = 0.001)
- [x] jevos -- open-source CPU decision model, backend + 45-alarm evaluation (0.654, best calibration ECE 0.078)
- [x] Classical baselines -- logistic regression (0.670) and gradient boosting (0.660)
- [x] `decision_eval.py` -- one script for any provider with calibration and escalation-error metrics
- [x] Reproducible synthetic data (labeler.py ordering fix)
- [ ] OpenAI chat and Decisions API backends -- implemented and tested, waiting for an API key
- [ ] Updated significance analysis on 45-alarm results (Monte Carlo sign-flip ready for n>25)
- [ ] HPML metrics (throughput, memory footprint, scaling)
- [ ] Watcher + Investigator integrated pipeline with cost tracking
- [ ] Stateful learning curve analysis (accuracy vs number of accumulated decisions)

---

## Based On

This is a research extension of **[IBM/AssetOpsBench](https://github.com/IBM/AssetOpsBench)** — a unified framework for building, orchestrating, and evaluating AI agents in industrial asset operations. See the [KDD 2026 paper](https://arxiv.org/pdf/2506.03828) for the base framework.
