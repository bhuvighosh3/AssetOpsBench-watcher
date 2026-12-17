---
theme: default
colorSchema: light
title: 'Fast Alarm Triage with Typed Decision Models'
fonts:
  sans: 'Times New Roman'
  serif: 'Times New Roman'
  provider: none
highlighter: shiki
drawings:
  persist: false
transition: slide-left
mdc: true
---

<div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;background:linear-gradient(135deg, #0f2b46 0%, #1a4a6e 50%, #006EB8 100%);padding:2rem">

<div style="background:rgba(255,255,255,0.95);border:none;border-radius:14px;padding:2.2rem 3.5rem;text-align:center;box-shadow:0 8px 32px rgba(0,0,0,0.2)">

<div style="font-size:2.4rem;font-weight:700;color:#0f2b46;line-height:1.1;font-family:'Times New Roman',serif">Fast Alarm Triage with<br/>Typed Decision Models</div>

<div style="margin-top:0.8rem;font-size:1rem;font-weight:600;color:#006EB8;letter-spacing:0.03em;font-family:'Times New Roman',serif">The Watcher — Sub-second industrial alarm triage at near-$0/alarm</div>

<div style="margin-top:0.8rem;width:80px;height:3px;background:linear-gradient(90deg, #0f2b46, #006EB8);border-radius:2px;margin-left:auto;margin-right:auto"></div>

<div style="margin-top:0.8rem;font-size:0.85rem;color:#555;line-height:1.6;font-style:italic;font-family:'Times New Roman',serif">0.794 weighted score (35/45 actions) via post-hoc council<br/>15% above rule baseline, 50–300x faster than LLM Investigator</div>

</div>

<div style="margin-top:1.5rem;background:rgba(255,255,255,0.15);border:1px solid rgba(255,255,255,0.3);border-radius:10px;padding:12px 28px;backdrop-filter:blur(4px)">
<div style="display:flex;gap:2.5rem;color:white;font-size:0.8rem;font-family:'Times New Roman',serif;justify-content:center">
<div><strong>Team 4</strong></div>
<div>Nitish Ramaraj (nr3061)</div>
<div>Gultaj Seyid (gs3511)</div>
<div>Amy Nyemah (ahn2126)</div>
<div>Bhuvi Ghosh (bpg2131)</div>
</div>
<div style="margin-top:6px;font-size:0.7rem;color:rgba(255,255,255,0.85);font-family:'Times New Roman',serif;text-align:center">COMS 6998 High Performance Machine Learning | Columbia University | Fall 2026</div>
<div style="margin-top:6px;font-size:0.65rem;color:rgba(255,255,255,0.7);font-family:'Times New Roman',serif;text-align:center">github.com/bhuvighosh3/AssetOpsBench-watcher</div>
</div>

</div>

---

# How we worked through the problem

## We followed the course workflow; each part of this talk covers some of its steps

<div style="display:grid;grid-template-columns:repeat(8,1fr);gap:8px;margin-top:14px">
<div style="text-align:center;padding:6px;background:#006EB8;color:white;border-radius:6px;font-size:0.55rem;font-weight:600">01<br/>Baseline</div>
<div style="text-align:center;padding:6px;background:#006EB8;color:white;border-radius:6px;font-size:0.55rem;font-weight:600">02<br/>Measure</div>
<div style="text-align:center;padding:6px;background:#006EB8;color:white;border-radius:6px;font-size:0.55rem;font-weight:600">03<br/>Bottleneck</div>
<div style="text-align:center;padding:6px;background:#006EB8;color:white;border-radius:6px;font-size:0.55rem;font-weight:600">04<br/>Hypothesis</div>
<div style="text-align:center;padding:6px;background:#006EB8;color:white;border-radius:6px;font-size:0.55rem;font-weight:600">05<br/>Optimize</div>
<div style="text-align:center;padding:6px;background:#006EB8;color:white;border-radius:6px;font-size:0.55rem;font-weight:600">06<br/>Re-measure</div>
<div style="text-align:center;padding:6px;background:#006EB8;color:white;border-radius:6px;font-size:0.55rem;font-weight:600">07<br/>Validate</div>
<div style="text-align:center;padding:6px;background:#006EB8;color:white;border-radius:6px;font-size:0.55rem;font-weight:600">08<br/>Explain</div>
</div>

<div style="display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:10px;margin-top:14px">
<div class="card" style="padding:8px 12px"><strong>Motivation & setup</strong><br/><span class="muted">Slides 3–5</span></div>
<div class="card" style="padding:8px 12px"><strong>Bottleneck & plan</strong><br/><span class="muted">Slides 6–9</span></div>
<div class="card" style="padding:8px 12px"><strong>Results & checks</strong><br/><span class="muted">Slides 10–15</span></div>
<div class="card" style="padding:8px 12px"><strong>Lessons & demo</strong><br/><span class="muted">Slides 16–21</span></div>
</div>

<div style="margin-top:14px;padding:10px 14px;background:#e0f0ff;border-radius:8px;border-left:3px solid #006EB8">

**Question:** Can typed decision models match LLM-quality alarm triage at 100x lower latency and $0 cost?

**Answer:** Yes — a Strands+Jev council scores **0.794** at ~0.2 s/alarm vs 5–30 s and $0.10–$0.50 for a full LLM Investigator.

</div>

---

# Problem Statement & Objective

<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:6px">

<div>

<div style="padding:10px 14px;background:#e0ecf5;border-radius:8px;border-left:4px solid #006EB8;margin-bottom:10px">
<div style="font-size:0.75rem;font-weight:700;color:#0f2b46;margin-bottom:4px">The problem</div>
<div style="font-size:0.62rem;line-height:1.4">

Industrial plants generate **hundreds of alarms daily**. Today every alarm is routed to an expensive **LLM Investigator** agent — **$0.10–$0.50/alarm**, **5–30 seconds** latency. A plant with 200 alarms/day spends **$20–100/day** and **1–2 hours** wall-clock. Most alarms are routine and don't need full LLM reasoning.

</div>
</div>

<div style="padding:10px 14px;background:#dceef9;border-radius:8px;border-left:4px solid #1565a8;margin-bottom:10px">
<div style="font-size:0.75rem;font-weight:700;color:#0f2b46;margin-bottom:4px">Our objective</div>
<div style="font-size:0.62rem;line-height:1.4">

**Sub-second triage at $0/alarm** using typed decision models. Answer all **6 structured questions** per alarm, and only escalate to the Investigator when confidence is low. Cut LLM costs by **60–90%**.

</div>
</div>

<div style="padding:10px 14px;background:#f1f5f9;border-radius:8px;border-left:4px solid #94a3b8">
<div style="font-size:0.75rem;font-weight:700;color:#0f2b46;margin-bottom:4px">Research question</div>
<div style="font-size:0.62rem;line-height:1.4">

Does domain-specific **fine-tuning** outperform **zero-shot typed prompting** for alarm triage, and does the confidence gap change escalation behavior?

</div>
</div>

</div>

<div>

<div style="padding:10px 14px;background:#0f2b46;border-radius:8px;margin-bottom:10px">
<div style="font-size:0.75rem;font-weight:700;color:white;margin-bottom:6px">Architecture</div>
<div style="font-size:0.6rem;color:#c5dced;line-height:1.6;font-family:'Fira Code',monospace">

Alarm → **Watcher** (typed decision, <1s, $0)<br/>
&nbsp;&nbsp;├─ confidence ≥ 0.5 → <span style="color:#7dd3fc">**resolve directly**</span><br/>
&nbsp;&nbsp;└─ confidence < 0.5 → <span style="color:#fbbf24">**escalate to Investigator**</span><br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(LLM, 5–30s, $0.10–$0.50)

</div>
</div>

<div style="padding:10px 14px;background:#e0ecf5;border-radius:8px">
<div style="font-size:0.75rem;font-weight:700;color:#0f2b46;margin-bottom:4px">The 6 triage questions</div>
<div style="font-size:0.58rem;line-height:1.5">

1. **Action** — ignore / keep_watching / wake_investigator / alert_human
2. **Failure mode** — equipment-specific root cause
3. **Failure code** — standardized FC001–FC010
4. **Urgency** — 1 (routine) to 5 (safety-critical)
5. **Covered by WO?** — is there an open work order?
6. **Same root cause?** — shared with another active alarm?

</div>
</div>

</div>

</div>

---

# AssetOpsBench: The Benchmark

<p style="font-size:0.62rem;margin-bottom:8px;line-height:1.4">

<strong>AssetOpsBench</strong> is an IBM benchmark for evaluating AI-driven industrial asset operations. We extended it with a <strong>45-alarm evaluation suite</strong>, a pluggable <strong>DecisionBackend</strong> interface, and <strong>10+ triage backends</strong> to benchmark fast alarm classification against full LLM reasoning.

</p>

<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px">

<div>

<div style="padding:10px 14px;background:#e0ecf5;border-radius:8px;border-left:4px solid #006EB8;margin-bottom:8px">
<div style="font-size:0.75rem;font-weight:700;color:#0f2b46;margin-bottom:4px">Dataset</div>
<div style="font-size:0.62rem;line-height:1.4">

**45 hand-labeled alarm scenarios** across **6 equipment types** (chillers, pumps, hydraulic pumps, AHUs, motors, compressors). **270 total questions** (6 per alarm). 30k synthetic training examples from 8 real alarms. Apache 2.0 licensed.

</div>
</div>

<div style="padding:10px 14px;background:#0f2b46;border-radius:8px">
<div style="font-size:0.75rem;font-weight:700;color:white;margin-bottom:6px">4 rule-breaking test categories</div>
<div style="font-size:0.58rem;line-height:1.5">

<div style="display:grid;grid-template-columns:auto 1fr;gap:4px 10px;color:#c5dced">
<span style="color:#7dd3fc;font-weight:700">A</span> <span><strong>Severity-action contradictions</strong> — high severity but correct action is "ignore"</span>
<span style="color:#7dd3fc;font-weight:700">B</span> <span><strong>Ambiguous failure modes</strong> — multiple plausible root causes</span>
<span style="color:#7dd3fc;font-weight:700">C</span> <span><strong>Non-obvious WO coverage</strong> — work order exists but doesn't cover this</span>
<span style="color:#7dd3fc;font-weight:700">D</span> <span><strong>Cross-equipment root cause</strong> — shared root cause across different equipment</span>
</div>

</div>
</div>

</div>

<div>

<div style="padding:10px 14px;background:#dceef9;border-radius:8px;border-left:4px solid #1565a8;margin-bottom:8px">
<div style="font-size:0.75rem;font-weight:700;color:#0f2b46;margin-bottom:6px">Scoring weights</div>
<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:5px">
<div style="text-align:center;padding:6px;background:white;border-radius:6px"><div style="font-size:0.85rem;font-weight:700;color:#006EB8">25%</div><div style="font-size:0.5rem;color:#666">Action</div></div>
<div style="text-align:center;padding:6px;background:white;border-radius:6px"><div style="font-size:0.85rem;font-weight:700;color:#006EB8">20%</div><div style="font-size:0.5rem;color:#666">Failure Mode</div></div>
<div style="text-align:center;padding:6px;background:white;border-radius:6px"><div style="font-size:0.85rem;font-weight:700;color:#006EB8">15%</div><div style="font-size:0.5rem;color:#666">Failure Code</div></div>
<div style="text-align:center;padding:6px;background:white;border-radius:6px"><div style="font-size:0.85rem;font-weight:700;color:#006EB8">15%</div><div style="font-size:0.5rem;color:#666">Urgency</div></div>
<div style="text-align:center;padding:6px;background:white;border-radius:6px"><div style="font-size:0.85rem;font-weight:700;color:#006EB8">15%</div><div style="font-size:0.5rem;color:#666">Covered by WO</div></div>
<div style="text-align:center;padding:6px;background:white;border-radius:6px"><div style="font-size:0.85rem;font-weight:700;color:#006EB8">10%</div><div style="font-size:0.5rem;color:#666">Root Cause</div></div>
</div>
</div>

<div style="padding:10px 14px;background:#f1f5f9;border-radius:8px;border-left:4px solid #94a3b8">
<div style="font-size:0.75rem;font-weight:700;color:#0f2b46;margin-bottom:4px">What we added to upstream</div>
<div style="font-size:0.6rem;line-height:1.45">

- **Watcher triage layer** with swappable backends
- **10+ decision backends** (API, open-source, fine-tuned, classical)
- **Evaluation framework:** `alarm_loader.py`, `triage_common.py`
- **45-alarm benchmark** with rule-breaking test cases (A–D)
- **DecisionBackend ABC** — plug in any model, get comparable results

</div>
</div>

</div>

</div>

---

# Model, Data & Hardware

## Everything needed to reproduce the baseline

<div style="font-size:0.55rem">

| Component | Details |
|---|---|
| **Dataset** | 45 hand-labeled alarms, 6 equipment types, 4 rule-breaking categories, 270 total questions |
| **Models** | Strands (2B), Jev (hosted API), Kev (0.8B), Laya (ModernBERT 421M), plain ModernBERT (395M), Qwen (1.5B–3B), jevos (OpenVINO int8), logistic regression, gradient boosting |
| **Framework** | PyTorch 2.x, HuggingFace Transformers, Strands SDK, OpenVINO, scikit-learn |
| **Hardware** | NVIDIA L4 GPU 22GB (GCE asia-northeast3), Apple M-series (Kev via MLX), Colab T4/CPU |
| **Baseline** | Rule-based triage: severity + equipment state → deterministic action mapping |
| **Changes** | Extended IBM/AssetOpsBench with 10+ decision backends, 45-alarm benchmark, shared eval framework |

</div>

<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:4px;font-size:0.52rem">

<div style="padding:6px 10px;background:#e0ecf5;border-radius:6px">

<div style="font-size:0.68rem;font-weight:700;color:#0f2b46;margin-bottom:2px">Backend types</div>

- **Typed decision** (Strands 2B, Kev 0.8B) — pointer-head
- **Hosted API** (Jev) — TypeSafe System One
- **Fine-tuned encoder** (Laya 421M) — 3 heads
- **Fixed-label encoder** (BERT 395M) — 6 heads
- **Off-the-shelf LLMs** (Qwen 1.5B–3B) — log-prob
- **Classical** (logreg, gboost) — hand-built features

</div>

<div style="padding:6px 10px;background:#e0f0ff;border-radius:8px;border-left:3px solid #006EB8">

<div style="font-size:0.68rem;font-weight:700;color:#0f2b46;margin-bottom:2px">Quickstart (10 min on L4)</div>

```bash
git clone https://github.com/bhuvighosh3/AssetOpsBench-watcher.git
cd AssetOpsBench-watcher && uv sync --group laya
PYTHONPATH=src python src/evaluation/strands_eval.py --all  # 0.720
PYTHONPATH=src python src/evaluation/rule_baseline.py --all # 0.691
```

</div>

</div>

---

# Baseline: Where the Time Goes

## Rules run in <1 ms but cannot answer 5 of 6 triage questions

<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:6px">

<div>

| Stage | Rule baseline | LLM Investigator |
|---|---|---|
| Alarm parsing | <1 ms | <1 ms |
| Decision inference | **<1 ms** | **5,000–30,000 ms** |
| Total | <1 ms | 5–30 s |
| Cost per alarm | $0 | $0.10–$0.50 |
| Questions answered | 1 of 6 | 6 of 6 |

<p class="muted" style="margin-top:4px">200 alarms/day = $20–100/day, 1–2 hrs wall-clock. Most are routine.</p>

</div>

<div>

### The gap

<div class="card" style="margin-top:4px;padding:8px 12px">

**Rules** score **0.691** but answer only action — **~0%** on failure mode, failure code, root cause. Models must fill the gap without the Investigator's latency.

</div>

<div class="card" style="margin-top:6px;border-left-color:#1565a8;background:#dceef9;padding:8px 12px">

**Opportunity:** Every backend produces a **probability distribution** per question — ensembled post-hoc at zero extra cost.

</div>

<div class="card" style="margin-top:6px;padding:8px 12px">

**Confidence-gated escalation:** Only send low-confidence alarms to the Investigator. Watcher resolves **60–90%** directly.

</div>

</div>

</div>

---

# The Bottleneck

## Inference latency and cost — not compute or memory bandwidth

| Backend | Latency/alarm | Bottleneck |
|---|---|---|
| Rule baseline | <1 ms | No diagnostic capability |
| **Strands** (2B, L4) | **~100 ms** | GPU memory (4 GB), acceptable |
| **Jev** (API) | **98 ms** | Network round-trip |
| Qwen (3B, L4) | ~600 ms | KV cache + 6 questions × 4 permutations |
| Kev (0.8B, local) | 1.6–4 s | Apple Silicon inference |
| jevos (CPU) | 21 s | CPU-only OpenVINO |
| LLM Investigator | 5–30 s | Full text generation + API cost |

<div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:10px">

<div class="card" style="padding:10px 14px">

**Qwen:** 85% of time in KV-cache allocation for the 24-permutation debiasing sweep (6 questions × 4 orders). Shared-prefix batching predicted to give ~6x speedup.

</div>

<div class="card" style="padding:10px 14px">

**Strands:** Memory-bound on the 2B model but fits in L4's 24 GB. Already at acceptable latency (~100 ms). No text generation — pointer-head architecture.

</div>

</div>

---

# Hypotheses and Optimizations

## Each change starts from the bottleneck and predicts a measurable effect

<div style="font-size:0.58rem">

| Hypothesis | Optimization | Predicted | Measured |
|---|---|---|---|
| Typed models can answer structured Qs without text generation | Replace LLM with pointer-head models (Strands 2B, Kev 0.8B) | Sub-second, $0 | Strands: ~100ms, $0; Kev: ~4s, $0 |
| Structured prompting with decision rules outperforms fine-tuning | Add equipment profiles + rules to zero-shot prompts (Strands) | Better generalization | **Strands 0.720 vs Laya 0.421** |
| Shared-prefix KV cache can batch all 6 questions | Encode alarm once, run all Qs as one batch | ~6x speedup | **6.3x** (11.5s → 1.8s) |
| Permutation debiasing removes position bias | Show options in 4 cyclic orders, average in label space | +10–15% score | +10% on 1.5B |
| Averaging probs across backends cancels errors | Post-hoc council: average saved probabilities | +5–10% over best single | **+0.028** (0.766 → 0.794) |
| Fine-tuning on synthetic data captures patterns | Fine-tune ModernBERT on 30k examples (Laya) | High accuracy on real | **Failed:** 83% synth → 33% real |
| Fixed-label heads close domain gap | Plain ModernBERT with one head per question | Better than Laya | **BERT 0.684 vs Laya 0.421** |
| Classical models match neural on action | Logistic regression / gboost on hand-built features | Competitive action acc | **logreg 33/45** (tied with rules) |

</div>

<div style="margin-top:6px;padding:6px 12px;background:#e0ecf5;border-radius:6px;border-left:3px solid #1a4a6e;font-size:0.6rem">

⚠️ Fine-tuning (Laya) turned out to be **wrong** — 83% synthetic accuracy collapsed to 33% on real alarms. Few-shot examples also **hurt** on the expanded 45-alarm eval.

</div>

---

# What Changed Before and After

## KV-cache batching gives 6.3x speedup; structured prompting beats fine-tuning by 71%

<div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:10px">

<div>

### Qwen KV-cache optimization

| | Before (naive) | After (shared-prefix) |
|---|---|---|
| Method | 24 separate forward passes | Encode alarm once, batch 24 suffixes |
| Latency (0.5B, MPS) | 11.5 s/alarm | **1.8 s/alarm** |
| **Speedup** | — | **6.3x** |

<p style="font-size:0.58rem;color:#666;margin-top:6px">Alarm context (~1,700 tokens) encoded once into KV cache. All 6 questions × 4 permutations reuse the cached prefix. Batch size adapts to KV-memory budget.</p>

### Permutation debiasing

Small LLMs exhibit strong position bias — the first option is chosen disproportionately. Showing options in 4 cyclic orders and averaging in label space removes this bias. Result: **+10% score on Qwen 1.5B**.

</div>

<div>

### Structured prompting vs fine-tuning

| | Laya (421M fine-tuned) | Strands (2B zero-shot) |
|---|---|---|
| Score | 0.421 | **0.720** |
| Actions | 15/45 (33%) | **31/45 (69%)** |
| Why | Synthetic→real domain gap | Decision rules in prompt |

<div class="card" style="margin-top:8px;padding:10px 14px">

**Key insight:** Decision rules + equipment profiles in the prompt provide domain knowledge that 30k synthetic training examples cannot capture. The 45-alarm eval was designed to expose this — it includes rule-breaking alarms where severity-based patterns give wrong answers.

</div>

</div>

</div>

---

# Results: Top-Line Leaderboard

## Strands+Jev council: 0.794 score, 35/45 actions — 15% above rule baseline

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

<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-top:4px">
<div style="text-align:center;padding:5px;background:#dceef9;border-radius:8px"><div style="font-size:0.9rem;font-weight:700;color:#1565a8">0.794</div><div class="muted" style="font-size:0.5rem">Best score (council)</div></div>
<div style="text-align:center;padding:5px;background:#dceef9;border-radius:8px"><div style="font-size:0.9rem;font-weight:700;color:#1565a8">84.4%</div><div class="muted" style="font-size:0.5rem">Best action acc (3-way)</div></div>
<div style="text-align:center;padding:5px;background:#dceef9;border-radius:8px"><div style="font-size:0.9rem;font-weight:700;color:#1565a8">p=0.001</div><div class="muted" style="font-size:0.5rem">Council vs Strands</div></div>
</div>

---

# Full Leaderboard: All 25 Backends

## 45-alarm eval — few-shot hurts Qwen, classical matches rules on action

<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:0px;font-size:0.44rem;line-height:1.1">

<div>

| # | Backend | Score | Actions |
|---|---|---|---|
| 1 | **Council: Strands+Jev** | **0.794** | 35/45 |
| 2 | Council: Strands+Jev+Kev | 0.792 | **38/45** |
| 3 | Jev zero-shot | 0.766 | 29/45 |
| 4 | Strands zero-shot | 0.720 | 31/45 |
| 5 | Strands few-shot | 0.720 | 31/45 |
| 6 | Rule baseline v2 | 0.691 | 33/45 |
| 7 | BERT (plain ModernBERT) | 0.684 | 31/45 |
| 8 | Logistic regression | 0.670 | 33/45 |
| 9 | Strands contrastive | 0.665 | 33/45 |
| 10 | Gradient boosting | 0.660 | 33/45 |
| 11 | jevos zero-shot | 0.654 | 20/45 |

</div>

<div>

| # | Backend | Score | Actions |
|---|---|---|---|
| 13 | Rule baseline v3 | 0.631 | 33/45 |
| 14 | Qwen 3B zero-shot | 0.599 | 25/45 |
| 15 | Qwen 3B few-shot | 0.591 | 22/45 |
| 16 | Kev zero-shot | 0.583 | 17/45 |
| 17 | Qwen 3B few-shot-only | 0.580 | 16/45 |
| 18 | Kev few-shot | 0.573 | 16/45 |
| 19 | Qwen 3B contrastive | 0.563 | 20/45 |
| 20 | Qwen 1.5B zero-shot | 0.562 | 25/45 |
| 21 | Qwen 1.5B few-shot-only | 0.562 | 16/45 |
| 22 | Kev few-shot-only | 0.544 | 12/45 |
| 23–25 | Qwen 1.5B few/contr, Laya | 0.421–0.531 | 15–22/45 |

</div>

</div>


---

# Correctness Validation

## Council score 0.794 exceeds rule baseline 0.691 — the improvement is statistically significant

| Check | Method | Result |
|---|---|---|
| Deterministic anchor | Rule baselines score exactly 33/45 on action across all runs | ✓ Pass |
| Statistical significance | Bootstrap CIs (10k) + Monte Carlo sign-flip (100k samples) | Council vs Strands: **p=0.001** |
| Cross-validation | Council selected via LOO on 8-alarm subset, validated on 45 | 0.794 on full set |
| Calibration | ECE measured for all backends on 45 real alarms | jevos: 0.078 (best), BERT: 0.261 |
| Fixed-label vs Laya | Plain BERT vs fine-tuned Laya, same architecture family | BERT 0.684 vs Laya 0.421, **p=0.001** |

<div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:10px">

<div class="card-green" style="padding:10px 14px">

**All 26 backends** scored against the same 45 hand-labeled ground truths using identical weights and scoring rules. Rule baselines serve as deterministic anchors — no randomness, same score every run.

</div>

<div class="card" style="padding:10px 14px">

**Council improvement:** +0.103 over rule baseline (0.691 → 0.794), with 95% bootstrap CI excluding zero. 20 wins, 20 ties, 5 losses vs best single backend.

</div>

</div>

---

# Selective Automation: Confidence Gating

## Only escalate alarms the Watcher is uncertain about — the hard cases

<div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:10px">

<div>

### How it works

1. Each backend produces a **probability distribution** per question
2. Compute **confidence margin** = P(top choice) − P(second choice)
3. If margin ≥ threshold → **resolve directly** (no LLM needed)
4. If margin < threshold → **escalate to Investigator**

### Jev selective analysis results

| Margin threshold | Coverage | Error rate |
|---|---|---|
| No filter (all) | 100% | 35.6% |
| ≥ 0.10 | 86.7% | 30.8% |
| ≥ 0.20 | 75.6% | 23.5% |
| **≥ 0.50** | **51.1%** | **17.4%** |

</div>

<div>

### The business case

<div class="card" style="margin-top:4px;padding:10px 14px">

At margin ≥ 0.50: the Watcher resolves **51% of alarms** with only **17.4% error** (down from 35.6%). The Investigator only sees the hard half.

</div>

<div style="margin-top:8px;padding:10px 14px;background:#dceef9;border-radius:8px;border-left:3px solid #1565a8">

**200 alarms/day at margin 0.50:**
- ~100 resolved by Watcher ($0, <1s each)
- ~100 escalated to Investigator ($10–50)
- **Total: $10–50/day** vs $20–100 without Watcher
- **50–60% cost reduction** with better error rate

</div>

<div class="card" style="margin-top:8px;padding:10px 14px">

**Not yet validated for production.** Selective analysis was run on Jev's probability distributions. Extending to Strands + council would improve coverage.

</div>

</div>

</div>

---

# Trade-offs: What Gained

## Each optimization and its measurable benefit

| Optimization | Gain | Evidence |
|---|---|---|
| **Strands zero-shot** | 0.720 score, $0 cost, ~100 ms | Best local backend; decision rules in prompt provide domain knowledge |
| **Jev API** | 0.766 score, 98 ms | Best single backend overall; TypeSafe hosted API |
| **Post-hoc council (Strands+Jev)** | 0.794 score, p=0.001 | Average saved probabilities — zero extra inference cost |
| **Shared-prefix KV cache** | 6.3x Qwen speedup (11.5s → 1.8s) | Encode alarm once, batch all 24 Q×permutation suffixes |
| **Permutation debiasing** | +10% score on Qwen 1.5B | 4 cyclic orders × 6 questions, average in label space |
| **Fixed-label heads (BERT)** | 0.684 score, ~90 ms | One head per question eliminates Laya's dynamic-option confusion |
| **Classical models** | 33/45 actions, 2 ms latency | Logistic regression ties rules on action; proves the floor |

<div style="margin-top:8px;padding:8px 14px;background:#dceef9;border-radius:6px;border-left:3px solid #1565a8;font-size:0.6rem">

**Models earn their keep on the 5 non-action diagnostic questions** (failure mode, failure code, urgency, WO coverage, root cause) that rules score near-zero on. Jev leads on failure code accuracy at **86.7%**.

</div>

---

# Trade-offs: What Cost

## Three optimizations that did not pay off

<div style="display:flex;flex-direction:column;gap:6px;margin-top:6px">

<div style="padding:8px 14px;background:#e8dff5;border-radius:8px;border-left:3px solid #5c2d91">
<div style="font-size:0.72rem;font-weight:700;color:#5c2d91;margin-bottom:2px">Fine-tuning on synthetic data (Laya)</div>
<div style="font-size:0.56rem">

**Gain:** 83.2% synthetic accuracy. **Cost:** Only **33.3%** real action accuracy. 30k synthetic examples from 8 alarms can't capture real diversity — rule-breaking cases where severity patterns give wrong answers.

</div>
</div>

<div style="padding:8px 14px;background:#e8dff5;border-radius:8px;border-left:3px solid #5c2d91">
<div style="font-size:0.72rem;font-weight:700;color:#5c2d91;margin-bottom:2px">Few-shot examples</div>
<div style="font-size:0.56rem">

**Gain:** +3% on 8-alarm eval. **Cost:** 0% on 45 alarms — few-shot **hurt** Qwen (22/45 vs 25/45). Few-shot demos patterns rule-breakers violate. Strands: 0.858 (8) → 0.720 (45).

</div>
</div>

<div style="padding:8px 14px;background:#e8dff5;border-radius:8px;border-left:3px solid #5c2d91">
<div style="font-size:0.72rem;font-weight:700;color:#5c2d91;margin-bottom:2px">Contrastive pairs & Qwen cascade</div>
<div style="font-size:0.56rem">

**Contrastive:** +2 actions but **hurt overall** (0.665 vs 0.720). **Cascade (1.5B→3B):** 0.792 (8) → 0.580 (45) — 1.5B can't tell easy from hard.

</div>

</div>

</div>

---

# Demo: A Real Alarm

## ALR-CH6-001 — Condenser water flow below threshold on Chiller 6

<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:6px">

<div>

### Alarm input

<div style="font-size:0.55rem;padding:8px 12px;background:#f1f5f9;border-radius:6px;font-family:'Fira Code',monospace;line-height:1.4">

**Alarm:** ALR-CH6-001<br/>
**Equipment:** Chiller 6 (centrifugal water-cooled)<br/>
**Description:** Condenser water flow below threshold (42.1 GPM < 50 GPM)<br/>
**Severity:** 3/5 &nbsp; **State:** active<br/>
**Sensors:** Flow: 42.1 GPM (normal: 50–80), Supply: 48.3°F, Condenser: 88.7°F, Load: 72.4%<br/>
**Other alarms:** ALR-CH6-002 (efficiency drop)<br/>
**Open WOs:** None for Chiller 6

</div>

<p class="muted" style="margin-top:4px;font-size:0.52rem">Category A alarm — severity 3 but correct action is wake_investigator, not alert_human. Rule baselines get this wrong.</p>

</div>

<div>

### Watcher output (Strands, 0.45s)

| Question | Prediction | Ground Truth | ✓ |
|---|---|---|---|
| Action | wake_investigator | wake_investigator | ✓ |
| Failure mode | condenser fouling | condenser fouling | ✓ |
| Failure code | FC004 | FC004 | ✓ |
| Urgency | 2 | 3 | ~ |
| Covered by WO? | No | No | ✓ |
| Same root cause? | Yes | Yes | ✓ |

<div style="margin-top:4px;font-size:0.55rem">

**Score: 0.963** — 5/6 exact match, urgency off by 1. Flow drop + rising condenser temp = classic fouling. Watcher IDs root cause, links ALR-CH6-002, flags investigation — under 1 second.

</div>

</div>

</div>

---

# Demo: End-to-End Flow

## Without the Watcher vs with the Watcher

<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:6px">

<div>

### Without Watcher

<div style="font-size:0.55rem;padding:8px 12px;background:#e8e0f5;border-radius:6px;border-left:3px solid #5c2d91;font-family:'Fira Code',monospace;line-height:1.5">

ALR-CH6-001 → Investigator (LLM)<br/>
&nbsp;&nbsp;15–30s, $0.10–0.50<br/>
&nbsp;&nbsp;→ "wake_investigator"<br/><br/>
ALR-CH6-002 → Investigator (LLM)<br/>
&nbsp;&nbsp;15–30s, $0.10–0.50<br/>
&nbsp;&nbsp;→ "keep_watching"<br/>
&nbsp;&nbsp;Doesn't know CH6-001 flagged<br/>
&nbsp;&nbsp;the same root cause

</div>

<div style="margin-top:4px;font-size:0.55rem">

**200 alarms/day:** $20–100/day, 1–2 hrs. Every alarm gets full LLM treatment.

</div>

</div>

<div>

### With Watcher

<div style="font-size:0.55rem;padding:8px 12px;background:#dceef9;border-radius:6px;border-left:3px solid #1565a8;font-family:'Fira Code',monospace;line-height:1.5">

ALR-CH6-001 → Watcher (0.8s, $0)<br/>
&nbsp;&nbsp;→ "wake_investigator" (conf: 0.82)<br/>
&nbsp;&nbsp;High confidence → resolve directly<br/><br/>
ALR-CH6-002 → Watcher (0.8s, $0)<br/>
&nbsp;&nbsp;→ "keep_watching" (conf: 0.91)<br/>
&nbsp;&nbsp;Knows same root cause as CH6-001<br/><br/>
ALR-CH6-003 → Watcher (0.8s, $0)<br/>
&nbsp;&nbsp;→ "ignore" (conf: 0.38)<br/>
&nbsp;&nbsp;Low conf → escalate to Investigator

</div>

<div style="margin-top:4px;font-size:0.55rem">

**200 alarms/day:** $2–10/day. Watcher resolves 60–90% directly. Investigator only sees hard cases.

</div>

</div>

</div>


---

# What Worked, and Why

## Four key findings from the 45-alarm evaluation

<div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:12px">

<div class="card-green" style="padding:12px 16px">

### Structured prompting > fine-tuning

Strands **0.720** vs Laya **0.421** in small-data regimes. Decision rules + equipment profiles in the prompt provide domain knowledge that 30k synthetic training examples cannot capture. Zero-shot beats 30k fine-tuned by **71%**.

</div>

<div class="card-green" style="padding:12px 16px">

### Post-hoc council is free and significant

Averaging saved probability distributions across Strands + Jev: **0.794**, **p=0.001** — zero extra inference. Adding Kev pushes action accuracy to **84.4%** (38/45). Council was selected via LOO on 8-alarm subset and validated on the full 45.

</div>

<div class="card-green" style="padding:12px 16px">

### A 2 ms logistic regression matches models on action

Logistic regression gets **33/45 actions** (tied with rule baseline) at **0.670 overall** with **2ms latency**. Models earn their keep on the 5 diagnostic questions that rules score near-zero on.

</div>

<div class="card-green" style="padding:12px 16px">

### Fixed-label heads close the domain gap

Plain ModernBERT (**0.684**, 31/45) is statistically tied with Strands and beats Laya at **p=0.001**. One head per question with fixed labels eliminates Laya's dynamic-option confusion. 90ms on a T4 GPU.

</div>

</div>

---

# What Did Not Work

## Three failed optimizations — negative results are instructive

<div style="display:flex;flex-direction:column;gap:6px;margin-top:6px">

<div style="padding:6px 14px;background:#e8dff5;border-radius:8px;border-left:3px solid #5c2d91">
<div style="font-size:0.72rem;font-weight:700;color:#5c2d91;margin-bottom:2px">Laya fine-tuning: synthetic-to-real domain gap</div>
<div style="font-size:0.56rem">

83% synthetic → **33% real action accuracy**. 30k examples from 8 alarms can't capture real diversity — rule-breaking cases (A–D) where severity patterns give wrong answers. **Lesson:** Don't fine-tune with <50 real examples.

</div>
</div>

<div style="padding:6px 14px;background:#e8dff5;border-radius:8px;border-left:3px solid #5c2d91">
<div style="font-size:0.72rem;font-weight:700;color:#5c2d91;margin-bottom:2px">Few-shot leakage inflated legacy eval</div>
<div style="font-size:0.56rem">

Strands: **0.858** (8 alarms) → **0.720** (45 alarms) after train/test split. Few-shot **hurt** Qwen (22/45 vs 25/45). **Lesson:** Don't add few-shot to rule-breaking benchmarks.

</div>
</div>

<div style="padding:6px 14px;background:#e8dff5;border-radius:8px;border-left:3px solid #5c2d91">
<div style="font-size:0.72rem;font-weight:700;color:#5c2d91;margin-bottom:2px">Qwen cascade (1.5B→3B) doesn't scale</div>
<div style="font-size:0.56rem">

**0.792** (8 alarms) → **0.580** (45 alarms). 1.5B confidence doesn't discriminate difficulty — confidently wrong on rule-breakers. **Lesson:** Don't cascade when the gating model can't tell easy from hard.

</div>
</div>

</div>

---

# Next Steps

<div style="display:grid;grid-template-columns:auto 1fr;gap:10px 18px;margin-top:16px;align-items:start">

<div style="background:#006EB8;color:white;width:32px;height:32px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:0.8rem">01</div>
<div><strong>Multi-site generalization</strong><br/><span class="muted">Train and evaluate across different plant types — refineries, power plants, water treatment</span></div>

<div style="background:#006EB8;color:white;width:32px;height:32px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:0.8rem">02</div>
<div><strong>Online learning from operator feedback</strong><br/><span class="muted">Update decision models as operators correct Watcher predictions over time</span></div>

<div style="background:#006EB8;color:white;width:32px;height:32px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:0.8rem">03</div>
<div><strong>Upstream contribution</strong><br/><span class="muted">Submit expanded 45-alarm benchmark + eval framework as PR to IBM/AssetOpsBench</span></div>

</div>

---

# Who Did What

## Each member answers technical questions on their own part

<div style="font-size:0.58rem">

| Member | Contribution | Key files | Steps |
|---|---|---|---|
| **Nitish Ramaraj** | Qwen backend, permutation debiasing, KV cache (6.3x), councils, cascades, significance | `qwen_backend.py`, `qwen_eval.py`, `significance.py`, `team_council.py` | 04–07 |
| **Gultaj Seyid** | Plain ModernBERT, classical baselines, jevos, unified `decision_eval.py`, MCP E2E tests | `bert_baseline/`, `classical_baseline/`, `decision_eval.py`, `jevos_backend.py` | 01,02,05,06 |
| **Amy Nyemah** | Kev 0.8B backend, Jev API client, Kev/Jev 45-alarm eval, selective automation analysis | `kev_backend.py`, `kev_eval.py`, `jev_eval.py`, `jev_selective_eval.py` | 02,05,06,07 |
| **Bhuvi Ghosh** | Watcher architecture, Laya pipeline, Strands backend, 45-alarm benchmark, eval framework, lead | `src/laya/`, `strands_eval.py`, `alarm_loader.py`, `triage_common.py` | 01–03,05,08 |

</div>

<div style="margin-top:10px;padding:8px 14px;background:#e0ecf5;border-radius:6px;font-size:0.6rem">

**How we worked:** Weekly syncs, async on GitHub PRs. Each member owns their backend end-to-end — from implementation through evaluation to documentation. All code reviewed before merge.

</div>

<div style="margin-top:8px;padding:8px 14px;background:#e0f0ff;border-radius:8px;border-left:3px solid #006EB8;font-size:0.6rem">

**AI tools used:** Claude (code generation, evaluation scripts, README drafting), GitHub Copilot (code completion). All experiments re-run independently and verified against ground truths. Full disclosure in README §9.

</div>

---

# Experiment Tracking

## Static dashboard — all results in `results/`

<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:8px">

<div>

<div style="padding:10px 14px;background:#e0ecf5;border-radius:8px;border-left:4px solid #006EB8;margin-bottom:8px">
<div style="font-size:0.75rem;font-weight:700;color:#0f2b46;margin-bottom:4px">Dashboard</div>
<div style="font-size:0.6rem;line-height:1.4">

Interactive HTML dashboard at `results/dashboard/index.html` — open in any browser, no server needed. Includes leaderboard, training curves, system metrics, optimization benchmarks, and calibration charts.

</div>
</div>

<div style="padding:10px 14px;background:#dceef9;border-radius:8px;border-left:4px solid #1565a8;margin-bottom:8px">
<div style="font-size:0.75rem;font-weight:700;color:#0f2b46;margin-bottom:4px">What we log per run</div>
<div style="font-size:0.58rem;line-height:1.5">

- **Model config:** backend type, model size, prompting variant
- **Training curves:** val loss, per-head accuracy by epoch (Laya)
- **System metrics:** GPU memory, latency/alarm, throughput
- **Scores:** weighted score, action accuracy, per-field breakdown
- **Calibration:** ECE, Brier score, confidence distributions
- **Significance:** bootstrap CIs, paired sign-flip p-values

</div>
</div>

</div>

<div>

<div style="padding:10px 14px;background:#0f2b46;border-radius:8px;margin-bottom:8px">
<div style="font-size:0.75rem;font-weight:700;color:white;margin-bottom:4px">Run tags</div>
<div style="font-size:0.58rem;line-height:1.5;color:#c5dced">

<span style="background:#065f46;color:#d1fae5;padding:2px 8px;border-radius:10px;font-weight:600">optimized</span> Councils, typed decision models<br/>
<span style="background:#92400e;color:#fef3c7;padding:2px 8px;border-radius:10px;font-weight:600;margin-top:4px;display:inline-block">baseline</span> Rule baselines (deterministic anchors)<br/>
<span style="background:#991b1b;color:#fee2e2;padding:2px 8px;border-radius:10px;font-weight:600;margin-top:4px;display:inline-block">failed</span> Laya fine-tuning (domain gap)<br/>
<span style="background:#3730a3;color:#e0e7ff;padding:2px 8px;border-radius:10px;font-weight:600;margin-top:4px;display:inline-block">degraded</span> Few-shot hurt performance

</div>
</div>

<div style="padding:10px 14px;background:#f1f5f9;border-radius:8px;border-left:4px solid #94a3b8">
<div style="font-size:0.75rem;font-weight:700;color:#0f2b46;margin-bottom:4px">Result files</div>
<div style="font-size:0.55rem;line-height:1.5">

Each eval script writes structured JSON to `results/` — per-alarm predictions, probabilities, and scores. Files named by backend: `strands_v2_results_45.json`, `jev_eval_results.json`, `team_council_45.json`, etc. Markdown reports: `significance.md`, `qwen_report.md`, `team_council_45.md`.

</div>
</div>

</div>

</div>

---

<div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;background:linear-gradient(135deg, #0f2b46 0%, #1a4a6e 50%, #006EB8 100%);padding:2rem">

<div style="font-size:2.5rem;font-weight:700;color:white;font-family:'Times New Roman',serif">Questions</div>

<div style="margin-top:1.5rem;width:80px;height:3px;background:white;border-radius:2px"></div>

<div style="margin-top:1.5rem;font-size:0.9rem;color:rgba(255,255,255,0.8);font-family:'Times New Roman',serif">github.com/bhuvighosh3/AssetOpsBench-watcher</div>

<div style="margin-top:1.2rem;font-size:0.7rem;color:rgba(255,255,255,0.7);font-family:'Times New Roman',serif">Dashboard: bhuvighosh3.github.io/AssetOpsBench-watcher/results/dashboard/</div>

<div style="margin-top:1.5rem;font-size:0.8rem;color:rgba(255,255,255,0.6);font-family:'Times New Roman',serif">Team 4 | HPML Final Project | Fall 2026</div>

</div>

---

# Backup: Experimental Setup

<div style="font-size:0.48rem">

| Setting | Rule baseline | Strands (best local) | Jev (best single) | Council (best overall) |
|---|---|---|---|---|
| Type | Deterministic rules | 2B model (zero-shot) | Hosted typed API | Post-hoc ensemble |
| Parameters | 0 | 2B | Unknown (API) | Strands 2B + Jev |
| Precision | N/A | FP16 | API | Mixed |
| Hardware | Any CPU | NVIDIA L4 (24 GB) | API | L4 + API |
| Latency/alarm | <1 ms | ~100 ms | 98 ms | ~200 ms |
| Cost/alarm | $0 | $0 | ~$0.002 | ~$0.002 |
| Peak GPU mem | — | ~4 GB | — | ~4 GB |
| **Score** | **0.691** | **0.720** | **0.766** | **0.794** |
| **Actions** | **33/45** | **31/45** | **29/45** | **35/45** |

</div>

<p style="font-size:0.42rem;margin-top:2px;line-height:1.2">

**Eval:** 45 alarms, 6 equipment types, 4 rule-breaking categories (A–D), 270 questions. **Scoring:** action 25%, failure mode 20%, failure code 15%, urgency 15%, WO 15%, root cause 10%. **Measurement:** Single deterministic run per backend, wall-clock latency averaged over 45 alarms. All results in `results/` as JSON.

</p>
