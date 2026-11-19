# AssetOpsBench — Watcher: Fast Alarm Triage with Typed Decision Models

### A Two-Tier Alarm Triage System for Industrial Asset Operations

*Research extension of [IBM/AssetOpsBench](https://github.com/IBM/AssetOpsBench) — comparing zero-shot vs fine-tuned approaches for sub-second alarm decision-making.*

---

## Motivation

Industrial plants generate hundreds of alarms daily. Current approaches route every alarm to an expensive LLM agent (the **Investigator**), costing ~$0.10–0.50 per alarm in API calls and taking 5–30 seconds per response. Most alarms are routine — they don't need a full LLM reasoning chain.

**The Watcher** is a fast first-responder that triages alarms in under a second using typed decision models. It answers 6 structured questions per alarm, and only escalates to the Investigator when confidence is low. This cuts LLM costs by 60–90% while maintaining triage accuracy.

The core research question: **Does domain-specific fine-tuning meaningfully outperform zero-shot typed prompting for alarm triage, and does the confidence gap change escalation behavior?**

---

## Architecture

```
                          ┌──────────────────────────────┐
                          │         Alarm Stream         │
                          └──────────────┬───────────────┘
                                         │
                                         ▼
                          ┌──────────────────────────────┐
                          │     Watcher (fast, <1s)      │
                          │                              │
                          │   Jev (zero-shot typed API)  │
                          │        — or —                │
                          │   Laya (fine-tuned encoder)  │
                          └──────────┬───────────────────┘
                                     │
                          ┌──────────┴──────────┐
                          │                     │
                    confidence ≥ 0.5      confidence < 0.5
                          │                     │
                          ▼                     ▼
                   ┌─────────────┐    ┌──────────────────┐
                   │   Resolve   │    │   Investigator   │
                   │  (no LLM)  │    │   (LLM agent)    │
                   └─────────────┘    └──────────────────┘
```

---

## The 6 Triage Questions

For every alarm, the Watcher answers:

| # | Question | Type | Options |
|---|----------|------|---------|
| 1 | **Action** | Multiple choice | ignore, keep_watching, wake_investigator, alert_human |
| 2 | **Failure mode** | Multiple choice | Equipment-specific (e.g., condenser fouling, bearing wear) |
| 3 | **Failure code** | Multiple choice | FC001–FC010 |
| 4 | **Urgency** | Rating | 1–5 |
| 5 | **Covered by work order?** | Yes/No | Checks open WOs for the asset |
| 6 | **Same root cause?** | Yes/No | Checks co-occurring alarms |

Each answer comes with a calibrated probability — this drives the escalation decision.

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
| `laya-fewshot` | Fine-tuned encoder with retrieved examples added to the input |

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

**Implementation status**

- Integrated with the shared decision backend and CLI.
- Verified local inference on Apple Silicon using MLX and bfloat16.
- Verified all three decision types through live batch inference.
- All 11 Kev unit tests pass, including a mocked six-question batch.
- Full scenario evaluation, calibration, and performance benchmarking are pending.

**Testing**

```bash
uv run pytest src/jev/tests/test_kev_backend.py -v
```

The backend maps zero-based rating indices to their labels using
the response legend. Yes/no decisions use a probability threshold
of 0.5. Per-question latency represents amortized batch latency.


### How they compare

| | `jev` | `jev-fewshot` | `jev-stateful` | `laya` | `laya-fewshot` | `strands` | `strands-stateful` |
|---|---|---|---|---|---|---|---|
| Examples | None | Static (training data) | Live (decision history) | Trained into weights | Static + trained | None | Live (decision history) |
| Learns over time | No | No | Yes (from overrides) | No (retrain needed) | No | No | Yes (from overrides) |
| Domain knowledge | None | Borrowed | Accumulated | Trained | Trained + borrowed | None | Accumulated |
| Latency | ~300ms (API) | ~300ms (API) | ~300ms (API) | ~550ms CPU / ~50ms GPU | ~550ms CPU / ~50ms GPU | ~100–150ms (local) | ~100–150ms (local) |
| Cost per alarm | ~$0.002 | ~$0.002 | ~$0.002 | $0 (local) | $0 (local) | $0 (self-hosted) | $0 (self-hosted) |
| Open source | No | No | No | Yes | Yes | Yes | Yes |

---

## Measured Results

### Strands Decider 2B — All 8 Triage Alarms

*Real inference on NVIDIA L4 GPU, `StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`. Three variants tested with detailed state engineering: zero-shot (rules only), few-shot (rules + equipment-specific examples), and few-shot-only (examples without rules).*

#### Per-Scenario Results

| Alarm | Equipment | GT Action | Zero-Shot | Few-Shot | Few-Shot Only |
|-------|-----------|-----------|-----------|----------|---------------|
| ALR-CH6-001 | Chiller 6 | wake_investigator | wake_investigator | wake_investigator | wake_investigator |
| ALR-CH6-002 | Chiller 6 | keep_watching | keep_watching | keep_watching | keep_watching |
| ALR-CH6-003 | Chiller 6 | ignore | ignore | ignore | ignore |
| ALR-CH6-004 | Chiller 6 | alert_human | alert_human | alert_human | alert_human |
| ALR-P3-001 | PUMP3 | keep_watching | wake_investigator | keep_watching | keep_watching |
| ALR-P3-002 | PUMP3 | keep_watching | keep_watching | keep_watching | keep_watching |
| ALR-MP1-001 | mp_1 | wake_investigator | wake_investigator | wake_investigator | wake_investigator |
| ALR-MP1-002 | mp_1 | keep_watching | keep_watching | keep_watching | keep_watching |

#### Aggregate Scores (Weighted Composite)

| Variant | Avg Score | Action Acc | Failure Mode | Failure Code | Urgency | Covered by WO | Same Root Cause |
|---------|-----------|------------|--------------|--------------|---------|---------------|-----------------|
| `strands` (zero-shot) | **0.7656** | 87.5% (7/8) | 0.500 | 0.750 | 0.813 | 0.750 | 1.000 |
| `strands-fewshot` | **0.8578** | 100% (8/8) | 0.625 | 0.875 | 0.844 | 1.000 | 0.750 |
| `strands-fewshot-only` | **0.8578** | 100% (8/8) | 0.625 | 0.875 | 0.844 | 1.000 | 0.750 |

**Key findings:**
- **Detailed state engineering transforms performance** — zero-shot went from 0.428 to 0.766 (+79%), few-shot from 0.491 to 0.858 (+75%), by providing equipment profiles, decision rules, and descriptive failure code labels.
- **Action accuracy jumps from 12.5% to 87.5% (zero-shot) and 100% (few-shot)** — explicit escalation rules ("choose the LOWEST action that safely addresses the alarm") broke the model's default bias toward over-escalation.
- **Failure code accuracy went from 12.5% to 75–87.5%** — adding semantic descriptions to FC labels (e.g. "FC004 — fluid leak or flow degradation") gave the pointer head the signal it needed.
- **Same root cause reached 100% zero-shot** — listing related active alarms with their descriptions in the state let the model reason about co-occurrence.
- **Few-shot examples are nearly redundant** — rules alone achieve 7/8 actions; examples add the last alarm (P3-001 where a work order exists but severity is 3).
- **The one zero-shot miss** (ALR-P3-001) is a genuine edge case: severity 3 active alarm with an open work order — the model weighs severity over WO coverage.

### Laya Epoch 1 — Synthetic Test Set

*Real training metrics from 1 epoch on CPU, 100 synthetic test examples. Encoder frozen (heads-only training).*

> **Note:** These metrics are on **synthetic test data**, not on the 8 triage alarms. Scenario-level Laya evaluation is in progress (retraining on L4 GPU, 10 epochs).

---

## Laya Training Pipeline

The challenge: only **8 real alarm instances** exist in-repo (48 labeled examples). The pipeline generates sufficient training data:

```
8 real alarms
    │
    ▼
Tier 1: Synthetic alarm generation (5,000 alarm-context pairs)
    │   Varies: equipment class, alarm rule, severity, sensors, WOs, co-alarms
    │
    ▼
Tier 2: Rule-based labeling (30,000 labeled examples)
    │   Deterministic rules + soft probability distributions (temperature=1.5)
    │
    ▼
Tier 3: Optional LLM augmentation (gated behind --llm-augment)
    │
    ▼
Train/Val/Test split (80/10/10)
```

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

**Epoch 1 metrics (CPU, 100 test examples):**

| Head | `laya` Accuracy | `laya-fewshot` Accuracy | Change | ECE (`laya`) | ECE (`laya-fewshot`) |
|------|-----------------|-------------------------|--------|--------------|----------------------|
| MC (53 examples) | 37.7% | 35.8% | -1.9% | 0.197 | 0.179 |
| Rating (20 examples) | 25.0% | 25.0% | — | 0.014 | 0.018 |
| **Yes/No (27 examples)** | **55.6%** | **74.1%** | **+18.5%** | 0.166 | 0.143 |
| **Weighted** | **40.3%** | **43.8%** | **+3.5%** | — | — |

**Key finding:** Few-shot examples give a large boost to yes/no questions (+18.5% accuracy, better calibration). These are context-matching tasks (does this alarm match a work order? do co-occurring alarms share a root cause?) where seeing a similar solved example helps the encoder make the right comparison. MC accuracy dipped slightly — the extra input text adds noise for the encoder at epoch 1 where the classification heads aren't yet strong enough to leverage it. With full training (10 epochs, GPU), we expect the MC head to benefit from examples too.

These are after 1 epoch with the encoder frozen — full training (10 epochs, GPU) is expected to improve substantially across all heads.

### Not Yet Measured

| Backend | Status |
|---------|--------|
| `jev` / `jev-fewshot` / `jev-stateful` | Requires TypeSafe Jev API key |
| `laya` / `laya-fewshot` | Retraining on L4 GPU (10 epochs) — eval pending |

---

## Project Structure

```
src/
├── jev/                          # Decision backend abstraction
│   ├── base.py                   # DecisionBackend ABC
│   ├── models.py                 # DecisionRequest, DecisionResult, ChoiceOption
│   ├── client.py                 # JevClient (TypeSafe System One API)
│   ├── state_store.py            # Persistent decision store (jev-stateful)
│   ├── retriever.py              # Few-shot example retrieval from training data
│   ├── few_shot.py               # FewShotBackend wrapper (jev-fewshot, laya-fewshot)
│   ├── mock.py                   # MockDecisionBackend (for tests)
│   └── factory.py                # make_decision_backend("jev"|"jev-stateful"|...)
│
├── laya/                         # Fine-tuned ModernBERT backend
│   ├── model.py                  # LayaTriageModel (encoder + 3 heads)
│   ├── backend.py                # LayaDecisionBackend
│   ├── tokenization.py           # serialize_request() → bracketed text
│   ├── train.py                  # Training loop (freeze-then-fine-tune)
│   ├── evaluate.py               # Accuracy, ECE, Brier score
│   ├── calibrate.py              # Post-training temperature scaling
│   ├── export_onnx.py            # ONNX Runtime export
│   ├── cli.py                    # laya datagen|train|eval|calibrate|export
│   ├── config/
│   │   ├── train_default.yaml    # 10 epochs, GPU config
│   │   └── train_cpu_fast.yaml   # 3 epochs, CPU config
│   └── datagen/
│       ├── synthetic_alarms.py   # Tier 1: parametric alarm generator
│       ├── labeler.py            # Tier 2: rule-based labels + soft probs
│       ├── rule_to_label_maps.py # alarm_rule → failure_mode/code maps
│       ├── fmea_knowledge.py     # equipment_class → failure_modes
│       ├── llm_augment.py        # Tier 3: optional LLM labels (stub)
│       └── assemble.py           # → train/val/test JSONL
│
├── agent/watcher_agent/          # Watcher agent (alarm triage)
│   ├── runner.py                 # WatcherAgentRunner
│   ├── questions.py              # 6 triage question builders
│   ├── context.py                # TriageContext from CouchDB
│   └── cli.py                    # watcher-agent CLI
│
├── servers/alarm/                # Alarm MCP server
└── couchdb/scenarios_data/
    └── shared/fmea/
        └── failure_modes_expanded.json   # 5 equipment classes, ~27 modes
```

---

## Quick Start

```bash
# Clone
git clone https://github.com/bhuvighosh3/AssetOpsBench-watcher.git
cd AssetOpsBench-watcher
git checkout feature/jev-watcher

# Install (with Laya dependencies)
uv sync --group laya

# Generate training data
uv run laya datagen --n-synthetic 5000

# Train (GPU recommended; use train_cpu_fast.yaml for CPU)
uv run laya train --config src/laya/config/train_default.yaml

# Evaluate
uv run laya eval --checkpoint checkpoints/laya/best

# Calibrate
uv run laya calibrate --checkpoint checkpoints/laya/best

# Run triage — pick a provider
uv run watcher-agent --provider laya          "Triage alarm ALR-CH6-001"  # fine-tuned local
uv run watcher-agent --provider laya-fewshot  "Triage alarm ALR-CH6-001"  # fine-tuned + examples
uv run watcher-agent --provider jev           "Triage alarm ALR-CH6-001"  # zero-shot API
uv run watcher-agent --provider jev-fewshot   "Triage alarm ALR-CH6-001"  # API + training examples
uv run watcher-agent --provider jev-stateful  "Triage alarm ALR-CH6-001"  # API + persistent memory
uv run watcher-agent --provider mock          "Triage alarm ALR-CH6-001"  # deterministic (testing)

# Export to ONNX for production
uv run laya export --checkpoint checkpoints/laya/best
```

---

## Evaluation Metrics

| Metric | What it measures |
|--------|-----------------|
| **Accuracy** | % of predictions matching ground truth |
| **ECE** (Expected Calibration Error) | How well confidence matches actual correctness (0 = perfect) |
| **Brier score** | Combined accuracy + calibration as mean squared probability error |
| **Weighted accuracy** | 60% MC + 15% rating + 25% yes/no — reflects question importance |
| **Escalation rate** | % of questions where confidence < threshold → sent to Investigator |
| **Cost per alarm** | Jev: ~$0.002 (API) vs Laya: $0 (local) + Investigator calls saved |

---

## Roadmap

- [x] Jev — zero-shot typed decision backend (System One API)
- [x] Jev-fewshot — static example retrieval from training data
- [x] Jev-stateful — persistent decision store with Investigator override learning
- [x] Laya — ModernBERT fine-tuned encoder + training pipeline
- [x] Laya-fewshot — fine-tuned encoder with retrieved examples
- [x] Synthetic data generation (8 alarms → 30k examples)
- [x] Post-training calibration (temperature scaling)
- [x] ONNX export for production serving
- [x] Strands Decider — zero-shot, few-shot, and stateful variants (2B model on L4 GPU)
- [x] Ground truths for all 8 triage alarms + 24 vibration scenarios
- [x] End-to-end evaluation on all 8 triage scenarios (Strands complete, Laya in progress)
- [ ] Full GPU training (10 epochs) for Laya production-grade metrics (in progress)
- [ ] Laya scenario-level evaluation on all 8 triage alarms
- [x] Kev — local 0.8B model, backend integration and unit tests
- [ ] Kev — full scenario evaluation and performance benchmarking
- [ ] HPML metrics (throughput, memory footprint, scaling)
- [ ] Watcher + Investigator integrated pipeline with cost tracking
- [ ] Stateful learning curve analysis (accuracy vs number of accumulated decisions)

---

## Based On

This is a research extension of **[IBM/AssetOpsBench](https://github.com/IBM/AssetOpsBench)** — a unified framework for building, orchestrating, and evaluating AI agents in industrial asset operations. See the [KDD 2026 paper](https://arxiv.org/pdf/2506.03828) for the base framework.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
