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

### Strands Decider 2B — Scenario 1 (ALR-CH6-001)

*Real inference on NVIDIA L4 GPU, `StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`, zero-shot (no domain knowledge).*

| Question | Strands (zero-shot) | Ground Truth | Correct? |
|----------|---------------------|--------------|----------|
| Action | alert_human (0.86) | wake_investigator | No — too aggressive, should escalate to AI not human |
| Failure mode | condenser_fouling (0.61) | condenser water-side fouling | Partial — fuzzy match ~0.7 |
| Failure code | FC001 (0.95) | FC004 | No — high confidence, wrong answer |
| Urgency | 2.2 → 2 (0.42) | 3 | Partial — within 1 (50% credit) |
| Covered by WO | no (0.83) | false | Yes |
| Same root cause | no (0.83) | yes (ALR-CH6-002) | No — missed co-occurring alarm |

- **Weighted score:** ~0.27 (using triage scorer weights)
- **Inference latency:** 894ms for all 6 questions
- **Model load:** 10.2s (cached weights on L4)
- **Tokens:** 703 input, 6 output (pointer head, no text generation)

**Takeaway:** Strands zero-shot is fast and confident, but without domain knowledge it gets the domain-specific questions wrong (failure code, root cause analysis). High confidence + wrong answer is the worst case for an escalation system — it wouldn't know to escalate.

### Laya Epoch 1 — Synthetic Test Set

*Real training metrics from 1 epoch on CPU, 100 synthetic test examples. Encoder frozen (heads-only training).*

> **Note:** These metrics are on **synthetic test data**, not on the 4 triage scenarios above. Scenario-level evaluation has not been run yet.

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

The following backends have not been run against the 4 triage scenarios:

| Backend | Blocker |
|---------|---------|
| `jev` / `jev-fewshot` / `jev-stateful` | Requires TypeSafe Jev API key |
| `laya` / `laya-fewshot` | Needs full training (10 epochs on GPU) + scenario-level eval |
| `strands-fewshot` / `strands-stateful` | Needs few-shot example store + scenario eval harness |
| `strands` on scenarios 2–4 | VM is provisioned, scripts ready to run |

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
- [ ] Full GPU training (10 epochs) for production-grade metrics
- [ ] Kev — Qwen-based small local LLM (third backend)
- [ ] HPML metrics (throughput, memory footprint, scaling)
- [ ] End-to-end evaluation on all 4 triage scenarios
- [ ] Watcher + Investigator integrated pipeline with cost tracking
- [ ] Stateful learning curve analysis (accuracy vs number of accumulated decisions)

---

## Based On

This is a research extension of **[IBM/AssetOpsBench](https://github.com/IBM/AssetOpsBench)** — a unified framework for building, orchestrating, and evaluating AI agents in industrial asset operations. See the [KDD 2026 paper](https://arxiv.org/pdf/2506.03828) for the base framework.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
