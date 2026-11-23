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

```mermaid
flowchart TD
    A["Alarm Stream\nhundreds per day"] --> W

    subgraph W["Watcher -- fast triage, under 1s"]
        direction LR
        Q["6 Typed Questions\naction, failure mode, failure code\nurgency, covered by WO, same root cause"]
        Q --> B

        subgraph B["Swappable Backends"]
            direction TB
            JEV["Jev\nZero-shot typed API\n~300ms, ~$0.002"]
            LAYA["Laya\nFine-tuned ModernBERT 421M\n~550ms CPU, $0"]
            STRANDS["Strands Decider\nOpen-source 2B model\n~100ms GPU, $0"]
        end
    end

    W -->|"confidence >= 0.5"| R["Resolve\nno LLM needed"]
    W -->|"confidence < 0.5"| I["Investigator\nfull LLM agent, $0.10-0.50/alarm"]
    I -.->|"override feeds back\nto stateful variants"| W
```

```mermaid
flowchart LR
    subgraph eval["Eval Results -- 8 Real Triage Alarms"]
        direction TB
        S["Strands few-shot -- 0.858 -- 8/8 actions"]
        SZ["Strands zero-shot -- 0.766 -- 7/8 actions"]
        L["Laya fine-tuned -- 0.505 -- 4/8 actions"]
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

A plant with 200 alarms/day spends $20–100/day and 1–2 hours of wall-clock LLM time. Most of those alarms are routine.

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

The Watcher resolves 60–90% of alarms without touching the LLM. The Investigator only sees alarms the Watcher is uncertain about — the hard cases where full reasoning actually helps. Same 200 alarms/day costs $2–10 instead of $20–100.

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

- **Shared-prefix KV cache:** the alarm state (about 1.7k tokens) is encoded once, and all 6 questions × K permutations run as one batch over the cached prefix. Measured **6.3× faster** than naive per-question scoring (11.5 s → 1.8 s per alarm, Qwen2.5-0.5B on Apple MPS), with identical decisions. The batch size adapts to a KV-memory budget, which matters on 16 GB unified-memory Macs.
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

## Measured Results

All backends evaluated on the same 8 real triage alarms from 3 equipment types (Chiller 6, Pump 3, Metro Pump 1). Ground truths from `src/couchdb/scenarios_data/scenario_triage_*/groundtruth.txt`. Scoring weights: action 25%, failure mode 20%, failure code 15%, urgency 15%, covered by WO 15%, same root cause 10%.

### Head-to-Head: All Backends

| Backend | Type | Avg Score | Action Accuracy | Cost | Latency |
|---------|------|-----------|-----------------|------|---------|
| **Team council: Strands + Jev + Kev** | Post-hoc ensemble of saved probabilities | **0.906** | **8/8 (100%)** | ~$0.002 | sum of members |
| **Team council: Jev + Qwen 3B** | Post-hoc ensemble, no Strands | **0.902** | **8/8 (100%)** | ~$0.002 | sum of members |
| `strands-fewshot` | 2B open model + examples | **0.858** | 8/8 (100%) | $0 | ~100ms GPU |
| `strands-fewshot-only` | 2B open model, examples only | **0.858** | 8/8 (100%) | $0 | ~100ms GPU |
| `strands` (zero-shot) | 2B open model + rules | **0.766** | 7/8 (87.5%) | $0 | ~100ms GPU |
| `qwen` cascade 1.5B→3B (τ=0.6), few-shot | Off-the-shelf LLMs, log-prob scoring | **0.792** | 6/8 (75%) | $0 | ~20s MPS* |
| `jev` (zero-shot) | Closed API | **0.791** | 6/8 (75%) | ~$0.002 | ~100ms |
| `qwen` Qwen2.5-3B, few-shot | Off-the-shelf 3B instruct LLM | **0.752** | 6/8 (75%) | $0 | ~8–47s MPS* |
| `kev` few-shot-only | 0.8B open decision model | **0.748** | 6/8 (75%) | $0 | ~1.1s |
| `qwen` council 0.5B+3B+reranker, zero-shot | Cross-method ensemble | **0.727** | **7/8 (87.5%)** | $0 | ~11s MPS |
| `qwen` Qwen2.5-1.5B, few-shot-only | Off-the-shelf 1.5B instruct LLM | **0.708** | 5/8 (62.5%) | $0 | ~4s MPS |
| `qwen` Qwen2.5-0.5B, few-shot-only | Off-the-shelf 0.5B instruct LLM | **0.647** | 4/8 (50.0%) | $0 | ~1.3s MPS |
| `qwen-reranker` few-shot-only | Qwen3-Reranker-0.6B cross-encoder | **0.638** | 5/8 (62.5%) | $0 | ~1.5–3.7s MPS |
| `laya` | Fine-tuned 421M encoder | **0.505** | 4/8 (50.0%) | $0 | ~550ms CPU |
| `nli` zero-shot | ModernBERT-large NLI, 396M | **0.442** | 2/8 (25.0%) | $0 | ~27s CPU |

**Cross-team council:** averages the team's saved per-question probabilities (equal weights, no extra inference). On the 8 alarms, the 7 pre-registered combinations score 0.887–0.906 with 8/8 actions each, against 0.858 for Strands few-shot alone; a leave-one-out-selected council scores 0.883. Pros: no new models, no training, and it reuses every backend. Cons: inference costs add up across members, the paired differences are not significant at n = 8 (p = 0.13–0.50), and it needs all members to see the same alarm. See [results/team_council.md](results/team_council.md) (`PYTHONPATH=src python src/evaluation/team_council.py`).

**Significance:** all backends share the same 8 alarms, so 95% CIs are wide (about ±0.12). None of the top-5 rankings are statistically significant; Strands few-shot vs Jev gives p = 0.50. Permutation debiasing is significant when pooled (+0.056, p = 0.016). See [results/significance.md](results/significance.md).

\* Measured on a 16 GB M-series Mac under heavy memory pressure (swap). 3B zero-shot ran at 7.8 s/alarm; the few-shot run was swap-bound. Details: [results/qwen_report.md](results/qwen_report.md).

### Per-Alarm Action Predictions

Which action did each backend predict? Ground truth in the GT column.

| Alarm | Equipment | GT | Strands Zero-Shot | Strands Few-Shot | Laya |
|-------|-----------|----|--------------------|------------------|------|
| ALR-CH6-001 | Chiller 6 | wake_investigator | wake_investigator | wake_investigator | keep_watching |
| ALR-CH6-002 | Chiller 6 | keep_watching | keep_watching | keep_watching | keep_watching |
| ALR-CH6-003 | Chiller 6 | ignore | ignore | ignore | keep_watching |
| ALR-CH6-004 | Chiller 6 | alert_human | alert_human | alert_human | alert_human |
| ALR-P3-001 | Pump 3 | keep_watching | wake_investigator | keep_watching | keep_watching |
| ALR-P3-002 | Pump 3 | keep_watching | keep_watching | keep_watching | wake_investigator |
| ALR-MP1-001 | Metro Pump 1 | wake_investigator | wake_investigator | wake_investigator | keep_watching |
| ALR-MP1-002 | Metro Pump 1 | keep_watching | keep_watching | keep_watching | keep_watching |

### Per-Field Accuracy Breakdown

How well does each backend do on each of the 6 triage questions?

| Field (weight) | Strands Zero-Shot | Strands Few-Shot | Laya |
|----------------|-------------------|------------------|------|
| Action (25%) | 87.5% | 100% | 50.0% |
| Failure mode (20%) | 50.0% | 62.5% | 37.5% |
| Failure code (15%) | 75.0% | 87.5% | 25.0% |
| Urgency (15%) | 81.3% | 84.4% | 78.1% |
| Covered by WO (15%) | 75.0% | 100% | 50.0% |
| Same root cause (10%) | 100% | 75.0% | 75.0% |

### What We Learned

**Strands (zero-shot prompting with decision rules):**
- State engineering is the single biggest lever — adding equipment profiles, decision rules, and descriptive failure code labels improved zero-shot from 0.428 to 0.766 (+79%)
- Explicit escalation rules ("choose the LOWEST action that safely addresses the alarm") broke the model's default over-escalation bias
- Few-shot examples are nearly redundant — rules alone get 7/8 actions; examples only help one edge case (ALR-P3-001: severity 3 with an open work order)
- Same root cause reaches 100% zero-shot when related alarms are listed with descriptions

**Laya (fine-tuned encoder):**
- 94.8% accuracy on synthetic data, 50.5% on real alarms — classic domain gap
- Strong `keep_watching` bias — the most common label in training dominates predictions
- Urgency is the best field (78.1%) — rating heads generalize better because urgency correlates directly with severity, an input feature
- Failure code is the worst field (25.0%) — the encoder lacks semantic understanding of FC labels that Strands gets from descriptive text
- Enriching input at inference time (injecting decision rules) made results worse (0.505 to 0.439) — the encoder only understands the format it was trained on

**The core finding:** For small-data industrial domains, zero-shot structured prompting with domain rules outperforms fine-tuning on synthetic data. Strands zero-shot (0.766) beats Laya fine-tuned (0.505) without any training data.

### Laya Training Curve

10 epochs on NVIDIA L4 GPU, fp32. Best checkpoint at epoch 8.

| Epoch | Val Loss | MC Acc | Rating Acc | YN Acc | Weighted Acc | Notes |
|-------|----------|--------|------------|--------|--------------|-------|
| 1 | 2.4954 | 38.4% | 24.8% | 70.4% | 44.3% | Encoder frozen |
| 2 | 2.3235 | 48.7% | 22.1% | 73.6% | 51.0% | Encoder frozen |
| 3 | 1.2056 | 82.1% | 27.7% | 84.6% | 74.5% | Encoder unfrozen |
| 4 | 0.6529 | 88.1% | 65.2% | 85.2% | 84.0% | |
| 5 | 0.2605 | 95.8% | 99.2% | 82.5% | 93.0% | |
| 6 | 0.2009 | 97.8% | 99.6% | 85.3% | 94.9% | |
| 7 | 0.2053 | 97.8% | 99.8% | 85.0% | 94.9% | |
| **8** | **0.1976** | **97.8%** | **100%** | **84.5%** | **94.8%** | **Best** |
| 9 | 0.2127 | 97.8% | 100% | 84.4% | 94.8% | |
| 10 | 0.2257 | 97.6% | 100% | 84.8% | 94.8% | |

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
| MC | 97.8% | Near-perfect on synthetic distribution |
| Rating | 100% | Ordinal regression converges fully |
| Yes/No | 84.5% | Hardest head — context-dependent |
| **Weighted** | **94.8%** | On synthetic val set |

**Key finding:** Despite excellent synthetic metrics (94.8%), Laya scores only 50.5% on real alarms — a classic domain gap. The synthetic data generator produces alarm patterns that are more uniform and rule-following than real triage scenarios. Strands' zero-shot approach (0.766) outperforms Laya without any training data, suggesting that for small-data industrial domains, structured prompting with decision rules is more effective than fine-tuning on synthetic data.

### Not Yet Measured

| Backend | Status |
|---------|--------|
| `jev` / `jev-fewshot` / `jev-stateful` | Requires TypeSafe Jev API key |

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
├── evaluation/                   # Eval scripts (reproduce results above)
│   ├── strands_eval.py           # Strands eval — 3 variants on 8 alarms
│   └── laya_eval.py              # Laya eval — loads from repo scenario data
│
├── servers/alarm/                # Alarm MCP server
└── couchdb/scenarios_data/       # Source of truth for eval
    ├── shared/
    │   ├── alert/                # Alarm definitions (alarms_chiller6.json, etc.)
    │   ├── work_order/           # Work orders (workorders.csv)
    │   ├── failure_code/         # FC001-FC010 descriptions
    │   └── fmea/                 # Failure modes per equipment class
    └── scenario_triage_1-8/      # Ground truths (groundtruth.txt per scenario)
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
uv run watcher-agent --provider jev           "Triage alarm ALR-CH6-001"  # zero-shot API
uv run watcher-agent --provider jev-fewshot   "Triage alarm ALR-CH6-001"  # API + training examples
uv run watcher-agent --provider jev-stateful  "Triage alarm ALR-CH6-001"  # API + persistent memory
uv run watcher-agent --provider mock          "Triage alarm ALR-CH6-001"  # deterministic (testing)

# Export to ONNX for production
uv run laya export --checkpoint checkpoints/laya/best
```

---

## Reproducing and Extending the Eval

### Running existing evals

```bash
# Laya eval — runs on CPU, no GPU needed, uses checkpoint in repo
uv run python src/evaluation/laya_eval.py

# Strands eval — requires strands-decider server running on GPU
strands-decider serve StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 --port 8000
uv run python src/evaluation/strands_eval.py
```

Both scripts output per-alarm results to the terminal and save full results (predictions, probabilities, scoring) to `results/`.

### Writing an eval for a new backend

The eval scripts follow the same pattern. To evaluate a new backend (e.g., `jev`, or your own), use the same data sources and scoring:

**1. Load the 8 test alarms and ground truths from repo files:**

```python
# Alarms (3 equipment types, 8 alarms total)
src/couchdb/scenarios_data/shared/alert/alarms_chiller6.json   # ALR-CH6-001 to ALR-CH6-004
src/couchdb/scenarios_data/shared/alert/alarms_pump3.json      # ALR-P3-001, ALR-P3-002
src/couchdb/scenarios_data/shared/alert/alarms_metro_pump.json # ALR-MP1-001, ALR-MP1-002

# Ground truths (one per scenario)
src/couchdb/scenarios_data/scenario_triage_1/groundtruth.txt   # ALR-CH6-001
src/couchdb/scenarios_data/scenario_triage_2/groundtruth.txt   # ALR-P3-001
...
src/couchdb/scenarios_data/scenario_triage_8/groundtruth.txt   # ALR-MP1-002

# Supporting data
src/couchdb/scenarios_data/shared/work_order/workorders.csv    # Open work orders
src/couchdb/scenarios_data/shared/failure_code/failure_code_sample.csv  # FC001-FC010
```

**2. For each alarm, ask your backend the 6 questions:**

| Question | Type | Expected answer format |
|----------|------|----------------------|
| What triage action? | multiple_choice | One of: `ignore`, `keep_watching`, `wake_investigator`, `alert_human` |
| Most likely failure mode? | multiple_choice | Equipment-specific string (e.g., `condenser water-side fouling`) |
| Best failure code? | multiple_choice | One of: `FC001` through `FC010` |
| Urgency? | rating 1-5 | Integer |
| Covered by existing work order? | yes/no | Boolean |
| Shares root cause with another alarm? | yes/no | Boolean |

**3. Score with the same weights:**

```python
WEIGHTS = {
    "action": 0.25,         # most important — determines what happens next
    "failure_mode": 0.20,   # root cause identification
    "failure_code": 0.15,   # standardized classification
    "urgency": 0.15,        # priority ranking
    "covered_by_wo": 0.15,  # avoids duplicate work
    "same_root_cause": 0.10 # connects related alarms
}
```

Scoring rules: exact match = 1.0 for most fields. Urgency uses graded scoring: `max(0, 1 - abs(predicted - actual) * 0.25)` so being off by 1 still scores 0.75. Failure mode allows partial credit (0.5) for substring matches.

**4. Save results to `results/` and add to the head-to-head table above.**

See `src/evaluation/laya_eval.py` for a complete reference implementation — the `score_result()` function and data loading are reusable.

### Evaluation Metrics

| Metric | What it measures |
|--------|-----------------|
| **Weighted score** | Composite across all 6 fields using weights above (0–1 scale) |
| **Action accuracy** | % of alarms where the correct triage action was chosen |
| **Per-field accuracy** | Breakdown by question — shows where the backend is strong/weak |
| **ECE** (Expected Calibration Error) | How well confidence matches actual correctness (0 = perfect) |
| **Brier score** | Combined accuracy + calibration as mean squared probability error |
| **Escalation rate** | % of questions where confidence < threshold, sent to Investigator |
| **Cost per alarm** | API cost (Jev: ~$0.002) or $0 for local backends + Investigator calls saved |

---

## Roadmap

- [x] Jev — zero-shot typed decision backend (System One API)
- [x] Jev-fewshot — static example retrieval from training data
- [x] Jev-stateful — persistent decision store with Investigator override learning
- [x] Laya — ModernBERT fine-tuned encoder + training pipeline
- [x] Synthetic data generation (8 alarms → 30k examples)
- [x] Post-training calibration (temperature scaling)
- [x] ONNX export for production serving
- [x] Strands Decider — zero-shot, few-shot, and stateful variants (2B model on L4 GPU)
- [x] Ground truths for all 8 triage alarms + 24 vibration scenarios
- [x] End-to-end evaluation on all 8 triage scenarios (Strands + Laya)
- [x] Full GPU training (10 epochs, L4) for Laya — best checkpoint epoch 8
- [x] Laya scenario-level evaluation on all 8 triage alarms (0.505 avg score)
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
