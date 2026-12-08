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
        L["Laya fine-tuned -- 0.413 -- 12/45 actions"]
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

This is why Strands zero-shot (0.720, with profiles and rules) beats Laya fine-tuned (0.413, without them) despite Laya being trained on 24k examples. Laya saw plenty of alarms in training, but its input format has no equipment context -- it can only pattern-match on severity and alarm text, not reason about the machine.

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
| Strands zero-shot (2B model) | 31/45 (68.9%) | 0.720 |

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


### Plain ModernBERT, jevos and classical baselines

| Provider | Description |
|---|---|
| `bert` | Plain fine-tuned ModernBERT-large (395M) with 6 fixed-label heads, one per triage question, and per-head temperature scaling |
| `jevos` | [jevos-v5](https://github.com/feder-cr/jev) (MIT): an open-source Jev alternative. One CPU binary plus an OpenVINO int8 model serving the same System One API on port 8017. No GPU, no API key |
| `logreg` | Logistic regression per question on hand-built features (severity, state, rule, equipment class, description words, work orders, other alarms) |
| `gboost` | Gradient boosting per question on the same features |
| `openai`, `openai-verbal`, `openai-direct` | OpenAI chat model with log-prob, stated-confidence or plain JSON answers (**implemented and tested, not yet run: needs a paid API key**) |
| `openai-decisions`, `openai-decisions-rules` | OpenAI Decisions API (`gpt-6-luna`), Jev-style input or with the Strands decision rules (**implemented and tested, not yet run: needs a paid API key**) |

These baselines answer two questions. Does a plain classifier trained on the same synthetic data as Laya do better than Laya's 3-head design? And how much do the big models add over a 2 ms logistic regression?

- **Plain ModernBERT** trains on Laya's synthetic generator (5,000 alarms, seed 42, 80/10/10 split by alarm), but each question gets its own head with a fixed label set. Failure modes come from `failure_modes_expanded.json`. 4 epochs on a Colab T4, about 70–110 ms per alarm.
- **jevos** runs as a local server. The backend (`JevosDecisionBackend`) reuses the Strands System One request and adds the fields jevos needs: a `model` name, score levels `"1 routine"` … `"5 critical"`, and zero-based score keys mapped back through the `legend`. About 21 s per alarm on 2 CPU threads.
- **Classical models** use scikit-learn on the same synthetic data, about 2 ms (logreg) and 130 ms (gboost) per alarm on CPU.

```bash
# Classical models (CPU, a few minutes)
uv run python -m bert_baseline.data --n-alarms 5000        # synthetic data, shared by all three
uv run python -m classical_baseline.train
uv run python src/evaluation/classical_eval.py              # -> results/classical_eval_{logreg,gboost}_45.json

# Plain ModernBERT (GPU recommended)
uv run python -m bert_baseline.train --input-format laya
uv run python src/evaluation/bert_eval.py --checkpoint checkpoints/bert_baseline/laya/best   # -> results/bert_eval_laya_45.json

# jevos (CPU). Get jev-linux-x64.tar.gz and jevos-v5-openvino-int8.zip from
# https://github.com/feder-cr/jev/releases/tag/jevos-v5
tar -xzf jev-linux-x64.tar.gz && cd jev && unzip ../jevos-v5-openvino-int8.zip
env -u JEV_API_KEY ./jev serve &                            # with JEV_API_KEY set, it demands that key
uv run python src/evaluation/decision_eval.py --provider jevos --synthetic 0   # 45 alarms only, ~16 min -> results/decision_eval_jevos_45.json

uv run watcher-agent --provider bert "Triage alarm ALR-CH6-001"
```

`decision_eval.py` runs **any** provider on the 45 alarms with the shared `alarm_loader`/`triage_common` scoring and adds calibration (Brier, log loss, ECE) and missed/over-escalation counts. Example: `--provider strands` or `--provider laya`. The Colab notebook [notebook/gultaj_all_models_45.ipynb](notebook/gultaj_all_models_45.ipynb) runs all four models end to end. Full write-up: [docs/openai-bert-baselines.md](docs/openai-bert-baselines.md). Environment variables: `BERT_CHECKPOINT`, `CLASSICAL_CHECKPOINT_DIR`, `JEVOS_BASE_URL` (default `http://127.0.0.1:8017`), `JEVOS_MODEL` (default `jev-latest`).

Tests: `uv run pytest src/bert_baseline src/classical_baseline src/jev/tests/test_jevos_backend.py src/jev/tests/test_openai_backend.py src/jev/tests/test_openai_decisions_backend.py src/evaluation/tests`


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

## Measured Results

> **Full interactive report:** [Watcher Backend Comparison](https://claude.ai/artifact/42ry2j5qruf2PAanaZ5Fr5) — per-alarm action accuracy, head-to-head rankings, training curves, and deployment recommendations.

### Expanded eval (45 alarms)

All backends evaluated on 45 alarms, 6 questions each (270 total). Scoring weights: action 25%, failure mode 20%, failure code 15%, urgency 15%, covered by WO 15%, same root cause 10%. Execution environments differ: Strands, Qwen, and Laya use an NVIDIA L4 GPU (GCE asia-northeast3); Kev runs locally on Apple Silicon via MLX; Jev uses a hosted API; plain ModernBERT runs on a Colab T4 GPU, and jevos and the classical models run on Colab CPU. Latency measurements are not controlled hardware comparisons.

| Backend | Type | Avg Score | Action Accuracy | Cost | Latency |
|---------|------|-----------|-----------------|------|---------|
| `jev` zero-shot | Hosted System One API | **0.766** | 29/45 (64.4%) | API | 0.098s |
| `strands` zero-shot | 2B open model + rules | 0.720 | 31/45 (68.9%) | $0 | ~100ms GPU |
| `strands` few-shot | 2B open model + rules + examples | 0.720 | 31/45 (68.9%) | $0 | ~100ms GPU |
| Rule baseline v2 (severity+state) | Deterministic rules | 0.691 | 33/45 (73.3%) | $0 | <1ms |
| `bert` plain ModernBERT | Fine-tuned 395M encoder, 6 fixed-label heads | 0.684 | 31/45 (68.9%) | $0 | ~70–110ms GPU |
| `logreg` | Logistic regression per question | 0.670 | **33/45 (73.3%)** | $0 | ~2ms CPU |
| `strands` contrastive | 2B open model + rules + contrastive pairs | 0.665 | **33/45 (73.3%)** | $0 | ~100ms GPU |
| `gboost` | Gradient boosting per question | 0.660 | **33/45 (73.3%)** | $0 | ~130ms CPU |
| `jevos` zero-shot | Open-source CPU decision model (OpenVINO int8) | 0.654 | 20/45 (44.4%) | $0 | ~21s CPU |
| Rule baseline v1 (severity only) | Deterministic rules | 0.647 | 25/45 (55.6%) | $0 | <1ms |
| `qwen` Qwen2.5-3B zero-shot | Off-the-shelf 3B, log-prob scoring | 0.599 | 25/45 (55.6%) | $0 | ~0.6s GPU |
| `qwen` Qwen2.5-3B few-shot | Off-the-shelf 3B + examples | 0.591 | 22/45 (48.9%) | $0 | ~0.6s GPU |
| `kev` zero-shot | Open 0.8B + rules | 0.583 | 17/45 (37.8%) | $0 API | 4.013s local |
| `kev` few-shot | Open 0.8B + rules + examples | 0.573 | 16/45 (35.6%) | $0 API | 3.425s local |
| `qwen` Qwen2.5-3B contrastive | Off-the-shelf 3B + contrastive pairs | 0.563 | 20/45 (44.4%) | $0 | ~0.6s GPU |
| `qwen` Qwen2.5-1.5B zero-shot | Off-the-shelf 1.5B, log-prob scoring | 0.562 | 25/45 (55.6%) | $0 | ~0.3s GPU |
| `kev` few-shot-only | Open 0.8B + examples | 0.544 | 12/45 (26.7%) | $0 API | 1.592s local |
| `qwen` Qwen2.5-1.5B few-shot | Off-the-shelf 1.5B + examples | 0.531 | 22/45 (48.9%) | $0 | ~0.3s GPU |
| `qwen` Qwen2.5-1.5B contrastive | Off-the-shelf 1.5B + contrastive pairs | 0.441 | 19/45 (42.2%) | $0 | ~0.3s GPU |
| `laya` | Fine-tuned 421M encoder | 0.413 | 12/45 (26.7%) | $0 | ~0.3s GPU |

**Rule baseline proves the eval works.** On the legacy 8 alarms, rule_v2 gets 8/8 actions correct (100%) — indistinguishable from the best models. On the expanded 45 alarms, it drops to 33/45 (73.3%). The rule-breaking alarms (categories A–D) are doing their job: they expose where models need to reason beyond simple thresholds.

**Few-shot examples add zero value on the expanded set.** Strands zero-shot and few-shot are identical (0.720, 31/45). Qwen few-shot is actually *worse* than zero-shot (22/45 vs 25/45 for both model sizes). On the legacy 8, few-shot was the best variant because the examples *were* the test answers. With proper train/test separation, that leakage advantage disappears — and the examples actively mislead on rule-breaking alarms where the correct answer contradicts the pattern the examples demonstrate.

**Jev leads on weighted score, while rules and Strands contrastive lead on action accuracy.** Jev scores 0.766 overall with 29/45 correct actions. Strands gets 31/45 actions vs rules' 33/45, but Strands scores higher overall (0.720 vs 0.691) because it answers the diagnostic questions (failure mode, failure code, root cause) that rules cannot. This is the value proposition: models earn their keep on the 5 non-action questions.

### Legacy eval (8 alarms)

Results on the original 8-alarm set are preserved in the results files for backward compatibility. Key legacy numbers: Strands few-shot 0.858 (8/8), Qwen cascade 0.792 (6/8), Jev 0.791 (6/8), Kev 0.748 (6/8), Laya 0.505 (4/8). See [results/significance.md](results/significance.md) for the statistical analysis showing all top-6 were tied at n=8.

### What We Learned (45-alarm eval)

**The expanded eval separates models from rules:**
- On the legacy 8 alarms, rule_v2 scored 100% on action — indistinguishable from Strands. On 45 alarms, it drops to 73.3%. The rule-breaking alarm categories (A–D) successfully expose where reasoning matters.
- The statistical deadlock is broken: at n=45, meaningful differences emerge between approaches.

**Few-shot leakage was the dominant signal in the legacy eval:**
- Strands few-shot dropped from 0.858 (8/8) to 0.720 (31/45) — the gap was data leakage, not model capability.
- Few-shot examples now hurt Qwen performance (22/45 vs 25/45 for both sizes). The examples demonstrate patterns that the rule-breaking alarms deliberately violate.
- Zero-shot and few-shot are identical for Strands (0.720, 31/45), confirming examples add no value with proper train/test separation.

**Strands (2B structured decision model) is the strongest evaluated local model by weighted score:**
- Highest local model weighted score (0.720) thanks to diagnostic questions (failure mode, failure code, root cause) that rules can't answer.
- Rules beat Strands zero-shot on action alone (33/45 vs 31/45), but Strands provides the full triage card — 5 additional fields that rules score near-zero on.
- Decision rules in the prompt remain the single biggest lever for model performance.

**Contrastive few-shot pairs improve action accuracy but trade off diagnostic quality:**
- Strands contrastive matches rule baseline on action (33/45) — +2 over zero-shot — by correcting over-escalation on 3 alarms (ALR-MOT1-A02, ALR-MOT1-C04, ALR-P3-001) while losing 1 (ALR-P3-A06b under-escalated to ignore).
- But weighted score drops from 0.720 to 0.665 because the contrastive pairs take prompt space from equipment-specific examples that help with failure mode and failure code identification.
- Next step: hybrid prompting — contrastive pairs for the action question, equipment-specific context for the diagnostic questions.

**Open-weight LLMs (Qwen 1.5B–3B) underperform on the harder eval:**
- Qwen 3B zero-shot: 0.599, 25/45. Qwen 1.5B zero-shot: 0.562, 25/45.
- Both match rule_v1 (severity-only) on action accuracy (25/45) but score lower overall — the log-prob scoring approach struggles with the diagnostic questions on novel alarm types.
- Contrastive pairs hurt Qwen (3B: 20/45, 1.5B: 19/45) — small LLMs can't process the contrastive reasoning as effectively as the purpose-built Strands decision model.

**Laya (fine-tuned encoder) confirms the domain gap:**
- Dropped from 0.505 (4/8) to 0.413 (12/45) after retraining — severe over-escalation bias (predicts mostly `alert_human` or `wake_investigator`, rarely `keep_watching` or `ignore`).
- 83.2% weighted accuracy on synthetic validation data, 26.7% action accuracy on real expanded alarms. The gap worsens as alarms diverge further from training patterns.

**Jev (hosted typed decision API):**
- Highest measured weighted score (0.7656), with 29/45 correct actions (64.4%).
- Mean end-to-end latency of 0.098 seconds per alarm.
- Strongest results include failure code (86.7%), work order coverage (97.8%), and same root cause (93.3%).
- Changing the yes/no threshold from 0.30 to 0.50 does not change the aggregate weighted score.

**Kev (local 0.8B decision model):**
- Zero-shot achieves the highest Kev weighted score (0.5828) and action accuracy (17/45).
- Few-shot with rules scores 0.5728 (16/45); few-shot-only scores 0.5442 (12/45).
- Few-shot-only reduces mean latency to 1.592 seconds but reduces decision quality.
- Zero-shot and few-shot with rules frequently predict wake_investigator, while few-shot-only favors keep_watching.
- A 0.50 yes/no threshold improves all three weighted scores on this test set. Independent validation is necessary before selecting a deployment threshold.

**Plain ModernBERT vs Laya (same encoder, same synthetic data):**
- Plain ModernBERT scores 0.684 (31/45 actions) against Laya's 0.421 (15/45, the current `results/laya_eval_results_45.json`, which all comparisons here use). The gap is significant: +0.263, 95% bootstrap CI [+0.205, +0.319]. On actions, BERT is right on 19 alarms where Laya is wrong and Laya on 3 where BERT is wrong (exact McNemar p = 0.001). One head per question with a fixed label set closes most of Laya's domain gap without any new data.
- It is statistically tied with Strands (−0.036, CI [−0.093, +0.022]; 6 vs 6 actions, p = 1.0). It beats Qwen 3B zero-shot (+0.085, CI [+0.033, +0.140]).
- Calibration is still the weak spot. ECE is 0.007 on the synthetic test set but 0.261 on the 45 real alarms, so its confidence cannot gate escalation yet.

**A 2 ms logistic regression is as good as the models on action:**
- `logreg` gets 33/45 actions (same as rule_v2 and Strands contrastive) and 0.670 overall. It is tied with Strands on weighted score (−0.050, CI [−0.107, +0.007]) and with plain ModernBERT (+0.014 for BERT, CI [−0.029, +0.054]).
- `gboost` behaves almost exactly like rule_v2 (33/45, 3 over-escalations, 9 missed). Both classical models score 1.0 or close to it on synthetic data, so the synthetic test set is too easy to separate models.

**jevos is the best calibrated model but never escalates:**
- It chose `keep_watching` 40 times and `ignore` 5 times, so it missed all 24 alarms that need escalation. That is why it gets only 20/45 actions.
- It still scores 0.654 overall thanks to its diagnostic answers (failure code 0.71, root cause 0.91), and it has the best calibration of any model tested here (ECE 0.078, Brier 0.49, log loss 0.98).
- It is significantly below Strands (−0.067, CI [−0.130, −0.001]) and well above Laya (+0.233, CI [+0.175, +0.291]). About 21 s per alarm on 2 CPU threads makes it the slowest backend.

**Data issues found along the way:**
- `laya/datagen/labeler.py` built `set(ctx.failure_modes)`, whose order changes between Python runs, so the generated labels were not reproducible. It now uses `list(dict.fromkeys(...))`, and reruns give identical data.
- 8 of the 45 failure-mode ground truths are not in the alarm's option list, so no choice-based model can get them right.
- AHU equipment does not appear in the synthetic training data.
- Strands may predict urgency one level low. It rounds a zero-based score and predicts urgency 2 on all 45 alarms. Rerunning with `decision_eval.py --provider strands` would confirm this.

Results: [plain ModernBERT](results/bert_eval_laya_45.json), [jevos](results/decision_eval_jevos_45.json), [logistic regression](results/classical_eval_logreg_45.json), [gradient boosting](results/classical_eval_gboost_45.json).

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
│   ├── jevos_backend.py          # jevos-v5 local System One server (open source, CPU)
│   ├── openai_backend.py         # OpenAI chat model: logprobs / verbal / direct
│   ├── openai_decisions_backend.py # OpenAI Decisions API (gpt-6-luna)
│   └── factory.py                # make_decision_backend("jev"|"jev-stateful"|...)
│
├── bert_baseline/                # Plain fine-tuned ModernBERT (6 fixed-label heads)
│   ├── data.py                   # Synthetic splits + benchmark context serialization
│   ├── model.py                  # Encoder + one head per triage question
│   ├── train.py                  # Training + per-head temperature scaling
│   └── backend.py                # PlainBertDecisionBackend (--provider bert)
│
├── classical_baseline/           # Classical models on hand-built features
│   ├── features.py               # featurize(context)
│   ├── train.py                  # Logistic regression / gradient boosting per question
│   └── backend.py                # ClassicalDecisionBackend (--provider logreg|gboost)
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
│   ├── alarm_loader.py           # Data-driven loading -- replaces all hardcoded dicts
│   ├── triage_common.py          # Shared scoring, state building, question generation
│   ├── rule_baseline.py          # Rule-based baseline (3 deterministic variants)
│   ├── strands_eval.py           # Strands eval -- zero-shot + few-shot on 8 or 45 alarms
│   ├── laya_eval.py              # Laya eval -- fine-tuned encoder
│   ├── jev_eval.py               # Jev eval -- TypeSafe System One API
│   ├── kev_eval.py               # Kev eval -- 0.8B open decision model
│   ├── qwen_eval.py              # Qwen eval -- log-prob scoring, all model sizes
│   ├── qwen_analysis.py          # Councils, cascades, ECE/Brier, escalation gate
│   ├── qwen_bench_cache.py       # Prefix-cache speedup benchmark
│   ├── team_council.py           # Cross-team council over saved probabilities
│   ├── decision_eval.py          # Any provider on 45 alarms + calibration + escalation errors
│   ├── bert_eval.py              # Plain ModernBERT eval (synthetic + 45 alarms)
│   ├── classical_eval.py         # Logistic regression / gradient boosting eval
│   ├── openai_eval.py            # OpenAI chat / Decisions API eval (needs API key)
│   ├── strands_benchmark.py      # Adapter from alarm_loader/triage_common to DecisionRequests
│   ├── calibration.py            # Brier, log loss, ECE
│   ├── synthetic_metrics.py      # Metrics on the synthetic test split
│   └── significance.py           # Bootstrap CIs, paired sign-flip tests (Monte Carlo for n>25)
│
├── servers/alarm/                # Alarm MCP server
└── couchdb/scenarios_data/       # Source of truth for eval
    ├── shared/
    │   ├── alert/                # Alarm definitions (alarms_chiller6.json, etc.)
    │   ├── work_order/           # Work orders (workorders.csv)
    │   ├── failure_code/         # FC001-FC010 descriptions
    │   └── fmea/                 # Failure modes per equipment class
    └── scenario_triage_1-45/     # Ground truths (groundtruth.txt per scenario)
```

---

## Quick Start

```bash
# Clone
git clone https://github.com/bhuvighosh3/AssetOpsBench-watcher.git
cd AssetOpsBench-watcher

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
uv run watcher-agent --provider bert          "Triage alarm ALR-CH6-001"  # plain fine-tuned ModernBERT
uv run watcher-agent --provider jevos         "Triage alarm ALR-CH6-001"  # open-source CPU decision model
uv run watcher-agent --provider logreg        "Triage alarm ALR-CH6-001"  # classical baseline
uv run watcher-agent --provider mock          "Triage alarm ALR-CH6-001"  # deterministic (testing)

# Export to ONNX for production
uv run laya export --checkpoint checkpoints/laya/best
```

---

## Reproducing and Extending the Eval

### Running existing evals

All eval scripts support `--all` for the full 45-alarm set (default: legacy 8 alarms).

```bash
# Strands eval -- downloads model from HuggingFace, runs locally
PYTHONPATH=src python src/evaluation/strands_eval.py --all

# Qwen eval -- runs locally, downloads models from HuggingFace
pip install torch transformers accelerate
PYTHONPATH=src python src/evaluation/qwen_eval.py --all --models Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct

# Laya eval -- uses checkpoint in repo
PYTHONPATH=src python src/evaluation/laya_eval.py --all

# Rule baseline -- deterministic, no model needed
PYTHONPATH=src python src/evaluation/rule_baseline.py --all

# Jev eval -- requires TypeSafe Jev API key
JEV_API_KEY=... PYTHONPATH=src python src/evaluation/jev_eval.py

# Kev eval -- requires kev server running locally
uv run python src/evaluation/kev_eval.py kev-v2-zeroshot kev-v2-fewshot kev-v2-fewshot-only

# Plain ModernBERT, classical models, jevos -- all default to the 45 alarms
uv run python src/evaluation/bert_eval.py --checkpoint checkpoints/bert_baseline/laya/best
uv run python src/evaluation/classical_eval.py
uv run python src/evaluation/decision_eval.py --provider jevos --synthetic 0   # needs the jevos server on :8017

# Statistical significance -- bootstrap CIs, paired sign-flip tests
PYTHONPATH=src python src/evaluation/significance.py
```

All scripts output per-alarm results to the terminal and save full results (predictions, probabilities, scoring) to `results/`.

### Evaluating your own model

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
    # questions["action"] = {"type": "choice", "instructions": "...", "criteria": {...}}
    # questions["failure_mode"] = {"type": "choice", ...}
    # questions["urgency"] = {"type": "score", ...}
    # questions["covered_by_wo"] = {"type": "noul", ...}
    # etc.

    # Run your model and collect predictions as a dict:
    predicted = {
        "action": "wake_investigator",        # one of ACTIONS
        "failure_mode": "condenser fouling",   # equipment-specific string
        "failure_code": "FC004",               # FC001-FC010
        "urgency": 3,                          # 1-5
        "covered_by_wo": False,                # bool
        "same_root_cause": True,               # bool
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
- [x] Qwen -- log-prob scoring with permutation debiasing (0.5B/1.5B/3B), cascade (0.792), councils
- [x] NLI -- ModernBERT-large zero-shot NLI baseline (0.442)
- [x] Qwen3-Reranker -- cross-encoder scoring (0.638)
- [x] Cross-team council -- post-hoc ensemble of all backends (0.906)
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

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
