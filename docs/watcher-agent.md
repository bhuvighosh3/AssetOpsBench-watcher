# Watcher Agent — Typed Decision Models for Alarm Triage

The Watcher agent is a fast alarm triage system that uses **typed decision models** (Jev, Laya, Kev) instead of LLMs for high-volume, always-on industrial alarm processing. It answers 6 structured questions per alarm in milliseconds with calibrated probabilities.

## Why a Watcher?

In AssetOpsBench's real chiller history, only 7.1% of alerts led to any repair. The existing LLM agents are too slow and expensive to check every machine every few minutes. The Watcher provides:

- **~100x cheaper** than LLM per alarm (~$0.001 vs ~$0.05–0.15)
- **~100x faster** (<100ms vs 5–30 seconds)
- **Calibrated probabilities** for every decision
- **Statistical miss-rate bounds** via conformal risk control

The LLM investigator is reserved for the ~15–25% of alarms the Watcher escalates.

## Architecture

```
Alarm arrives
    │
    ▼
┌─────────────────────────────┐
│  Watcher (Jev/Laya/Kev)     │  ← Fast typed decision model
│  6 questions per alarm       │
│  Calibrated probabilities    │
└──────────┬──────────────────┘
           │
    ┌──────┴──────┐
    │             │
  ignore     wake_investigator
  keep_watching   alert_human
                  │
                  ▼
        ┌─────────────────┐
        │  LLM Investigator │  ← Existing AssetOpsBench agent
        │  (Claude/Llama)   │
        │  Full diagnosis    │
        └─────────────────┘
```

## The 6 Triage Questions

| # | Question | Type | Options |
|---|----------|------|---------|
| 1 | What action to take? | multiple_choice | ignore, keep_watching, wake_investigator, alert_human |
| 2 | Which failure mode? | multiple_choice | From failure mode catalog |
| 3 | Which failure code? | multiple_choice | FC001–FC010 |
| 4 | How urgent? | rating | 1 (routine) – 5 (immediate danger) |
| 5 | Covered by open WO? | yes_no | — |
| 6 | Same root cause as another alarm? | yes_no | — |

## Quick Start

### With mock backend (no API key needed)

```bash
uv sync
uv run watcher-agent --provider mock "Triage alarm ALR-CH6-001"
```

### With Jev API

```bash
export JEV_API_KEY=<your-key>
export JEV_BASE_URL=https://api.typesafe.ai  # default

# Start CouchDB and load alarm data
docker compose -f src/couchdb/docker-compose.yaml up -d

uv run watcher-agent "Triage alarm ALR-CH6-001"
uv run watcher-agent --show-trajectory "Triage alarm ALR-P3-001"
```

### CLI flags

| Flag | Description |
|------|-------------|
| `--provider {jev,mock}` | Decision backend (default: jev) |
| `--show-trajectory` | Print decision details |
| `--json` | Output as JSON |
| `--run-id ID` | Persist run for evaluation |
| `--scenario-id ID` | Tag for benchmarking |

## Decision Backend Abstraction (`src/jev/`)

The `DecisionBackend` ABC is provider-agnostic — Jev, Laya, and Kev all implement the same interface:

```python
from jev import make_decision_backend, DecisionRequest, ChoiceOption

backend = make_decision_backend("jev")  # or "mock", "laya", "kev"

result = await backend.decide(DecisionRequest(
    question_id="q1",
    question_text="What action should be taken?",
    question_type="multiple_choice",
    options=[
        ChoiceOption(label="ignore", description="No action needed"),
        ChoiceOption(label="wake_investigator", description="Escalate"),
    ],
))

print(result.chosen)         # "wake_investigator"
print(result.probabilities)  # {"ignore": 0.29, "wake_investigator": 0.71}
```

### Supported providers

| Provider | Model | Status |
|----------|-------|--------|
| `jev` | TypeSafe Jev API (closed, zero-shot) | Ready |
| `jev-fewshot` | Jev with retrieved training examples | Ready |
| `jev-stateful` | Jev with persistent decision memory | Ready |
| `strands` | [Strands Decider](https://github.com/strands-labs/strands-decider) (open, self-hosted, 2B–26B) | Ready |
| `strands-fewshot` | Strands Decider with retrieved examples | Ready |
| `strands-stateful` | Strands Decider with persistent decision memory | Ready |
| `mock` | Deterministic fixtures for testing | Ready |
| `laya` | ModernBERT 421M (open, fine-tunable) | Ready |
| `laya-fewshot` | Laya with retrieved training examples | Ready |
| `kev` | Qwen-based 0.8B–27B (open, LoRA) | Planned |
| `openai-decisions` | OpenAI Decisions API (`gpt-6-luna`), typed decision model, Jev-style input | Ready |
| `openai-decisions-rules` | Same, given the Strands state + decision rules | Ready |
| `openai` | OpenAI LLM baseline, option probabilities from logprobs | Ready |
| `openai-verbal` / `openai-direct` | OpenAI LLM, JSON answers with / without stated confidence | Ready |
| `bert` | Plain fine-tuned ModernBERT, standard classification heads | Ready |
| `jevos` | jevos-v5: open-source CPU decision model (run `./jev serve` first) | Ready |
| `logreg` / `gboost` | Classical baselines: logistic regression / gradient boosting per question | Ready |

See [openai-bert-baselines.md](openai-bert-baselines.md) for how to train and evaluate the two baselines.

### With Strands Decider (open source, self-hosted)

```bash
# Install and start the model server
pip install strands-decider
strands-decider serve StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 --port 8000

# In another terminal
export STRANDS_BASE_URL=http://localhost:8000  # default
uv run watcher-agent --provider strands "Triage alarm ALR-CH6-001"
```

## Alarm MCP Server (`src/servers/alarm/`)

6 tools for alarm data access:

| Tool | Description |
|------|-------------|
| `list_active_alarms` | Active alarms, filtered by equipment/severity/site |
| `get_alarm` | Single alarm details |
| `get_alarm_history` | Alarm history for an asset |
| `get_alarm_rules` | Alarm rule catalog |
| `acknowledge_alarm` | Mark alarm acknowledged |
| `get_asset_alarm_summary` | Aggregated alarm stats |

## Alarm Data

Synthetic alarm data for existing AssetOpsBench assets:

| File | Assets | Alarms |
|------|--------|--------|
| `alarms_chiller6.json` | Chiller 6 | 4 (flow, efficiency, approach, temp) |
| `alarms_pump3.json` | PUMP3 | 2 (vibration; one covered by WO 1000046) |
| `alarms_metro_pump.json` | mp_1 | 2 (pressure, flow) |
| `alarm_rules.json` | All | 8 rule definitions |

## Triage Scenarios

4 benchmark scenarios for evaluating alarm triage:

| Scenario | Alarm | Key test |
|----------|-------|----------|
| `scenario_triage_1` | ALR-CH6-001 (Chiller 6 flow) | action=wake_investigator, root cause shared |
| `scenario_triage_2` | ALR-P3-001 (Pump 3 vibration) | covered_by_wo=true |
| `scenario_triage_3` | ALR-MP1-001 (Metro pump pressure) | same_root_cause=true |
| `scenario_triage_4` | ALR-CH6-003 (Chiller 6 approach, 8x/7d) | action=ignore (nuisance alarm) |

## Triage Scorer

The `triage` scorer evaluates each of the 6 fields independently:

- **action**: exact match
- **failure_mode**: fuzzy string match (≥0.6 similarity)
- **failure_code**: exact match (case-insensitive)
- **urgency**: delta-1 tolerance (within 1 = 50% credit)
- **covered_by_wo**: exact boolean
- **same_root_cause**: exact boolean + related alarm match

Weighted composite: action 25%, failure_mode 20%, failure_code 15%, urgency 15%, covered_by_wo 15%, same_root_cause 10%.

## Running Tests

```bash
# Watcher-specific tests (no CouchDB needed)
uv run pytest src/jev/ src/agent/watcher_agent/tests/ src/evaluation/tests/test_triage_scorer.py -v

# Full suite
uv run pytest src/ -k "not integration"
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `JEV_API_KEY` | _(required for jev)_ | TypeSafe Jev API key |
| `JEV_BASE_URL` | `https://api.typesafe.ai` | Jev API endpoint |
| `STRANDS_BASE_URL` | `http://localhost:8000` | Strands Decider server endpoint |
| `COUCHDB_URL` | `http://localhost:5984` | CouchDB connection |
| `ALERT_DBNAME` | `alert` | Alert database name |

## File Layout

```
src/jev/                          # Decision backend abstraction
  __init__.py, models.py, base.py, client.py, mock.py, factory.py
  tests/

src/agent/watcher_agent/          # Watcher agent runner
  __init__.py, runner.py, cli.py, questions.py, context.py
  tests/

src/servers/alarm/                # Alarm MCP server
  __init__.py, main.py, models.py
  tests/

src/evaluation/scorers/triage.py  # Triage scorer

src/couchdb/scenarios_data/
  shared/alert/                   # Alarm data files
  scenario_triage_{1..4}/         # Triage benchmark scenarios
```
