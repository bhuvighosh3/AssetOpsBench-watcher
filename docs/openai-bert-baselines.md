# OpenAI and plain-ModernBERT baselines for the Watcher

Two rows of the proposal's model comparison (Section 3), wired into the same
`DecisionBackend` interface and benchmarks as Jev, Laya, Strands and Kev.

| Proposal row | Provider | What it is |
|---|---|---|
| Typed decision models (vs Jev) | `openai-decisions` | **OpenAI Decisions API** (`gpt-6-luna`), OpenAI's typed decision model; Jev's input |
| | `openai-decisions-rules` | Same API, given the Strands state text + decision rules |
| Large LLM deciding directly | `openai` | OpenAI chat model, option probabilities read from token logprobs |
| ... with a stated confidence | `openai-verbal` | One JSON call per alarm, answer + confidence for each question |
| ... without confidence | `openai-direct` | One JSON call per alarm, answers only (probability 1 on the pick) |
| Plain fine-tuned encoder | `bert` | ModernBERT-large + one standard linear head per question, no typed interface |

## What's new

```
src/jev/openai_decisions_backend.py  OpenAIDecisionsBackend (OpenAI Decisions API, POST /v1/decisions)
src/jev/openai_backend.py            OpenAIDecisionBackend (chat model, 3 modes)
src/bert_baseline/                   plain ModernBERT: data, model, train, backend
src/evaluation/openai_eval.py        OpenAI on the 8-alarm benchmark (+ --synthetic N)
src/evaluation/bert_eval.py          BERT on the synthetic test split + 8-alarm benchmark
src/evaluation/decision_eval.py      ANY provider (strands, kev, laya, ...) on the same two test sets
src/evaluation/strands_benchmark.py  shared loader for the Strands/Kev 8-alarm benchmark
src/evaluation/synthetic_metrics.py  accuracy, macro-F1, calibration, missed escalations
src/evaluation/calibration.py        Brier, log loss, ECE
tests: src/jev/tests/test_openai_backend.py, src/bert_baseline/tests/test_data.py,
       src/evaluation/tests/test_calibration_metrics.py
```

`jev/factory.py` and the `watcher-agent --provider` flag now accept
`openai-decisions`, `openai-decisions-rules`, `openai`, `openai-verbal`,
`openai-direct` and `bert`.

### OpenAI Decisions API

OpenAI's typed decision endpoint (DevDay, Sept 2026; public beta Oct 2026),
the direct counterpart of Jev. One request per alarm: a shared `input` plus
the six Watcher questions as typed questions.

| Watcher question | Decisions type | Probabilities used |
|---|---|---|
| action, failure mode, failure code | `choice` | `probabilities` per choice value |
| urgency 1–5 | `score` (5 levels) | `probabilities` per level; we pick the most likely level, not the rounded `score` |
| covered by WO, same root cause | `predicate` | yes = `probability` |

Refusals get a uniform distribution and are counted (`refusals` in the
results). The backend calls `/v1/decisions` over HTTP, so the repo's pinned
`openai` 2.x SDK (which has no `client.decisions`) does not need upgrading.
Price: $0.10 per 1M input tokens, no output charge, so the full eval costs
well under a cent.

## Two test sets

1. **8-alarm benchmark** (`strands_eval.py`): the one Strands and Kev were
   scored on. Same state text, rules, questions, ground truth and
   `score_result`, so OpenAI and BERT numbers line up with theirs directly.
   Yes/no answers are scored at threshold 0.30 (Strands) and 0.50 (Kev).
2. **Synthetic test split** (`data/bert_baseline/test.jsonl`): held-out alarms
   from Laya's own generator and rule labeller, split by alarm. Eight alarms
   are too few for calibration or miss rates, so this is where Brier, ECE
   and missed-escalation rate mean something.

## Caveats to keep in mind when reading the numbers

- **Few-shot is leaked.** The few-shot examples in `strands_eval.py` are the
  8 benchmark alarms with their answers. Treat few-shot scores as an upper
  bound and report zero-shot as the headline.
- **ALR-CH6-003's failure mode is "unknown"**, which is not an option for any
  model, so failure-mode accuracy on the benchmark tops out at 7/8.
- **Synthetic labels come from rules.** BERT learns those rules from
  training data; OpenAI only sees the Strands decision rules in its prompt,
  which differ. Expect BERT to win on the synthetic set; the 8-alarm
  benchmark is the fairer head-to-head.
- **BERT input format.** `--input-format laya` (default) gives the plain
  model the same alarm text Laya's serializer writes, so the comparison
  isolates the typed interface. That text leaves out work-order failure codes
  and which machine the other alarms are on, which the synthetic yes/no
  labels depend on. `--input-format full` adds them, to show how much the
  input itself matters.
- **Decisions API is in public beta** and `gpt-6-luna` is its only model, so
  details may change; rerun if OpenAI updates it. Jev-style input carries no
  decision rules, exactly like Jev, so compare `openai-decisions-jev` with Jev
  and `openai-decisions-rules` with Strands/Kev.
- **Logprobs need a non-reasoning model** (default `gpt-4.1-mini`;
  `gpt-4o-mini` also works). Reasoning models return no logprobs; the
  backend then falls back to the text answer and the results report
  `logprobs_missing > 0`.

## Run it (Colab or any machine with a GPU)

ModernBERT-large training wants a GPU (T4 works with fp16; L4/A100 use
bf16). The OpenAI eval runs anywhere.

```bash
# 0. Get the code (private repo: upload the zip, or clone with a token)
cd AssetOpsBench-watcher-main
pip install uv && uv sync --group laya --group dev      # Python >= 3.12

# 1. Tests (no GPU, no API key)
uv run pytest src/jev/tests/test_openai_backend.py src/jev/tests/test_openai_decisions_backend.py \
              src/evaluation/tests/test_calibration_metrics.py \
              src/evaluation/tests/test_decision_eval.py \
              src/bert_baseline/tests/test_data.py -v

# 2. Synthetic data (5,000 alarms, split by alarm 80/10/10)
uv run python -m bert_baseline.data --n-alarms 5000

# 3. Train plain BERT (same backbone as Laya), then evaluate
uv run python -m bert_baseline.train --input-format laya
uv run python src/evaluation/bert_eval.py --checkpoint checkpoints/bert_baseline/laya/best

#    Optional: richer input, and a quick smoke run on ModernBERT-base
uv run python -m bert_baseline.train --input-format full
uv run python src/evaluation/bert_eval.py --checkpoint checkpoints/bert_baseline/full/best
uv run python -m bert_baseline.train --base-model answerdotai/ModernBERT-base --epochs 1 \
    --out checkpoints/bert_baseline/smoke

# 4a. OpenAI Decisions API (gpt-6-luna): Jev-style and rules input, 3 runs each,
#     then the same 200 synthetic test alarms BERT was scored on
export OPENAI_API_KEY=sk-...
uv run python src/evaluation/openai_eval.py --api decisions --runs 3 \
    --out results/openai_decisions_results.json
uv run python src/evaluation/openai_eval.py --api decisions --synthetic 200 --skip-benchmark \
    --out results/openai_decisions_synthetic.json

# 4b. OpenAI chat model ("large LLM deciding directly"): all modes, zero-shot, 3 runs each
uv run python src/evaluation/openai_eval.py --modes logprobs verbal direct \
    --variants zeroshot --runs 3 --price-in 0.40 --price-out 1.60

#    Few-shot variants (leaked; for parity with Strands/Kev tables only)
uv run python src/evaluation/openai_eval.py --variants fewshot fewshot-only --runs 1 \
    --price-in 0.40 --price-out 1.60 --out results/openai_eval_fewshot.json

#    Option-order robustness (shuffles A/B/C... per call)
uv run python src/evaluation/openai_eval.py --shuffle-options --runs 3 \
    --out results/openai_eval_shuffled.json

# 5. OpenAI on the same synthetic test alarms as BERT (calibration, miss rate)
uv run python src/evaluation/openai_eval.py --synthetic 200 --skip-benchmark \
    --modes logprobs verbal --price-in 0.40 --price-out 1.60 \
    --out results/openai_eval_synthetic.json

# 6. Use any of them live in the Watcher
uv run watcher-agent --provider openai-decisions "Triage alarm ALR-CH6-001"
uv run watcher-agent --provider openai "Triage alarm ALR-CH6-001"
BERT_CHECKPOINT=checkpoints/bert_baseline/laya/best uv run watcher-agent --provider bert "Triage alarm ALR-CH6-001"
```

`--price-in/--price-out` are USD per 1M tokens (gpt-4.1-mini: $0.40 / $1.60).
Omit them and the results still record token counts.

**Rough API spend** with gpt-4.1-mini: logprobs mode sends about 7k input
tokens per benchmark alarm (6 calls) and about 4.4k per synthetic alarm.
Step 4 (3 modes × 3 runs) is well under $1; step 5 with 200 alarms is about
$0.35 per mode.

## Open decision models with no API key (Strands, Kev, Laya)

`decision_eval.py` scores any provider exactly like `bert_eval.py` scores
BERT: the 8-alarm benchmark plus the same synthetic test alarms. Strands
Decider 2B is the fastest open one (~1 s per alarm for all six questions in
Bhuvi's runs, vs ~1.4 s for Kev 0.8B) and runs on Colab's free T4.

```bash
pip install strands-decider              # into Colab's own Python, not the uv env
nohup strands-decider serve StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 \
    --port 8000 --device cuda > strands.log 2>&1 &
uv run python -m bert_baseline.data --n-alarms 5000      # same seed -> same test set as BERT
uv run python src/evaluation/decision_eval.py --provider strands --synthetic 500
```

On the benchmark this should land near Bhuvi's strands-v2-zeroshot 0.766.
It may differ on urgency: her eval used `round(score)`, while this reads
the most likely level from the per-level probabilities (Strands numbers
score levels from zero, which this maps to 1-5). The raw per-level
probabilities are saved so the two readings can be compared.

## Outputs

| File | Contents |
|---|---|
| `results/openai_decisions_results.json` | Decisions API per input style: median/min/max over runs, per-alarm probabilities, calibration, refusals, API latency, cost |
| `results/openai_decisions_synthetic.json` | Decisions API on the synthetic test alarms |
| `results/openai_eval_results.json` | per setup: median/min/max over runs, per-alarm predictions and probabilities, calibration, tokens, cost, run-to-run disagreement |
| `results/openai_eval_synthetic.json` | synthetic test metrics per mode |
| `results/decision_eval_<provider>.json` | benchmark + synthetic metrics for any provider (e.g. Strands), latency per alarm |
| `results/bert_eval_<format>.json` | synthetic metrics (raw and temperature-scaled), latency, throughput, 8-alarm benchmark |
| `checkpoints/bert_baseline/<format>/best/training_metadata.json` | training curve, fitted temperatures, val NLL before/after |

## Design notes

- **OpenAI logprobs mode** asks one question per call with lettered options
  and `max_tokens=1`, reads `top_logprobs=20` on that token, merges variants
  like `"A"` and `" A"`, and renormalises over the valid letters. The share
  of probability that landed on valid letters is saved as
  `logprob_valid_mass_*`, a check that the model followed the format.
- **Plain BERT** is a deliberately standard recipe: [CLS] pooling, dropout,
  one `nn.Linear` per question, fixed label sets, hard-label cross-entropy,
  AdamW with linear warmup/decay, best epoch by validation loss, then one
  temperature per head fitted on validation. At inference its distribution
  is restricted to the options the question offers and renormalised.
- In the live Watcher, request contexts come from
  `agent/watcher_agent/questions.py`, which (like Laya's serializer) does not
  carry the extra `full`-format fields, so a `full` checkpoint sees less
  there than in evaluation.
