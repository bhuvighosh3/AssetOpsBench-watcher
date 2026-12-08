# ModernBERT, classical and OpenAI baselines for the Watcher

Three rows of the proposal's model comparison (Section 3), wired into the same
`DecisionBackend` interface and benchmarks as Jev, Laya, Strands, Kev and Qwen.

| Proposal row | Provider | What it is |
|---|---|---|
| Typed decision models (vs Jev) | `openai-decisions` | **OpenAI Decisions API** (`gpt-6-luna`), OpenAI's typed decision model; Jev's input |
| | `openai-decisions-rules` | Same API, given the Strands state text + decision rules |
| Large LLM deciding directly | `openai` | OpenAI chat model, option probabilities read from token logprobs |
| ... with a stated confidence | `openai-verbal` | One JSON call per alarm, answer + confidence for each question |
| ... without confidence | `openai-direct` | One JSON call per alarm, answers only (probability 1 on the pick) |
| Plain fine-tuned encoder | `bert` | ModernBERT-large + one standard linear head per question, no typed interface |
| Classical models | `logreg`, `gboost` | Logistic regression / gradient boosting per question on alarm features |
| Typed decision models (open, CPU) | `jevos` | jevos-v5: open-source (MIT) Jev alternative on a laptop CPU, local `/v1/systemone` server |

The OpenAI backends are implemented and tested against a mocked API, but were
not run: they need a paid OpenAI API key.

## Classical models: results on the 45-alarm benchmark

Trained in seconds on CPU on the same 4,000 synthetic alarms as plain BERT
(`python -m classical_baseline.train`), scored with the team's shared
`triage_common.score_result` (`results/classical_eval_<model>_45.json`).

| Model | Weighted score | Actions correct | Under-escalated | Over-escalated |
|---|---|---|---|---|
| Strands zero-shot (team) | 0.720 | 31/45 | 4 | 10 |
| Rule baseline v2 (team) | 0.691 | 33/45 | 9 | 3 |
| **Logistic regression** | **0.670** | **33/45** | 8 | 4 |
| **Gradient boosting** | **0.660** | **33/45** | 9 | 3 |
| Qwen 3B zero-shot (team) | 0.599 | 25/45 | | |
| Laya (team) | 0.421 | 15/45 | 19 | 11 |

- Logistic regression vs Strands: weighted score −0.050, 95% paired bootstrap
  CI [−0.107, +0.007], so not significantly different; on actions each gets
  alarms the other misses (8 vs 6; exact McNemar p = 0.79).
- Logistic regression vs Laya: 22 vs 4 discordant actions, p = 0.001.
- It behaves like a learned rule baseline (same 33/45 actions as rule v2, 3
  discordant each way): the synthetic labels it learns from are rule-generated.
- Weakest on failure mode (0.36): 8 of 45 ground truths are not among the
  options, and AHU is not in the training data.
- Latency: logistic regression ~1 ms per alarm (all six questions) on CPU;
  gradient boosting ~35-65 ms.
- Reproducible: data, training and scores are identical across runs after the
  labeller fix below.
- On the synthetic test set both are near-perfect (mean accuracy 0.99 / 1.00),
  which says more about the rule-generated labels than about the models.

## What's new

```
src/jev/openai_decisions_backend.py  OpenAIDecisionsBackend (OpenAI Decisions API, POST /v1/decisions)
src/jev/openai_backend.py            OpenAIDecisionBackend (chat model, 3 modes)
src/bert_baseline/                   plain ModernBERT: data, model, train, backend
src/jev/jevos_backend.py             JevosDecisionBackend (jevos server, tolerant answer parsing)
src/classical_baseline/              logistic regression + gradient boosting: features, train, backend
src/evaluation/classical_eval.py     classical models on the synthetic test split + 45-alarm benchmark
src/evaluation/openai_eval.py        OpenAI on the 45-alarm benchmark (+ --synthetic N)
src/evaluation/bert_eval.py          BERT on the synthetic test split + 45-alarm benchmark
src/evaluation/decision_eval.py      ANY provider (strands, kev, laya, ...) on the same two test sets
src/evaluation/strands_benchmark.py  wrapper over the team's alarm_loader + triage_common
src/evaluation/synthetic_metrics.py  accuracy, macro-F1, calibration, missed escalations
src/evaluation/calibration.py        Brier, log loss, ECE
tests: src/jev/tests/test_openai_backend.py, src/bert_baseline/tests/test_data.py,
       src/evaluation/tests/test_calibration_metrics.py
```

`jev/factory.py` and the `watcher-agent --provider` flag now accept
`openai-decisions`, `openai-decisions-rules`, `openai`, `openai-verbal`,
`openai-direct`, `bert`, `jevos`, `logreg` and `gboost`.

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

1. **The team's triage benchmark, 45 alarms by default** (the test set in
   `shared/alert/split.json`, same as `strands_eval.py --all`): chiller 13,
   hydraulic pump 12, pump 9, motor 5, AHU 4, compressor 2. Alarms, ground
   truths and failure-mode options come from the team's `alarm_loader.py`;
   state text, questions and `score_result` from `triage_common.py`, so
   OpenAI and BERT numbers line up with Strands, Laya and Qwen directly.
   `--legacy-8` switches every script back to the original 8 alarms.
   Yes/no answers are scored at threshold 0.30 (Strands) and 0.50 (Kev).
   Result files get a `_45` suffix, like the team's (`*_results_45.json`).
2. **Synthetic test split** (`data/bert_baseline/test.jsonl`): held-out alarms
   from Laya's own generator and rule labeller, split by alarm. This is where
   Brier, ECE and missed-escalation rate are measured on hundreds of alarms.

## Caveats to keep in mind when reading the numbers

- **Few-shot is clean on the 45-alarm set**: examples come from a separate
  few-shot pool (`ALR-FS-*`) that never overlaps the test alarms. With
  `--legacy-8` the old hard-coded examples are used, and those *are* the test
  alarms, so legacy few-shot scores are leaked.
- **8 of the 45 failure-mode answers are not among the options**, so no model
  can get them and failure-mode accuracy tops out at 37/45: five are
  `unknown` (ALR-CH6-003, CH6-A03b, CH6-D03, MP1-A05, AHU2-D05) and three
  hydraulic-pump alarms are labelled with pump/compressor modes
  (ALR-MP1-001 `impeller wear`, MP1-B03 `piston ring wear`, MP1-B08
  `intercooler fouling`). The last three look like labelling slips worth
  checking.
- **Strands urgency.** `strands_v2_results_45.json` predicts urgency 2 for all
  45 alarms (true urgency ranges 1-5). `strands_eval.py` uses `round(score)`,
  but Strands numbers score levels from zero. `decision_eval.py` reads the
  most likely level from the per-level probabilities instead; running it with
  `--provider strands` confirms or rules this out.
- **Synthetic labeller fix** (`laya/datagen/labeler.py`): failure modes were
  put in a `set`, whose iteration order changes with every Python process, so
  tied failure-mode labels (~5% of alarms) differed between runs with the same
  seed. They are now kept in list order, which makes generated data identical
  across runs. Earlier Laya/BERT checkpoints are unaffected, but regenerating
  their data now gives slightly different (deterministic) labels.
- **AHU is not in the synthetic training data.** Laya's generator covers
  pump, chiller, motor, compressor and hydraulic pump, so plain BERT (like
  Laya) has never seen an AHU; its AHU failure-mode answers are near chance.
- **Synthetic labels come from rules.** BERT learns those rules from
  training data; OpenAI only sees the Strands decision rules in its prompt,
  which differ. Expect BERT to win on the synthetic set; the 45-alarm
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
              src/bert_baseline/tests/test_data.py \
              src/classical_baseline/tests/test_classical.py \
              src/jev/tests/test_jevos_backend.py -v

# 2. Synthetic data (5,000 alarms, split by alarm 80/10/10)
uv run python -m bert_baseline.data --n-alarms 5000

# 2b. Classical models (CPU, ~15 s to train, ~30 s to score both)
uv run python -m classical_baseline.train
uv run python src/evaluation/classical_eval.py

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
uv run python src/evaluation/openai_eval.py --api decisions --runs 3
uv run python src/evaluation/openai_eval.py --api decisions --synthetic 200 --skip-benchmark

# 4b. OpenAI chat model ("large LLM deciding directly"): all modes, zero-shot, 3 runs each
uv run python src/evaluation/openai_eval.py --modes logprobs verbal direct \
    --variants zeroshot --runs 3 --price-in 0.40 --price-out 1.60

#    Few-shot / contrastive variants (few-shot pool, no leakage on the 45-alarm set)
uv run python src/evaluation/openai_eval.py --variants fewshot fewshot-only contrastive --runs 1 \
    --price-in 0.40 --price-out 1.60 --out results/openai_chat_fewshot_45.json

#    Option-order robustness (shuffles A/B/C... per call)
uv run python src/evaluation/openai_eval.py --shuffle-options --runs 3 \
    --out results/openai_chat_shuffled_45.json

# 5. OpenAI on the same synthetic test alarms as BERT (calibration, miss rate)
uv run python src/evaluation/openai_eval.py --synthetic 200 --skip-benchmark \
    --modes logprobs verbal --price-in 0.40 --price-out 1.60

#    Any script: add --legacy-8 to score the original 8 alarms instead of 45

# 6. Use any of them live in the Watcher
uv run watcher-agent --provider openai-decisions "Triage alarm ALR-CH6-001"
uv run watcher-agent --provider openai "Triage alarm ALR-CH6-001"
BERT_CHECKPOINT=checkpoints/bert_baseline/laya/best uv run watcher-agent --provider bert "Triage alarm ALR-CH6-001"
```

`--price-in/--price-out` are USD per 1M tokens (gpt-4.1-mini: $0.40 / $1.60).
Omit them and the results still record token counts.

**Rough API spend** with gpt-4.1-mini: logprobs mode sends about 7k input
tokens per benchmark alarm (6 calls) and about 4.4k per synthetic alarm.
Step 4b on 45 alarms (3 modes × 3 runs) is about $1.50; step 5 with 200
alarms is about $0.35 per mode. The Decisions API (4a) costs under a cent.

## jevos: an open decision model no teammate has run

jevos (github.com/feder-cr/jev, MIT) is an open-source alternative to Jev:
a single CPU binary plus an OpenVINO int8 model (~1 GB RAM) serving the same
System One API (`POST /v1/systemone`, port 8017). No GPU, no API key.

```bash
# from https://github.com/feder-cr/jev/releases/tag/jevos-v5
tar -xzf jev-linux-x64.tar.gz && cd jev && unzip ../jevos-v5-openvino-int8.zip
env -u JEV_API_KEY ./jev serve &          # with JEV_API_KEY set it demands that key on every call
uv run python src/evaluation/decision_eval.py --provider jevos --synthetic 500
```

Notes from its source (`src/server.cpp`, `src/wire.cpp`): the request must
name a model (`jev-latest` or any `jev-*` alias); score answers come keyed by
zero-based level index (`"0"`-`"4"`, with a `legend`), which the backend maps
to urgency 1-5; choice answers are `{option: probability}`. Limits: 8,000
characters per text field, 26 choice options, 2-10 score levels, 8,192-token
context; the benchmark state is ~4,400 characters. Colab notebook:
`jevos_45_alarm_eval.ipynb` (CPU runtime is enough).

## Open decision models with no API key (Strands, Kev, Laya)

`decision_eval.py` scores any provider exactly like `bert_eval.py` scores
BERT: the 45-alarm benchmark plus the same synthetic test alarms. Strands
Decider 2B is the fastest open one (~1 s per alarm for all six questions in
Bhuvi's runs, vs ~1.4 s for Kev 0.8B) and runs on Colab's free T4.

```bash
pip install strands-decider              # into Colab's own Python, not the uv env
nohup strands-decider serve StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 \
    --port 8000 --device cuda > strands.log 2>&1 &
uv run python -m bert_baseline.data --n-alarms 5000      # same seed -> same test set as BERT
uv run python src/evaluation/decision_eval.py --provider strands --synthetic 500
```

On the 45 alarms this should land near the team's strands-v2-zeroshot 0.720
(0.766 with `--legacy-8`). It may differ on urgency: `strands_eval.py` uses
`round(score)`, while this reads the most likely level from the per-level
probabilities (Strands numbers score levels from zero, which this maps to
1-5). The raw per-level probabilities are saved so the two readings can be
compared.

## Outputs

| File | Contents |
|---|---|
| `results/openai_decisions_results_45.json` | Decisions API per input style: median/min/max over runs, per-alarm probabilities, calibration, refusals, API latency, cost |
| `results/openai_decisions_synthetic.json` | Decisions API on the synthetic test alarms |
| `results/openai_chat_results_45.json` | chat model per setup: median/min/max over runs, per-alarm predictions and probabilities, calibration, tokens, cost, run-to-run disagreement |
| `results/openai_chat_synthetic.json` | chat model synthetic test metrics per mode |
| `results/decision_eval_<provider>_45.json` | benchmark + synthetic metrics for any provider (e.g. Strands), latency per alarm |
| `results/decision_eval_jevos_45.json` | jevos on the 45 alarms + synthetic test set |
| `results/classical_eval_<logreg|gboost>_45.json` | classical models: synthetic metrics, latency, 45-alarm benchmark per alarm |
| `results/bert_eval_<format>_45.json` | synthetic metrics (raw and temperature-scaled), latency, throughput, 45-alarm benchmark |

Files without `_45` are from `--legacy-8` runs (e.g. the earlier `bert_eval_laya.json`).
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
