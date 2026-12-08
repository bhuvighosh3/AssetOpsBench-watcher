#!/usr/bin/env python3
"""Evaluate an OpenAI model as the Watcher's decision model.

Runs OpenAI backends on the team's triage benchmark: the 45-alarm test set
by default (same as ``strands_eval.py --all``), or the original 8 alarms with
``--legacy-8``.  Same state text, rules, questions, ground truth and
``score_result`` as Strands / Kev / Laya / Qwen (``evaluation.triage_common``),
so the numbers drop straight into the team's comparison.

Modes (see ``jev/openai_backend.py``):
    logprobs  option probabilities read from token logprobs   (default)
    verbal    JSON answers with a stated confidence
    direct    JSON answers, no confidence

Variants (same as Strands/Kev):
    zeroshot      state + decision rules                       (headline)
    fewshot       state + rules + worked examples
    fewshot-only  state + worked examples

Few-shot examples come from the separate few-shot pool in ``split.json``
(never the test alarms).  With ``--legacy-8`` the old hard-coded examples are
used, which ARE the test alarms, so legacy few-shot scores are leaked.

OpenAI Decisions API (``--api decisions``, model gpt-6-luna): OpenAI's typed
decision model, the counterpart of Jev.  One call per alarm, six typed
questions.  Input styles:
    jev    the structured alarm state Jev gets (Jev vs OpenAI Decisions)
    rules  the Strands state text + decision rules (vs Strands/Kev/chat LLM)

Examples:
    export OPENAI_API_KEY=...
    uv run python src/evaluation/openai_eval.py --api decisions           # Decisions API, both input styles
    uv run python src/evaluation/openai_eval.py                       # logprobs, zeroshot, 3 runs
    uv run python src/evaluation/openai_eval.py --modes logprobs verbal direct \
        --variants zeroshot fewshot fewshot-only --model gpt-4.1-mini \
        --price-in 0.40 --price-out 1.60
    uv run python src/evaluation/openai_eval.py --shuffle-options     # option-order robustness
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation import calibration, strands_benchmark, synthetic_metrics  # noqa: E402
from bert_baseline.data import context_from_benchmark  # noqa: E402
from jev.openai_backend import OpenAIDecisionBackend  # noqa: E402
from jev.openai_decisions_backend import OpenAIDecisionsBackend  # noqa: E402

BENCH = strands_benchmark.load()
to_predicted = strands_benchmark.to_predicted

# Published Decisions API price (gpt-6-luna): input only, no output charge.
DECISIONS_PRICE_IN, DECISIONS_PRICE_OUT = 0.10, 0.0


def make_requests(alarm_id: str, alarm: dict, variant: str):
    """Benchmark requests carrying both the Strands state text and the
    structured alarm context (the latter is what Jev-style input reads)."""
    ctx = context_from_benchmark(alarm_id, alarm, BENCH.ALL_ALARMS)
    return strands_benchmark.make_requests(BENCH, alarm_id, alarm, variant, context=ctx)


def build_setups(args) -> list[tuple[str, object, str]]:
    """(name, backend factory, variant) for every configuration to run."""
    setups = []
    if args.api == "decisions":
        for style in args.input_styles:
            variants = args.variants if style == "rules" else ["zeroshot"]  # jev input has no prompt variants
            for variant in variants:
                name = f"openai-decisions-{style}" + (f"-{variant}" if style == "rules" else "")
                setups.append((name, lambda s=style: OpenAIDecisionsBackend(model=args.model, input_style=s), variant))
    else:
        for mode in args.modes:
            for variant in args.variants:
                name = f"openai-{mode}-{variant}" + ("-shuffled" if args.shuffle_options else "")
                setups.append((name, lambda m=mode: OpenAIDecisionBackend(
                    model=args.model, mode=m, shuffle_options=args.shuffle_options), variant))
    return setups


def _summary(rows: list[dict], key: str) -> dict:
    n = len(rows)
    return {
        "avg_weighted_score": round(sum(r[key]["weighted_score"] for r in rows) / n, 4),
        "action_accuracy": f"{sum(r[key]['fields']['action']['score'] == 1.0 for r in rows)}/{n}",
        "per_field_avg": {
            f: round(sum(r[key]["fields"][f]["score"] for r in rows) / n, 4) for f in BENCH.WEIGHTS
        },
    }


async def run_once(backend: OpenAIDecisionBackend, variant: str, args) -> dict:
    backend.reset_usage()
    results = {}
    cal_pairs: dict[str, list] = {q: [] for q in BENCH.WEIGHTS}
    for alarm_id, alarm in BENCH.ALARMS.items():
        reqs = make_requests(alarm_id, alarm, variant)
        t0 = time.perf_counter()
        res = await backend.decide_batch(reqs)
        latency = time.perf_counter() - t0

        gt = BENCH.GROUND_TRUTHS[alarm_id]
        pred_030 = to_predicted(reqs, res, 0.30)
        pred_050 = to_predicted(reqs, res, 0.50)
        probs = {r.question_id: x.probabilities for r, x in zip(reqs, res)}
        labels = strands_benchmark.true_labels(gt)
        for q in cal_pairs:
            cal_pairs[q].append((probs[q], labels[q]))

        results[alarm_id] = {
            "predicted": pred_030,
            "probabilities": probs,
            "ground_truth": gt,
            "scoring": BENCH.score_result(pred_030, gt),
            "scoring_threshold_050": BENCH.score_result(pred_050, gt),
            "latency_s": round(latency, 3),
        }
        ok = "Y" if pred_030["action"] == gt["action"] else "N"
        print(f"  {alarm_id}: {latency:5.2f}s action={pred_030['action']:<18} "
              f"gt={gt['action']:<18} [{ok}] score={results[alarm_id]['scoring']['weighted_score']:.3f}",
              flush=True)

    rows = list(results.values())
    n = len(rows)
    usage = dict(backend.usage)
    summary = {
        **_summary(rows, "scoring"),
        "yes_threshold": 0.30,
        "threshold_050": _summary(rows, "scoring_threshold_050"),
        "avg_latency_s_per_alarm": round(sum(r["latency_s"] for r in rows) / n, 3),
        "usage": usage,
        "calls_per_alarm": round(usage["calls"] / n, 2),
        "calibration": calibration.summarize(cal_pairs),
    }
    if args.price_in is not None and args.price_out is not None:
        cost = (usage["prompt_tokens"] * args.price_in + usage["completion_tokens"] * args.price_out) / 1e6
        summary["cost_usd"] = round(cost, 6)
        summary["cost_usd_per_1k_alarms"] = round(cost / n * 1000, 4)
    if backend.diagnostics and "refusals" in backend.diagnostics[0]:  # Decisions API
        summary["refusals"] = sum(len(d["refusals"]) for d in backend.diagnostics)
        summary["median_api_latency_ms"] = statistics.median(d["latency_ms"] for d in backend.diagnostics)
    if backend.diagnostics and "valid_letter_mass" in backend.diagnostics[0]:
        masses = [d["valid_letter_mass"] for d in backend.diagnostics]
        summary["logprob_valid_mass_min"] = round(min(masses), 4)
        summary["logprob_valid_mass_mean"] = round(sum(masses) / len(masses), 4)
        summary["logprobs_missing"] = sum(not d["had_logprobs"] for d in backend.diagnostics)
    return {"summary": summary, "results": results}


def aggregate(runs: list[dict]) -> dict:
    """Median and range across repeated runs (proposal: >=3 runs per setup)."""
    def stat(vals):
        return {"median": round(statistics.median(vals), 4), "min": round(min(vals), 4),
                "max": round(max(vals), 4)}

    s = [r["summary"] for r in runs]
    out = {
        "n_runs": len(runs),
        "avg_weighted_score": stat([x["avg_weighted_score"] for x in s]),
        "action_correct": stat([int(x["action_accuracy"].split("/")[0]) for x in s]),
        "per_field_avg": {f: stat([x["per_field_avg"][f] for x in s]) for f in BENCH.WEIGHTS},
        "avg_latency_s_per_alarm": stat([x["avg_latency_s_per_alarm"] for x in s]),
        "pooled_brier": stat([x["calibration"]["pooled"]["brier"] for x in s]),
        "pooled_ece": stat([x["calibration"]["pooled"]["ece"] for x in s]),
    }
    if "cost_usd_per_1k_alarms" in s[0]:
        out["cost_usd_per_1k_alarms"] = stat([x["cost_usd_per_1k_alarms"] for x in s])
    # Do repeated runs agree?  (temperature 0 is not fully deterministic on the API)
    flips = 0
    for alarm_id in runs[0]["results"]:
        actions = {r["results"][alarm_id]["predicted"]["action"] for r in runs}
        flips += len(actions) > 1
    out["alarms_with_action_disagreement_across_runs"] = flips
    return out


async def eval_synthetic(backend: OpenAIDecisionBackend, records: list[dict], args) -> dict:
    """Score OpenAI on synthetic test alarms using the Watcher's own questions."""
    backend.reset_usage()
    sem = asyncio.Semaphore(4)  # alarms in flight; the backend also caps concurrent calls

    async def one(rec):
        async with sem:
            reqs = synthetic_metrics.watcher_requests(rec)
            res = await backend.decide_batch(reqs)
            return {synthetic_metrics.head_of(r.question_id): x.probabilities for r, x in zip(reqs, res)}

    t0 = time.perf_counter()
    dists = await asyncio.gather(*(one(r) for r in records))
    elapsed = time.perf_counter() - t0
    out = synthetic_metrics.score(records, list(dists))
    out["usage"] = dict(backend.usage)
    out["wall_time_s"] = round(elapsed, 1)
    if args.price_in is not None and args.price_out is not None:
        u = backend.usage
        cost = (u["prompt_tokens"] * args.price_in + u["completion_tokens"] * args.price_out) / 1e6
        out["cost_usd"] = round(cost, 4)
        out["cost_usd_per_1k_alarms"] = round(cost / len(records) * 1000, 4)
    return out


def print_table(output: dict) -> None:
    print(f"\n{'=' * 96}")
    n = len(BENCH.ALARMS)
    print(f"[{BENCH.NAME} benchmark]")
    print(f"{'setup':<34}{'score (med)':>12}{'action':>9}{'FM':>7}{'FC':>7}{'Urg':>7}{'WO':>7}{'Root':>7}{'Brier':>8}")
    print("-" * 96)
    for name, block in output.items():
        a = block["aggregate"]
        pf = {k: v["median"] for k, v in a["per_field_avg"].items()}
        print(f"{name:<34}{a['avg_weighted_score']['median']:>12.4f}{a['action_correct']['median']:>6.0f}/{n}"
              f"{pf['failure_mode']:>7.3f}{pf['failure_code']:>7.3f}{pf['urgency']:>7.3f}"
              f"{pf['covered_by_wo']:>7.3f}{pf['same_root_cause']:>7.3f}{a['pooled_brier']['median']:>8.3f}")
    if not output:
        return
    print("\nReference (from results/*.json, single run):")
    refs = ([("results/strands_v2_results.json", "strands-v2-zeroshot"),
             ("results/kev_all_variants_results.json", "kev-v2-zeroshot"),
             ("results/laya_eval_results.json", None)] if BENCH.SUFFIX == "" else
            [(f"results/strands_v2_results{BENCH.SUFFIX}.json", "strands-v2-zeroshot"),
             (f"results/laya_eval_results{BENCH.SUFFIX}.json", None)])
    for path, key in refs:
        p = ROOT / path
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        if (key and key not in d) or (not key and "summary" not in d):
            continue
        s = d[key]["summary"] if key else d["summary"]
        label = key or "laya"
        print(f"  {label:<32}{s['avg_weighted_score']:>12.4f}{s['action_accuracy']:>9}")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="chat", choices=["chat", "decisions"],
                    help="chat = LLM via Chat Completions; decisions = OpenAI Decisions API (gpt-6-luna)")
    ap.add_argument("--input-styles", nargs="+", default=["jev", "rules"], choices=["jev", "rules"],
                    help="Decisions API input: jev = Jev's structured state, rules = Strands state + rules")
    ap.add_argument("--model", default=None,
                    help="default: gpt-4.1-mini (chat) / gpt-6-luna (decisions), or $OPENAI_MODEL / $OPENAI_DECISIONS_MODEL")
    ap.add_argument("--modes", nargs="+", default=["logprobs"], choices=["logprobs", "verbal", "direct"],
                    help="chat API only")
    ap.add_argument("--variants", nargs="+", default=["zeroshot"],
                    choices=strands_benchmark.VARIANT_SUFFIXES)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--shuffle-options", action="store_true",
                    help="shuffle option order per call (robustness check, logprobs mode)")
    ap.add_argument("--price-in", type=float, default=None,
                    help="USD per 1M input tokens (decisions default: 0.10)")
    ap.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    ap.add_argument("--legacy-8", action="store_true",
                    help="use the original 8 alarms instead of the 45-alarm test set")
    ap.add_argument("--out", default=None,
                    help="default: results/openai_{chat|decisions}_results_45.json (no _45 with --legacy-8)")
    ap.add_argument("--synthetic", type=int, default=0, metavar="N",
                    help="also score on the first N synthetic test alarms (needs bert_baseline data)")
    ap.add_argument("--data-dir", default="data/bert_baseline")
    ap.add_argument("--skip-benchmark", action="store_true", help="only run --synthetic")
    args = ap.parse_args()

    global BENCH
    BENCH = strands_benchmark.load(legacy=args.legacy_8)
    if args.out is None:
        kind = "synthetic" if args.skip_benchmark else "results"
        args.out = f"results/openai_{args.api}_{kind}{'' if args.skip_benchmark else BENCH.SUFFIX}.json"
    print(f"Benchmark: {BENCH.NAME} ({len(BENCH.ALARMS)} alarms)")

    if args.api == "decisions" and args.price_in is None and args.price_out is None:
        args.price_in, args.price_out = DECISIONS_PRICE_IN, DECISIONS_PRICE_OUT

    output: dict = {}
    out_path = ROOT / args.out
    out_path.parent.mkdir(exist_ok=True)

    if args.synthetic:
        from bert_baseline.data import read_jsonl

        records = read_jsonl(ROOT / args.data_dir / "test.jsonl")[: args.synthetic]
        syn: dict = {}
        if args.api == "decisions":
            syn_setups = [(f"openai-decisions-{st}", lambda s=st: OpenAIDecisionsBackend(model=args.model, input_style=s))
                          for st in args.input_styles]
        else:
            syn_setups = [(f"openai-{m}", lambda m=m: OpenAIDecisionBackend(model=args.model, mode=m))
                          for m in args.modes]
        for name, make in syn_setups:
            backend = make()
            print(f"\n=== synthetic test: {name} model={backend.model_name} on {len(records)} alarms ===")
            try:
                syn[name] = await eval_synthetic(backend, records, args)
            finally:
                await backend.close()
            print(synthetic_metrics.HEADER)
            print(synthetic_metrics.format_row(name, syn[name]))
            print(f"  action: {syn[name]['action']}  usage={syn[name]['usage']}")
            output["synthetic_test"] = {"model": backend.model_name, "n_alarms": len(records), **syn}
            out_path.write_text(json.dumps(output, indent=2, default=str))

    for name, make, variant in ([] if args.skip_benchmark else build_setups(args)):
        backend = make()
        runs = []
        try:
            for i in range(args.runs):
                print(f"\n=== {name}  model={backend.model_name}  run {i + 1}/{args.runs} ===")
                if args.shuffle_options and hasattr(backend, "_rng"):
                    backend._rng.seed(i)
                runs.append(await run_once(backend, variant, args))
                s = runs[-1]["summary"]
                print(f"  -> score={s['avg_weighted_score']:.4f} action={s['action_accuracy']} "
                      f"brier={s['calibration']['pooled']['brier']} tokens={s['usage']}")
        finally:
            await backend.close()
        output[name] = {
            "model": backend.model_name,
            "api": args.api,
            "variant": variant,
            "aggregate": aggregate(runs),
            "runs": runs,
        }
        out_path.write_text(json.dumps(output, indent=2, default=str))

    print_table({k: v for k, v in output.items() if k != "synthetic_test"})
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
