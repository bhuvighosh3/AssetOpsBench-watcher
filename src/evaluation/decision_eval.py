#!/usr/bin/env python3
"""Score any Watcher decision backend the same way ``bert_eval.py`` scores BERT.

Works with every provider in ``jev.factory`` (``strands``, ``kev``, ``laya``,
``openai-decisions``, ...).  Two parts, matching the BERT results:

1. The team's triage benchmark: the 45-alarm test set by default (same
   alarms, state text, questions, ground truth and ``score_result`` as
   ``strands_eval.py --all``), or the original 8 with ``--legacy-8``; yes/no
   threshold 0.30 and 0.50.  Text-state backends (Strands, Kev, OpenAI) get
   the exact benchmark state text.  Urgency is read from the per-level
   probabilities (Strands numbers score levels from zero), not ``round(score)``.
2. The synthetic test split (``data/bert_baseline/test.jsonl``, the same
   alarms BERT was scored on): accuracy, macro-F1, Brier / log loss / ECE,
   missed-escalation rate, latency per alarm.

Strands example (server must be running first):
    strands-decider serve StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 --port 8000
    uv run python src/evaluation/decision_eval.py --provider strands --synthetic 500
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

from bert_baseline.data import context_from_benchmark  # noqa: E402
from evaluation import calibration, strands_benchmark, synthetic_metrics  # noqa: E402
from jev.factory import make_decision_backend  # noqa: E402

BENCH = strands_benchmark.load()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _labels(req) -> list[str]:
    if req.question_type == "multiple_choice":
        return [o.label for o in req.options or []]
    if req.question_type == "rating":
        return [str(i) for i in range(req.rating_min or 1, (req.rating_max or 5) + 1)]
    return ["yes", "no"]


def normalize_probs(req, res) -> dict[str, float]:
    """Return a distribution keyed by the question's own labels.

    Backends differ: score answers may be keyed by label ("1".."5") or by
    zero-based level index ("0".."4"), may come as a list, or may be missing
    (then one-hot on the chosen answer).
    """
    labels = _labels(req)
    probs = res.probabilities or {}
    if isinstance(probs, list):  # [{"label"/"value": ..., "probability": ...}]
        probs = {str(p.get("label", p.get("value"))): float(p.get("probability", 0)) for p in probs}
    probs = {str(k): float(v) for k, v in probs.items()}

    if probs and not set(probs) <= set(labels):
        keys_are_indices = all(k.isdigit() and int(k) < len(labels) for k in probs)
        if keys_are_indices:
            probs = {labels[int(k)]: v for k, v in probs.items()}
    raw = {lbl: probs.get(lbl, 0.0) for lbl in labels}
    z = sum(raw.values())
    if z <= 0:
        chosen = str(res.chosen)
        return {lbl: (1.0 if lbl == chosen else 0.0) for lbl in labels}
    return {k: v / z for k, v in raw.items()}


def use_benchmark_state(backend) -> None:
    """Make text-state backends use the benchmark's exact state text when given."""
    if hasattr(backend, "_build_state"):
        original = backend._build_state
        backend._build_state = lambda req: req.context.get("benchmark_state") or original(req)


# ---------------------------------------------------------------------------
# Triage benchmark (45 alarms, or legacy 8)
# ---------------------------------------------------------------------------


async def eval_benchmark(backend, variant: str) -> dict:
    results = {}
    cal_pairs: dict[str, list] = {q: [] for q in BENCH.WEIGHTS}
    for alarm_id, alarm in BENCH.ALARMS.items():
        ctx = context_from_benchmark(alarm_id, alarm, BENCH.ALL_ALARMS)
        reqs = strands_benchmark.make_requests(BENCH, alarm_id, alarm, variant, context=ctx)
        t0 = time.perf_counter()
        res = await backend.decide_batch(reqs)
        latency = time.perf_counter() - t0

        probs = {r.question_id: normalize_probs(r, x) for r, x in zip(reqs, res)}
        # Rebuild results from normalized probabilities so every backend is scored alike.
        fixed = [type(x)(question_id=x.question_id, chosen=max(probs[r.question_id], key=probs[r.question_id].get)
                         if r.question_type != "yes_no" else x.chosen,
                         probabilities=probs[r.question_id], latency_ms=x.latency_ms)
                 for r, x in zip(reqs, res)]
        gt = BENCH.GROUND_TRUTHS[alarm_id]
        p030 = strands_benchmark.to_predicted(reqs, fixed, 0.30)
        p050 = strands_benchmark.to_predicted(reqs, fixed, 0.50)
        labels = strands_benchmark.true_labels(gt)
        for q in cal_pairs:
            cal_pairs[q].append((probs[q], labels[q]))
        results[alarm_id] = {
            "predicted": p030, "probabilities": probs, "ground_truth": gt,
            "scoring": BENCH.score_result(p030, gt),
            "scoring_threshold_050": BENCH.score_result(p050, gt),
            "latency_s": round(latency, 4),
        }
        ok = "Y" if p030["action"] == gt["action"] else "N"
        print(f"  {alarm_id}: {latency:6.3f}s action={p030['action']:<18} gt={gt['action']:<18} [{ok}] "
              f"score={results[alarm_id]['scoring']['weighted_score']:.3f}", flush=True)

    rows = list(results.values())
    n = len(rows)

    def summ(key):
        return {
            "avg_weighted_score": round(sum(r[key]["weighted_score"] for r in rows) / n, 4),
            "action_accuracy": f"{sum(r[key]['fields']['action']['score'] == 1.0 for r in rows)}/{n}",
            "per_field_avg": {f: round(sum(r[key]["fields"][f]["score"] for r in rows) / n, 4)
                              for f in BENCH.WEIGHTS},
        }

    return {
        "summary": {
            **summ("scoring"), "yes_threshold": 0.30, "threshold_050": summ("scoring_threshold_050"),
            "avg_latency_s_per_alarm": round(sum(r["latency_s"] for r in rows) / n, 4),
            "calibration": calibration.summarize(cal_pairs),
        },
        "results": results,
    }


# ---------------------------------------------------------------------------
# Synthetic test split
# ---------------------------------------------------------------------------


async def eval_synthetic(backend, records: list[dict]) -> dict:
    dists, latencies = [], []
    for i, rec in enumerate(records):
        reqs = synthetic_metrics.watcher_requests(rec)
        t0 = time.perf_counter()
        res = await backend.decide_batch(reqs)
        latencies.append((time.perf_counter() - t0) * 1000)
        dists.append({synthetic_metrics.head_of(r.question_id): normalize_probs(r, x) for r, x in zip(reqs, res)})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(records)} alarms, median {statistics.median(latencies):.0f} ms/alarm", flush=True)
    out = synthetic_metrics.score(records, dists)
    out["latency_ms_per_alarm"] = {
        "median": round(statistics.median(latencies), 1),
        "p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1),
        "n": len(latencies),
    }
    return out


# ---------------------------------------------------------------------------


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", required=True, help="any jev.factory provider, e.g. strands, kev, laya")
    ap.add_argument("--variant", default="zeroshot", choices=strands_benchmark.VARIANT_SUFFIXES,
                    help="benchmark prompt variant (few-shot variants are leaked; see docs)")
    ap.add_argument("--synthetic", type=int, default=500, metavar="N",
                    help="score on the first N synthetic test alarms (0 = skip; 500 = same set as BERT)")
    ap.add_argument("--data-dir", default="data/bert_baseline")
    ap.add_argument("--timeout-s", type=float, default=120.0, help="per-request timeout for HTTP backends")
    ap.add_argument("--legacy-8", action="store_true",
                    help="use the original 8 alarms instead of the 45-alarm test set")
    ap.add_argument("--out", default=None, help="default: results/decision_eval_<provider>_45.json")
    args = ap.parse_args()

    global BENCH
    BENCH = strands_benchmark.load(legacy=args.legacy_8)

    backend = make_decision_backend(args.provider)
    if hasattr(backend, "_timeout"):
        backend._timeout = args.timeout_s  # first request can be slow while the server warms up
    use_benchmark_state(backend)
    name = getattr(backend, "provider_name", args.provider)
    out: dict = {"provider": name, "variant": args.variant}
    out_path = ROOT / (args.out or f"results/decision_eval_{args.provider}{BENCH.SUFFIX}.json")
    out_path.parent.mkdir(exist_ok=True)

    try:
        # Warm-up call so the first alarm's latency isn't counted as model load time.
        first_id, first = next(iter(BENCH.ALARMS.items()))
        warm = strands_benchmark.make_requests(BENCH, first_id, first, args.variant,
                                               context=context_from_benchmark(first_id, first, BENCH.ALL_ALARMS))
        t0 = time.perf_counter()
        await backend.decide_batch(warm)
        print(f"Warm-up call: {time.perf_counter() - t0:.1f}s")

        print(f"\n== {BENCH.NAME} benchmark: {name} ({args.variant}, {len(BENCH.ALARMS)} alarms) ==")
        bench = await eval_benchmark(backend, args.variant)
        s = bench["summary"]
        print(f"  -> score={s['avg_weighted_score']:.4f} action={s['action_accuracy']} "
              f"(thr 0.5: {s['threshold_050']['avg_weighted_score']:.4f}) "
              f"latency={s['avg_latency_s_per_alarm']:.3f}s/alarm per-field={s['per_field_avg']}")
        out["benchmark_name"] = BENCH.NAME
        out["benchmark"] = bench
        out_path.write_text(json.dumps(out, indent=2, default=str))

        if args.synthetic:
            from bert_baseline.data import read_jsonl

            records = read_jsonl(ROOT / args.data_dir / "test.jsonl")[: args.synthetic]
            print(f"\n== Synthetic test set ({len(records)} alarms) ==")
            syn = await eval_synthetic(backend, records)
            print(synthetic_metrics.HEADER)
            print(synthetic_metrics.format_row(name, syn))
            print(f"latency: {syn['latency_ms_per_alarm']}")
            print(f"action: {syn['action']}")
            out["synthetic_test"] = syn
            out_path.write_text(json.dumps(out, indent=2, default=str))
    finally:
        await backend.close()

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
