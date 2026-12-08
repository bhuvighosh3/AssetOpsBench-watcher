#!/usr/bin/env python3
"""Evaluate the plain ModernBERT baseline.

1. Synthetic test split (held-out alarms from Laya's generator): accuracy,
   macro-F1, Brier / log loss / ECE before and after temperature scaling,
   missed-escalation rate, latency and throughput.
2. The team's triage benchmark: the 45-alarm test set by default (same as
   ``strands_eval.py --all``), or the original 8 with ``--legacy-8``.  Scored
   with the shared ``triage_common.score_result`` (yes/no threshold 0.30 and 0.50).

    uv run python src/evaluation/bert_eval.py --checkpoint checkpoints/bert_baseline/laya/best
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

from bert_baseline.backend import PlainBertDecisionBackend  # noqa: E402
from bert_baseline.data import (  # noqa: E402
    ACTIONS, FAILURE_CODES, URGENCY, YES_NO, context_from_benchmark, read_jsonl,
)
from evaluation import calibration, strands_benchmark, synthetic_metrics  # noqa: E402

BENCH = strands_benchmark.load()


def option_labels(record: dict) -> dict[str, list[str]]:
    """The labels each Watcher question offers for this alarm."""
    return {
        "action": ACTIONS,
        "failure_mode": record["failure_mode_options"] or ["unknown"],
        "failure_code": FAILURE_CODES,
        "urgency": URGENCY,
        "covered_by_wo": YES_NO,
        "same_root_cause": YES_NO,
    }


def restrict(dist: dict[str, dict[str, float]], labels: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    out = {}
    for h, lbls in labels.items():
        raw = {lbl: dist[h].get(lbl, 0.0) for lbl in lbls}
        z = sum(raw.values())
        out[h] = {k: (v / z if z > 0 else 1 / len(lbls)) for k, v in raw.items()}
    return out


def eval_synthetic(backend: PlainBertDecisionBackend, records: list[dict], batch_size: int) -> tuple[dict, float]:
    dists = []
    t0 = time.perf_counter()
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        for rec, d in zip(chunk, backend.predict_contexts([r["context"] for r in chunk])):
            dists.append(restrict(d, option_labels(rec)))
    elapsed = time.perf_counter() - t0
    return synthetic_metrics.score(records, dists), elapsed


def latency_batch1(backend: PlainBertDecisionBackend, records: list[dict], n: int) -> dict:
    backend.predict_contexts([records[0]["context"]])  # warm-up
    times = []
    for r in records[:n]:
        t0 = time.perf_counter()
        backend.predict_contexts([r["context"]])
        times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms_per_alarm": round(statistics.median(times), 2),
            "p95_ms_per_alarm": round(sorted(times)[int(0.95 * (len(times) - 1))], 2), "n": len(times)}


async def eval_benchmark(backend: PlainBertDecisionBackend) -> dict:
    results = {}
    cal_pairs: dict[str, list] = {q: [] for q in BENCH.WEIGHTS}
    for alarm_id, alarm in BENCH.ALARMS.items():
        ctx = context_from_benchmark(alarm_id, alarm, BENCH.ALL_ALARMS)
        reqs = strands_benchmark.make_requests(BENCH, alarm_id, alarm, "zeroshot", context=ctx)
        t0 = time.perf_counter()
        res = await backend.decide_batch(reqs)
        latency = time.perf_counter() - t0
        gt = BENCH.GROUND_TRUTHS[alarm_id]
        p030 = strands_benchmark.to_predicted(reqs, res, 0.30)
        p050 = strands_benchmark.to_predicted(reqs, res, 0.50)
        probs = {r.question_id: x.probabilities for r, x in zip(reqs, res)}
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
        print(f"  {alarm_id}: action={p030['action']:<18} gt={gt['action']:<18} [{ok}] "
              f"score={results[alarm_id]['scoring']['weighted_score']:.3f}")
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
        "summary": {**summ("scoring"), "yes_threshold": 0.30, "threshold_050": summ("scoring_threshold_050"),
                    "calibration": calibration.summarize(cal_pairs)},
        "results": results,
    }


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="checkpoints/bert_baseline/laya/best")
    ap.add_argument("--data-dir", default="data/bert_baseline")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--latency-samples", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--legacy-8", action="store_true",
                    help="use the original 8 alarms instead of the 45-alarm test set")
    ap.add_argument("--out", default=None, help="default: results/bert_eval_<input_format>_45.json")
    args = ap.parse_args()

    global BENCH
    BENCH = strands_benchmark.load(legacy=args.legacy_8)

    records = read_jsonl(ROOT / args.data_dir / "test.jsonl")  # absolute paths also work
    ckpt = str(ROOT / args.checkpoint)

    calibrated = PlainBertDecisionBackend(ckpt, device=args.device, use_temperature=True)
    raw = PlainBertDecisionBackend(ckpt, device=args.device, use_temperature=False)
    calibrated._load()
    input_format = calibrated._input_format
    cfg = calibrated._model.config  # type: ignore[union-attr]
    print(f"Checkpoint {args.checkpoint}: base={cfg['base_model']} input_format={input_format}")

    print(f"\n== Synthetic test set ({len(records)} alarms) ==")
    syn_cal, elapsed = eval_synthetic(calibrated, records, args.batch_size)
    syn_raw, _ = eval_synthetic(raw, records, args.batch_size)
    lat = latency_batch1(calibrated, records, args.latency_samples)
    print(synthetic_metrics.HEADER)
    print(synthetic_metrics.format_row(f"bert-{input_format} (raw)", syn_raw))
    print(synthetic_metrics.format_row(f"bert-{input_format} (temp-scaled)", syn_cal))
    print(f"latency batch=1: {lat}; throughput: {len(records) / elapsed:.1f} alarms/s at batch={args.batch_size}")
    print(f"action: {syn_cal['action']}")

    print(f"\n== {BENCH.NAME} benchmark ({len(BENCH.ALARMS)} alarms) ==")
    bench = await eval_benchmark(calibrated)
    s = bench["summary"]
    print(f"  -> score={s['avg_weighted_score']:.4f} action={s['action_accuracy']} "
          f"(thr 0.5: {s['threshold_050']['avg_weighted_score']:.4f}) per-field={s['per_field_avg']}")

    out = {
        "variant": f"bert-{input_format}",
        "checkpoint": args.checkpoint,
        "base_model": cfg["base_model"],
        "input_format": input_format,
        "temperatures": cfg.get("temperatures"),
        "synthetic_test": {"temp_scaled": syn_cal, "raw": syn_raw, "latency_batch1": lat,
                           "throughput_alarms_per_s": round(len(records) / elapsed, 1),
                           "batch_size": args.batch_size},
        "benchmark_name": BENCH.NAME,
        "benchmark": bench,
    }
    out_path = ROOT / (args.out or f"results/bert_eval_{input_format}{BENCH.SUFFIX}.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
