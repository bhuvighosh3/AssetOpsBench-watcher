#!/usr/bin/env python3
"""Evaluate the classical baselines (logistic regression, gradient boosting).

Same two test sets and output format as ``bert_eval.py``:

1. Synthetic test split (500 held-out alarms from Laya's generator, the same
   alarms the plain ModernBERT baseline was scored on): accuracy, macro-F1,
   Brier / log loss / ECE, missed-escalation rate, latency.
2. The team's triage benchmark: 45 alarms by default (same alarms, questions
   and ``score_result`` as ``strands_eval.py --all``), or 8 with ``--legacy-8``.

    uv run python -m classical_baseline.train            # trains both (seconds)
    uv run python src/evaluation/classical_eval.py       # scores both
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

from bert_baseline.data import ACTIONS, FAILURE_CODES, URGENCY, YES_NO, read_jsonl  # noqa: E402
from classical_baseline import MODEL_KINDS  # noqa: E402
from classical_baseline.backend import ClassicalDecisionBackend  # noqa: E402
from evaluation import decision_eval, strands_benchmark, synthetic_metrics  # noqa: E402


def _option_labels(record: dict) -> dict[str, list[str]]:
    return {
        "action": ACTIONS,
        "failure_mode": record["failure_mode_options"] or ["unknown"],
        "failure_code": FAILURE_CODES,
        "urgency": URGENCY,
        "covered_by_wo": YES_NO,
        "same_root_cause": YES_NO,
    }


def _restrict(dist: dict, labels: dict) -> dict:
    out = {}
    for h, lbls in labels.items():
        raw = {lbl: dist[h].get(lbl, 0.0) for lbl in lbls}
        z = sum(raw.values())
        out[h] = {k: (v / z if z > 0 else 1 / len(lbls)) for k, v in raw.items()}
    return out


def eval_synthetic(backend: ClassicalDecisionBackend, records: list[dict]) -> dict:
    t0 = time.perf_counter()
    dists = [_restrict(d, _option_labels(r))
             for r, d in zip(records, backend.predict_contexts([r["context"] for r in records]))]
    batch_s = time.perf_counter() - t0
    out = synthetic_metrics.score(records, dists)
    lat = []
    for r in records[:100]:
        t = time.perf_counter()
        backend.predict_contexts([r["context"]])
        lat.append((time.perf_counter() - t) * 1000)
    out["latency_ms_per_alarm"] = {"median": round(statistics.median(lat), 3),
                                   "p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 3), "n": len(lat)}
    out["throughput_alarms_per_s"] = round(len(records) / batch_s, 1)
    return out


async def run(kind: str, args) -> dict:
    backend = ClassicalDecisionBackend(kind=kind, checkpoint_path=str(ROOT / args.checkpoint_dir / kind))
    meta = backend._load()["meta"]
    out: dict = {"variant": kind, "provider": kind, "model_meta": meta}

    records = read_jsonl(ROOT / args.data_dir / "test.jsonl")[: args.synthetic]
    print(f"\n== {kind}: synthetic test set ({len(records)} alarms) ==")
    syn = eval_synthetic(backend, records)
    print(synthetic_metrics.HEADER)
    print(synthetic_metrics.format_row(kind, syn))
    print(f"latency: {syn['latency_ms_per_alarm']}  action: missed_escalation={syn['action']['missed_escalation_rate']}")
    out["synthetic_test"] = syn

    print(f"\n== {kind}: {decision_eval.BENCH.NAME} benchmark ({len(decision_eval.BENCH.ALARMS)} alarms) ==")
    bench = await decision_eval.eval_benchmark(backend, "zeroshot")
    s = bench["summary"]
    print(f"  -> score={s['avg_weighted_score']:.4f} action={s['action_accuracy']} "
          f"(thr 0.5: {s['threshold_050']['avg_weighted_score']:.4f}) per-field={s['per_field_avg']}")
    out["benchmark_name"] = decision_eval.BENCH.NAME
    out["benchmark"] = bench
    return out


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODEL_KINDS + ["both"], default="both")
    ap.add_argument("--checkpoint-dir", default="checkpoints/classical")
    ap.add_argument("--data-dir", default="data/bert_baseline")
    ap.add_argument("--synthetic", type=int, default=500, help="number of synthetic test alarms (500 = same as BERT)")
    ap.add_argument("--legacy-8", action="store_true", help="use the original 8 alarms instead of 45")
    args = ap.parse_args()

    decision_eval.BENCH = strands_benchmark.load(legacy=args.legacy_8)
    for kind in (MODEL_KINDS if args.model == "both" else [args.model]):
        out = await run(kind, args)
        path = ROOT / f"results/classical_eval_{kind}{decision_eval.BENCH.SUFFIX}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(out, indent=2, default=str))
        print(f"Saved to {path}")


if __name__ == "__main__":
    asyncio.run(main())
