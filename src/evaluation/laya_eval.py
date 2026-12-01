#!/usr/bin/env python3
"""Laya eval on triage alarms.

Usage::

    PYTHONPATH=src python src/evaluation/laya_eval.py          # legacy 8 alarms
    PYTHONPATH=src python src/evaluation/laya_eval.py --all    # full 45-alarm set
"""
import argparse
import asyncio
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

os.chdir(ROOT)

from evaluation.alarm_loader import load_triage_dataset
from evaluation.triage_common import ACTIONS, WEIGHTS, score_result as _score_result
from jev.models import DecisionRequest, ChoiceOption
from laya.backend import LayaDecisionBackend

SCENARIO_DIR = Path("src/couchdb/scenarios_data")
SHARED = SCENARIO_DIR / "shared"

def load_failure_codes() -> dict:
    fcs = {}
    fc_file = SHARED / "failure_code" / "failure_code_sample.csv"
    with open(fc_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            fcs[row["code"]] = row["description"]
    return fcs

FAILURE_CODES = load_failure_codes()
FC_CODES = list(FAILURE_CODES.keys())

# ---------------------------------------------------------------------------
# Build requests
# ---------------------------------------------------------------------------

def build_requests(alarm_id: str, alarm: dict, dataset: dict) -> list[DecisionRequest]:
    eq_class = alarm["eq_class"]
    fms = dataset.get("failure_modes", {}).get(eq_class, ["unknown"])

    ctx_prefix = (
        f"Alarm {alarm_id} on {alarm['equipment_id']}. "
        f"Severity: {alarm['severity']}. State: {alarm['state']}. "
        f"Description: {alarm['description']}. "
        f"Sensors: {json.dumps(alarm['sensor_snapshot'])}. "
        f"Alarms 7d: {alarm['alarm_count_7d']}. Repair rate: {alarm['previous_repair_rate']}."
    )
    related_wo = alarm.get("related_wo")
    if related_wo:
        ctx_prefix += f" WO: {related_wo}."

    fc_options = [ChoiceOption(label=fc, description=f"{fc} — {FAILURE_CODES.get(fc, fc)}") for fc in FC_CODES]

    questions = [
        ("action", "What triage action?", ACTIONS, None),
        ("failure_mode", "Most likely failure mode?", fms, None),
        ("failure_code", "Best failure code?", None, fc_options),
        ("urgency", "Urgency 1 (low) to 5 (critical)?", None, None),
        ("covered_by_wo", "Is this covered by an existing work order?", None, None),
        ("same_root_cause", "Shares root cause with another active alarm?", None, None),
    ]

    requests = []
    for qid, q_text, choices, custom_opts in questions:
        full_q = f"{ctx_prefix} {q_text}"

        if qid in ("action", "failure_mode", "failure_code"):
            opts = custom_opts or [ChoiceOption(label=c, description=c) for c in choices]
            requests.append(DecisionRequest(
                question_id=qid,
                question_text=full_q,
                question_type="multiple_choice",
                options=opts,
            ))
        elif qid == "urgency":
            requests.append(DecisionRequest(
                question_id=qid,
                question_text=full_q,
                question_type="rating",
                rating_min=1, rating_max=5,
            ))
        else:
            requests.append(DecisionRequest(
                question_id=qid,
                question_text=full_q,
                question_type="yes_no",
            ))

    return requests

# ---------------------------------------------------------------------------
# Scoring (same as strands_eval.py)
# ---------------------------------------------------------------------------

score_result = _score_result

# ---------------------------------------------------------------------------
# Run eval
# ---------------------------------------------------------------------------

async def evaluate(backend: LayaDecisionBackend, dataset: dict) -> dict:
    ALARMS = dataset["alarms"]
    GROUND_TRUTHS = dataset["ground_truths"]
    n = len(ALARMS)

    print(f"\n{'='*60}")
    print(f"EVALUATING: laya ({n} alarms)")
    print(f"{'='*60}")

    all_results = {}
    total_latency = 0

    for alarm_id in sorted(ALARMS.keys()):
        alarm = ALARMS[alarm_id]
        gt = GROUND_TRUTHS.get(alarm_id)
        if not gt:
            continue

        requests = build_requests(alarm_id, alarm, dataset)
        t0 = time.time()
        results = await backend.decide_batch(requests)
        latency = time.time() - t0
        total_latency += latency

        predicted = {}
        for req, res in zip(requests, results):
            if req.question_type == "yes_no":
                predicted[req.question_id] = res.chosen.lower() == "yes"
            elif req.question_type == "rating":
                predicted[req.question_id] = int(res.chosen)
            else:
                predicted[req.question_id] = res.chosen
            predicted[f"{req.question_id}_probs"] = res.probabilities

        scoring = score_result(predicted, gt)
        match = "Y" if predicted["action"] == gt["action"] else "N"
        print(f"  {alarm_id}: {latency:.2f}s -> action={predicted['action']} (gt={gt['action']}) [{match}] score={scoring['weighted_score']:.2f}")

        all_results[alarm_id] = {
            "predicted": {k: v for k, v in predicted.items() if not k.endswith("_probs")},
            "probabilities": {k: v for k, v in predicted.items() if k.endswith("_probs")},
            "ground_truth": gt,
            "scoring": scoring,
            "latency_s": round(latency, 3),
        }

    scored = list(all_results.values())
    avg_score = sum(r["scoring"]["weighted_score"] for r in scored) / len(scored)
    avg_latency = total_latency / len(scored)

    summary = {
        "variant": "laya",
        "model": "ModernBERT-large (10 epochs, L4 GPU)",
        "checkpoint": str(backend._checkpoint),
        "n_alarms": len(scored),
        "avg_weighted_score": round(avg_score, 4),
        "avg_latency_s": round(avg_latency, 3),
        "per_field_avg": {},
    }
    for field_name in WEIGHTS:
        fs = [r["scoring"]["fields"][field_name]["score"] for r in scored]
        summary["per_field_avg"][field_name] = round(sum(fs) / len(fs), 4)

    action_correct = sum(1 for r in scored if r["predicted"]["action"] == r["ground_truth"]["action"])
    summary["action_accuracy"] = f"{action_correct}/{len(scored)}"

    print(f"\n  Summary: avg_score={avg_score:.4f} action={action_correct}/{len(scored)} latency={avg_latency:.3f}s")
    print(f"  Per-field: {summary['per_field_avg']}")

    return {"summary": summary, "results": all_results}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="Use full 45-alarm set instead of legacy 8")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    dataset = load_triage_dataset(legacy_only=not args.all)

    backend = LayaDecisionBackend(
        checkpoint_path="checkpoints/laya/best",
        device=args.device,
    )

    output = await evaluate(backend, dataset)

    out_path = ROOT / "results" / "laya_eval_results.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")

    ALARMS = dataset["alarms"]
    print(f"\n{'='*60}")
    print("PER-SCENARIO RESULTS (LAYA)")
    print(f"{'='*60}")
    print(f"{'Alarm':<14} {'GT Action':<18} {'Predicted':<18} {'Match':>5} {'Score':>6}")
    print("-" * 70)
    for alarm_id in sorted(ALARMS.keys()):
        if alarm_id not in output["results"]:
            continue
        r = output["results"][alarm_id]
        gt = r["ground_truth"]["action"]
        pred = r["predicted"]["action"]
        m = "Y" if pred == gt else "N"
        print(f"{alarm_id:<14} {gt:<18} {pred:<18} {m:>5} {r['scoring']['weighted_score']:>6.2f}")


if __name__ == "__main__":
    asyncio.run(main())
