#!/usr/bin/env python3
"""Laya eval on 8 triage alarms.

Loads alarms from repo scenario data, ground truths from scenario_triage_*/groundtruth.txt.
Same scoring as strands_eval.py for direct comparison.
"""
import asyncio
import csv
import json
import os
import sys
import time
from pathlib import Path

src = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(src))

os.chdir(src.parent)

from jev.models import DecisionRequest, ChoiceOption
from laya.backend import LayaDecisionBackend

# ---------------------------------------------------------------------------
# Load data from repo files
# ---------------------------------------------------------------------------

SCENARIO_DIR = Path("src/couchdb/scenarios_data")
SHARED = SCENARIO_DIR / "shared"

def load_alarms() -> dict:
    alarms = {}
    eq_class_map = {
        "alarms_chiller6.json": "chiller",
        "alarms_pump3.json": "pump",
        "alarms_metro_pump.json": "hydraulic_pump",
    }
    for fname, eq_class in eq_class_map.items():
        data = json.loads((SHARED / "alert" / fname).read_text())
        for a in data:
            a["eq_class"] = eq_class
            alarms[a["alert_id"]] = a
    return alarms

def load_ground_truths() -> dict:
    gts = {}
    for d in sorted(SCENARIO_DIR.glob("scenario_triage_*")):
        gt_file = d / "groundtruth.txt"
        if gt_file.exists():
            gt = json.loads(gt_file.read_text())
            alarm_id = gt["alarm_id"]
            src_val = gt.get("same_root_cause", {})
            gts[alarm_id] = {
                "action": gt["action"],
                "failure_mode": gt["failure_mode"],
                "failure_code": gt["failure_code"],
                "urgency": gt["urgency"],
                "covered_by_wo": gt["covered_by_wo"],
                "same_root_cause": src_val["yes"] if isinstance(src_val, dict) else src_val,
            }
    return gts

def load_failure_codes() -> dict:
    fcs = {}
    fc_file = SHARED / "failure_code" / "failure_code_sample.csv"
    with open(fc_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            fcs[row["code"]] = row["description"]
    return fcs

ALARMS = load_alarms()
GROUND_TRUTHS = load_ground_truths()
FAILURE_CODES = load_failure_codes()

FAILURE_MODES = {
    "chiller": ["condenser water-side fouling", "refrigerant leak", "compressor motor failure",
                 "low refrigerant charge", "tube scaling", "oil contamination"],
    "pump": ["seal leakage", "impeller wear", "bearing failure", "cavitation", "shaft misalignment"],
    "hydraulic_pump": ["internal leakage", "contamination", "cavitation", "seal degradation", "relief valve failure"],
}
FC_CODES = list(FAILURE_CODES.keys())
ACTIONS = ["ignore", "keep_watching", "wake_investigator", "alert_human"]

WEIGHTS = {
    "action": 0.25, "failure_mode": 0.20, "failure_code": 0.15,
    "urgency": 0.15, "covered_by_wo": 0.15, "same_root_cause": 0.10,
}

# ---------------------------------------------------------------------------
# Build requests
# ---------------------------------------------------------------------------

def build_requests(alarm_id: str, alarm: dict) -> list[DecisionRequest]:
    eq_class = alarm["eq_class"]
    fms = FAILURE_MODES[eq_class]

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

def score_result(predicted: dict, ground_truth: dict) -> dict:
    scores = {}
    for field_name, weight in WEIGHTS.items():
        gt_val = ground_truth[field_name]
        pred_val = predicted.get(field_name)
        if field_name == "urgency":
            diff = abs(int(pred_val or 3) - int(gt_val))
            s = max(0.0, 1.0 - diff * 0.25)
        elif field_name in ("covered_by_wo", "same_root_cause"):
            pred_bool = pred_val if isinstance(pred_val, bool) else (str(pred_val).lower() in ("true", "yes"))
            s = 1.0 if pred_bool == gt_val else 0.0
        elif field_name == "failure_mode":
            pred_str = str(pred_val).lower().strip() if pred_val else ""
            gt_str = str(gt_val).lower().strip()
            s = 1.0 if pred_str == gt_str else (0.5 if gt_str in pred_str or pred_str in gt_str else 0.0)
        else:
            s = 1.0 if str(pred_val).lower().strip() == str(gt_val).lower().strip() else 0.0
        scores[field_name] = {"score": s, "weight": weight, "predicted": pred_val, "expected": gt_val}
    weighted_total = sum(v["score"] * v["weight"] for v in scores.values())
    return {"fields": scores, "weighted_score": round(weighted_total, 4)}

# ---------------------------------------------------------------------------
# Run eval
# ---------------------------------------------------------------------------

async def evaluate(backend: LayaDecisionBackend) -> dict:
    print(f"\n{'='*60}")
    print("EVALUATING: laya")
    print(f"{'='*60}")

    all_results = {}
    total_latency = 0

    for alarm_id in sorted(ALARMS.keys()):
        alarm = ALARMS[alarm_id]
        gt = GROUND_TRUTHS.get(alarm_id)
        if not gt:
            continue

        requests = build_requests(alarm_id, alarm)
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
    backend = LayaDecisionBackend(
        checkpoint_path="checkpoints/laya/best",
        device="cpu",
    )

    output = await evaluate(backend)

    out_path = Path("results/laya_eval_results.json")
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")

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
