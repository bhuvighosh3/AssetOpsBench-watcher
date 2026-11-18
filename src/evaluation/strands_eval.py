#!/usr/bin/env python3
"""Evaluate Strands Decider on all 8 alarm triage scenarios.

Runs three variants:
  1. strands (zero-shot)
  2. strands-fewshot (with few-shot examples injected as state)
  3. strands-stateful (sequential with corrections fed back)

Designed to run on a GPU VM with strands-decider installed.
Outputs results as JSON to results/ directory.

Usage:
    ~/strands-env/bin/python3 strands_eval.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

from strands_decider.infer import load_engine, SystemOneEngine
from strands_decider.schema import (
    SystemOneRequest,
    ChoiceQuestion,
    NoulQuestion,
    ScoreQuestion,
)


# ---------------------------------------------------------------------------
# Alarm data (hardcoded from CouchDB — VM has no DB access)
# ---------------------------------------------------------------------------

ALARMS = {
    "ALR-CH6-001": {
        "equipment_id": "Chiller 6", "site_id": "MAIN",
        "rule_id": "RULE_CH_FLOW_LOW", "severity": 3, "state": "active",
        "description": "Condenser water flow below threshold (42.1 GPM < 50 GPM)",
        "sensor_snapshot": {"Chiller 6 Condenser Water Flow": 42.1, "Chiller 6 Supply Temperature": 48.3,
                            "Chiller 6 Condenser Water Temperature": 88.7, "Chiller 6 Percent Loaded": 72.4},
        "alarm_count_7d": 3, "previous_repair_rate": 0.12
    },
    "ALR-CH6-002": {
        "equipment_id": "Chiller 6", "site_id": "MAIN",
        "rule_id": "RULE_CH_EFF_DROP", "severity": 2, "state": "active",
        "description": "Chiller efficiency dropped to 0.68 (threshold 0.75)",
        "sensor_snapshot": {"Chiller 6 Efficiency": 0.68, "Chiller 6 Tonnage": 285.0, "Chiller 6 Power Input": 192.3},
        "alarm_count_7d": 1, "previous_repair_rate": 0.35
    },
    "ALR-CH6-003": {
        "equipment_id": "Chiller 6", "site_id": "MAIN",
        "rule_id": "RULE_CH_APPROACH_HIGH", "severity": 2, "state": "cleared",
        "description": "Evaporator approach high (6.2 delta_F > 5.0 delta_F)",
        "sensor_snapshot": {"Chiller 6 Evaporator Temperature": 49.2, "Chiller 6 Setpoint Temperature": 43.0},
        "alarm_count_7d": 8, "previous_repair_rate": 0.04
    },
    "ALR-CH6-004": {
        "equipment_id": "Chiller 6", "site_id": "MAIN",
        "rule_id": "RULE_CH_TEMP_HIGH", "severity": 4, "state": "active",
        "description": "Condenser water temperature exceeds limit (97.2 F > 95.0 F)",
        "sensor_snapshot": {"Chiller 6 Condenser Water Temperature": 97.2, "Chiller 6 Condenser Water Flow": 38.5,
                            "Chiller 6 Percent Loaded": 89.1},
        "alarm_count_7d": 1, "previous_repair_rate": 0.67
    },
    "ALR-P3-001": {
        "equipment_id": "PUMP3", "site_id": "MAIN",
        "rule_id": "RULE_PUMP_VIB_HIGH", "severity": 3, "state": "active",
        "description": "Excessive vibration on Pump 3 (8.4 mm/s > 7.1 mm/s threshold)",
        "sensor_snapshot": {"vibration_rms": 8.4, "vibration_peak": 14.2},
        "alarm_count_7d": 2, "previous_repair_rate": 0.55
    },
    "ALR-P3-002": {
        "equipment_id": "PUMP3", "site_id": "MAIN",
        "rule_id": "RULE_PUMP_VIB_HIGH", "severity": 3, "state": "acknowledged",
        "description": "Excessive vibration on Pump 3 (7.9 mm/s > 7.1 mm/s threshold)",
        "sensor_snapshot": {"vibration_rms": 7.9, "vibration_peak": 12.8},
        "alarm_count_7d": 2, "previous_repair_rate": 0.55,
        "related_wo": "1000046"
    },
    "ALR-MP1-001": {
        "equipment_id": "mp_1", "site_id": "MAIN",
        "rule_id": "RULE_PUMP_PRESS_LOW", "severity": 3, "state": "active",
        "description": "Discharge pressure below threshold (85.3 bar < 100 bar)",
        "sensor_snapshot": {"PS1": 85.3, "PS2": 92.1, "FS1": 1.8},
        "alarm_count_7d": 1, "previous_repair_rate": 0.42
    },
    "ALR-MP1-002": {
        "equipment_id": "mp_1", "site_id": "MAIN",
        "rule_id": "RULE_PUMP_FLOW_LOW", "severity": 2, "state": "active",
        "description": "Volume flow below threshold (1.2 l/min < 1.5 l/min)",
        "sensor_snapshot": {"FS1": 1.2, "PS1": 85.3, "FS2": 4.1},
        "alarm_count_7d": 1, "previous_repair_rate": 0.38
    },
}

GROUND_TRUTHS = {
    "ALR-CH6-001": {"action": "wake_investigator", "failure_mode": "condenser water-side fouling", "failure_code": "FC004", "urgency": 3, "covered_by_wo": False, "same_root_cause": True},
    "ALR-CH6-002": {"action": "keep_watching", "failure_mode": "condenser water-side fouling", "failure_code": "FC004", "urgency": 2, "covered_by_wo": True, "same_root_cause": True},
    "ALR-CH6-003": {"action": "ignore", "failure_mode": "unknown", "failure_code": "FC006", "urgency": 1, "covered_by_wo": False, "same_root_cause": False},
    "ALR-CH6-004": {"action": "alert_human", "failure_mode": "condenser water-side fouling", "failure_code": "FC006", "urgency": 4, "covered_by_wo": True, "same_root_cause": True},
    "ALR-P3-001": {"action": "keep_watching", "failure_mode": "seal leakage", "failure_code": "FC005", "urgency": 3, "covered_by_wo": True, "same_root_cause": False},
    "ALR-P3-002": {"action": "keep_watching", "failure_mode": "bearing failure", "failure_code": "FC005", "urgency": 2, "covered_by_wo": True, "same_root_cause": True},
    "ALR-MP1-001": {"action": "wake_investigator", "failure_mode": "impeller wear", "failure_code": "FC002", "urgency": 3, "covered_by_wo": False, "same_root_cause": True},
    "ALR-MP1-002": {"action": "keep_watching", "failure_mode": "internal leakage", "failure_code": "FC002", "urgency": 2, "covered_by_wo": False, "same_root_cause": True},
}

FAILURE_MODES = {
    "chiller": ["condenser water-side fouling", "refrigerant leak", "compressor motor failure",
                 "low refrigerant charge", "tube scaling", "oil contamination"],
    "pump": ["seal leakage", "impeller wear", "bearing failure", "cavitation", "shaft misalignment"],
    "hydraulic_pump": ["internal leakage", "contamination", "cavitation", "seal degradation", "relief valve failure"],
}

FAILURE_CODES = ["FC001", "FC002", "FC003", "FC004", "FC005", "FC006", "FC007", "FC008", "FC009", "FC010"]

ACTIONS = ["ignore", "keep_watching", "wake_investigator", "alert_human"]


def _equipment_class(alarm: dict) -> str:
    eid = alarm["equipment_id"].lower()
    if "chiller" in eid:
        return "chiller"
    if "mp" in eid:
        return "hydraulic_pump"
    return "pump"


# ---------------------------------------------------------------------------
# Build triage questions using typed Pydantic models
# ---------------------------------------------------------------------------

def build_triage_request(alarm_id: str, alarm: dict, state_text: str = "") -> SystemOneRequest:
    eq_class = _equipment_class(alarm)
    fms = FAILURE_MODES.get(eq_class, FAILURE_MODES["pump"])
    ctx = (
        f"Alarm {alarm_id} on {alarm['equipment_id']} at site {alarm['site_id']}. "
        f"Rule: {alarm['rule_id']}. Severity: {alarm['severity']}. State: {alarm['state']}. "
        f"Description: {alarm['description']}. "
        f"Sensor snapshot: {json.dumps(alarm['sensor_snapshot'])}. "
        f"Alarms in last 7 days: {alarm['alarm_count_7d']}. "
        f"Previous repair rate: {alarm['previous_repair_rate']}."
    )
    if "related_wo" in alarm:
        ctx += f" Related work order: {alarm['related_wo']}."

    questions = {
        "action": ChoiceQuestion(
            type="choice",
            instructions=f"{ctx} What is the recommended triage action for this alarm?",
            criteria={a: f"Action: {a}" for a in ACTIONS},
        ),
        "failure_mode": ChoiceQuestion(
            type="choice",
            instructions=f"{ctx} What is the most likely failure mode causing this alarm?",
            criteria={fm: fm for fm in fms},
        ),
        "failure_code": ChoiceQuestion(
            type="choice",
            instructions=(
                f"{ctx} What failure code best describes this alarm? "
                "FC001=doesn't start, FC002=stops unexpectedly, FC003=abnormal noise, "
                "FC004=fluid leak, FC005=excessive vibration, FC006=overheating, "
                "FC007=indicator light off, FC008=gauge inaccurate, FC009=structural damage, FC010=part loose."
            ),
            criteria={fc: fc for fc in FAILURE_CODES},
        ),
        "urgency": ScoreQuestion(
            type="score",
            instructions=f"{ctx} Rate the urgency from 1 (low) to 5 (critical).",
            criteria=["1", "2", "3", "4", "5"],
        ),
        "covered_by_wo": NoulQuestion(
            type="noul",
            instructions=f"{ctx} Is this alarm already covered by an existing work order?",
        ),
        "same_root_cause": NoulQuestion(
            type="noul",
            instructions=f"{ctx} Does this alarm share a root cause with another active alarm on the same equipment?",
        ),
    }

    return SystemOneRequest(questions=questions, state=state_text or "")


# ---------------------------------------------------------------------------
# Few-shot examples
# ---------------------------------------------------------------------------

FEWSHOT_EXAMPLES = [
    {
        "alarm": "ALR-CH6-001",
        "text": (
            "ALR-CH6-001 on Chiller 6: condenser water flow low (42.1 GPM < 50 GPM), severity 3, "
            "3 alarms in 7d, 12% repair rate. No existing WO. Co-occurring with ALR-CH6-002 efficiency drop. "
            "CORRECT ANSWERS: action=wake_investigator, failure_mode=condenser water-side fouling, "
            "failure_code=FC004, urgency=3, covered_by_wo=no, same_root_cause=yes"
        ),
    },
    {
        "alarm": "ALR-P3-001",
        "text": (
            "ALR-P3-001 on PUMP3: vibration high (8.4 mm/s > 7.1), severity 3, "
            "2 alarms in 7d, 55% repair rate. WO 1000046 approved for bearing wear. "
            "CORRECT ANSWERS: action=keep_watching, failure_mode=seal leakage, "
            "failure_code=FC005, urgency=3, covered_by_wo=yes, same_root_cause=no"
        ),
    },
]


def build_fewshot_state(exclude_alarm: str) -> str:
    examples = [ex for ex in FEWSHOT_EXAMPLES if ex["alarm"] != exclude_alarm]
    if not examples:
        return ""
    return "Previous triage decisions:\n" + "\n".join(ex["text"] for ex in examples)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

WEIGHTS = {
    "action": 0.25,
    "failure_mode": 0.20,
    "failure_code": 0.15,
    "urgency": 0.15,
    "covered_by_wo": 0.15,
    "same_root_cause": 0.10,
}


def score_result(predicted: dict, ground_truth: dict) -> dict:
    scores = {}
    for field_name, weight in WEIGHTS.items():
        gt_val = ground_truth[field_name]
        pred_val = predicted.get(field_name)

        if field_name == "urgency":
            if pred_val is None:
                scores[field_name] = {"score": 0.0, "weight": weight, "predicted": pred_val, "expected": gt_val}
                continue
            diff = abs(int(pred_val) - int(gt_val))
            s = max(0.0, 1.0 - diff * 0.25)
            scores[field_name] = {"score": s, "weight": weight, "predicted": int(pred_val), "expected": gt_val}
        elif field_name in ("covered_by_wo", "same_root_cause"):
            pred_bool = pred_val if isinstance(pred_val, bool) else (str(pred_val).lower() in ("true", "yes", "1"))
            s = 1.0 if pred_bool == gt_val else 0.0
            scores[field_name] = {"score": s, "weight": weight, "predicted": pred_bool, "expected": gt_val}
        elif field_name == "failure_mode":
            pred_str = str(pred_val).lower().strip() if pred_val else ""
            gt_str = str(gt_val).lower().strip()
            if pred_str == gt_str:
                s = 1.0
            elif gt_str in pred_str or pred_str in gt_str:
                s = 0.5
            else:
                s = 0.0
            scores[field_name] = {"score": s, "weight": weight, "predicted": pred_val, "expected": gt_val}
        else:
            s = 1.0 if str(pred_val).lower().strip() == str(gt_val).lower().strip() else 0.0
            scores[field_name] = {"score": s, "weight": weight, "predicted": pred_val, "expected": gt_val}

    weighted_total = sum(v["score"] * v["weight"] for v in scores.values())
    return {"fields": scores, "weighted_score": round(weighted_total, 4)}


def parse_response(resp, alarm: dict) -> dict:
    result = {}
    answers = resp.answers

    # Action (choice)
    a = answers.get("action")
    if a:
        result["action"] = a.choice
        result["action_probs"] = dict(a.probabilities) if a.probabilities else {}
        result["action_confidence"] = a.confidence
    else:
        result["action"] = "unknown"

    # Failure mode (choice)
    a = answers.get("failure_mode")
    if a:
        result["failure_mode"] = a.choice
        result["failure_mode_probs"] = dict(a.probabilities) if a.probabilities else {}
    else:
        result["failure_mode"] = "unknown"

    # Failure code (choice)
    a = answers.get("failure_code")
    if a:
        result["failure_code"] = a.choice
    else:
        result["failure_code"] = "unknown"

    # Urgency (score)
    a = answers.get("urgency")
    if a:
        result["urgency"] = max(1, min(5, round(a.score)))
    else:
        result["urgency"] = 3

    # Covered by WO (noul)
    a = answers.get("covered_by_wo")
    if a:
        result["covered_by_wo"] = a.noul >= 0.5
        result["covered_by_wo_noul"] = a.noul
    else:
        result["covered_by_wo"] = False

    # Same root cause (noul)
    a = answers.get("same_root_cause")
    if a:
        result["same_root_cause"] = a.noul >= 0.5
        result["same_root_cause_noul"] = a.noul
    else:
        result["same_root_cause"] = False

    return result


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def run_eval(engine: SystemOneEngine, variant: str, model_name: str, results_dir: Path) -> dict:
    print(f"\n{'='*60}")
    print(f"Running: {variant}")
    print(f"{'='*60}")

    all_results = {}
    total_latency = 0.0
    correction_state_parts = []

    alarm_order = list(ALARMS.keys())

    for alarm_id in alarm_order:
        alarm = ALARMS[alarm_id]

        state_text = ""
        if variant == "strands-fewshot":
            state_text = build_fewshot_state(alarm_id)
        elif variant == "strands-stateful" and correction_state_parts:
            state_text = "Corrections from previous triage decisions:\n" + "\n".join(correction_state_parts)

        req = build_triage_request(alarm_id, alarm, state_text=state_text)

        print(f"\n  {alarm_id}: ", end="", flush=True)
        t0 = time.time()
        try:
            resp = engine.evaluate(req)
            latency = time.time() - t0
            total_latency += latency
            print(f"{latency:.1f}s", end=" ", flush=True)

            predicted = parse_response(resp, alarm)
            gt = GROUND_TRUTHS[alarm_id]
            scoring = score_result(predicted, gt)

            match = "Y" if predicted["action"] == gt["action"] else "N"
            print(f"-> action={predicted['action']} (gt={gt['action']}) [{match}] score={scoring['weighted_score']:.2f}")

            all_results[alarm_id] = {
                "predicted": predicted,
                "ground_truth": gt,
                "scoring": scoring,
                "latency_s": round(latency, 3),
            }

            # For stateful: accumulate corrections
            if variant == "strands-stateful":
                wrongs = []
                for field_name in WEIGHTS:
                    if scoring["fields"][field_name]["score"] < 1.0:
                        wrongs.append(f"{field_name}: predicted={scoring['fields'][field_name]['predicted']} correct={gt[field_name]}")
                if wrongs:
                    correction_state_parts.append(f"{alarm_id}: " + "; ".join(wrongs))

        except Exception as e:
            latency = time.time() - t0
            print(f"ERROR: {e}")
            all_results[alarm_id] = {"error": str(e), "latency_s": round(latency, 3)}

    # Summary
    scored = [r for r in all_results.values() if "scoring" in r]
    avg_score = sum(r["scoring"]["weighted_score"] for r in scored) / len(scored) if scored else 0
    avg_latency = total_latency / len(alarm_order) if alarm_order else 0

    summary = {
        "variant": variant,
        "model": model_name,
        "n_alarms": len(alarm_order),
        "n_scored": len(scored),
        "n_errors": len(alarm_order) - len(scored),
        "avg_weighted_score": round(avg_score, 4),
        "avg_latency_s": round(avg_latency, 3),
        "total_latency_s": round(total_latency, 3),
        "per_field_avg": {},
    }

    for field_name in WEIGHTS:
        field_scores = [r["scoring"]["fields"][field_name]["score"] for r in scored if field_name in r["scoring"]["fields"]]
        summary["per_field_avg"][field_name] = round(sum(field_scores) / len(field_scores), 4) if field_scores else 0

    print(f"\n  Summary: avg_score={summary['avg_weighted_score']:.4f} avg_latency={summary['avg_latency_s']:.1f}s")
    print(f"  Per-field: {summary['per_field_avg']}")

    output = {"summary": summary, "results": all_results}
    out_path = results_dir / f"strands_{variant.replace('-', '_')}_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"  Saved to {out_path}")

    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="StrandsAgents/strands-decider-2B-qwen3.5-v1-2610")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--variants", nargs="+", default=["strands", "strands-fewshot", "strands-stateful"])
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(exist_ok=True)

    print(f"Loading model: {args.model}")
    t0 = time.time()
    engine = load_engine(args.model)
    load_time = time.time() - t0
    print(f"Model loaded in {load_time:.1f}s")

    all_outputs = {}
    for variant in args.variants:
        all_outputs[variant] = run_eval(engine, variant, args.model, results_dir)

    # Write combined summary
    combined = {
        "model": args.model,
        "model_load_time_s": round(load_time, 1),
        "variants": {v: o["summary"] for v, o in all_outputs.items()},
    }
    with open(results_dir / "strands_eval_summary.json", "w") as f:
        json.dump(combined, f, indent=2)

    # Variant comparison table
    print(f"\n{'='*60}")
    print("VARIANT COMPARISON")
    print(f"{'='*60}")
    print(f"{'Variant':<20} {'Avg Score':>10} {'Latency':>8} {'Action':>8} {'FM':>8} {'FC':>8} {'Urg':>8} {'WO':>8} {'RC':>8}")
    print("-" * 100)
    for v, o in all_outputs.items():
        s = o["summary"]
        pf = s["per_field_avg"]
        print(f"{v:<20} {s['avg_weighted_score']:>10.4f} {s['avg_latency_s']:>6.1f}s "
              f"{pf.get('action',0):>8.2f} {pf.get('failure_mode',0):>8.2f} "
              f"{pf.get('failure_code',0):>8.2f} {pf.get('urgency',0):>8.2f} "
              f"{pf.get('covered_by_wo',0):>8.2f} {pf.get('same_root_cause',0):>8.2f}")

    # Per-scenario comparison
    print(f"\n{'='*60}")
    print("PER-SCENARIO COMPARISON")
    print(f"{'='*60}")
    header = f"{'Alarm':<14} {'GT Action':<18}"
    for v in all_outputs:
        header += f" | {v:<18} {'Score':>5}"
    print(header)
    print("-" * len(header))
    for alarm_id in ALARMS:
        gt = GROUND_TRUTHS[alarm_id]
        line = f"{alarm_id:<14} {gt['action']:<18}"
        for v, o in all_outputs.items():
            r = o["results"].get(alarm_id, {})
            if "scoring" in r:
                pred = r["predicted"]["action"]
                score = r["scoring"]["weighted_score"]
                m = "Y" if pred == gt["action"] else "N"
                line += f" | {pred:<16}{m} {score:>5.2f}"
            else:
                line += f" | {'ERR':<16}  {'':>5}"
        print(line)

    # Save per-scenario comparison JSON
    scenario_comparison = {}
    for alarm_id in ALARMS:
        gt = GROUND_TRUTHS[alarm_id]
        row = {"ground_truth": gt, "variants": {}}
        for v, o in all_outputs.items():
            r = o["results"].get(alarm_id, {})
            if "scoring" in r:
                row["variants"][v] = {
                    "predicted": r["predicted"],
                    "weighted_score": r["scoring"]["weighted_score"],
                    "field_scores": {k: v2["score"] for k, v2 in r["scoring"]["fields"].items()},
                    "latency_s": r["latency_s"],
                }
        scenario_comparison[alarm_id] = row

    with open(results_dir / "strands_scenario_comparison.json", "w") as f:
        json.dump(scenario_comparison, f, indent=2, default=str)
    print(f"\nAll results saved to {results_dir}/")


if __name__ == "__main__":
    main()
