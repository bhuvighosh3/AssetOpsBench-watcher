"""Rule-based baseline backends for the alarm triage eval.

Three deterministic variants that use no model inference, scoring on
the same 6-field output as model backends.  They demonstrate that a
simple rule set can match most models on the original 8-alarm eval,
motivating the expanded 40-alarm dataset.

Usage::

    PYTHONPATH=src python src/evaluation/rule_baseline.py
    PYTHONPATH=src python src/evaluation/rule_baseline.py --all  # full 40-alarm set
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.alarm_loader import load_triage_dataset
from evaluation.triage_common import ACTIONS, WEIGHTS, score_result


# ---------------------------------------------------------------------------
# Rule variants
# ---------------------------------------------------------------------------

def rule_v1_severity_only(alarm: dict, **_kw) -> dict:
    """Pure severity → action mapping."""
    sev = alarm["severity"]
    if sev >= 4:
        action = "alert_human"
    elif sev >= 3:
        action = "wake_investigator"
    elif sev >= 2:
        action = "keep_watching"
    else:
        action = "ignore"

    return {
        "action": action,
        "failure_mode": _first_failure_mode(alarm),
        "failure_code": _keyword_fc(alarm),
        "urgency": sev,
        "covered_by_wo": bool(alarm.get("related_wo")),
        "same_root_cause": len(alarm.get("related_alarms", [])) > 0,
    }


def rule_v2_severity_plus_state(alarm: dict, **_kw) -> dict:
    """Severity + alarm state + work order presence."""
    sev = alarm["severity"]
    state = alarm.get("state", "active")
    has_wo = bool(alarm.get("related_wo"))

    if state == "cleared":
        action = "ignore"
    elif sev >= 4:
        action = "alert_human"
    elif has_wo:
        action = "keep_watching"
    elif sev >= 3:
        action = "wake_investigator"
    else:
        action = "keep_watching"

    return {
        "action": action,
        "failure_mode": _first_failure_mode(alarm),
        "failure_code": _keyword_fc(alarm),
        "urgency": sev,
        "covered_by_wo": has_wo,
        "same_root_cause": len(alarm.get("related_alarms", [])) > 0,
    }


def rule_v3_full(alarm: dict, work_orders: list[dict] | None = None, **_kw) -> dict:
    """All available heuristics: severity, state, WO, repair_rate,
    alarm_count, related alarms."""
    sev = alarm["severity"]
    state = alarm.get("state", "active")
    has_wo = bool(alarm.get("related_wo"))
    repair_rate = alarm.get("previous_repair_rate", 0.0)
    alarm_count = alarm.get("alarm_count_7d", 0)
    has_related = len(alarm.get("related_alarms", [])) > 0

    if state == "cleared" and repair_rate < 0.1:
        action = "ignore"
    elif state == "cleared":
        action = "keep_watching"
    elif sev >= 4 and repair_rate > 0.5:
        action = "alert_human"
    elif sev >= 4:
        action = "alert_human"
    elif has_wo and state == "acknowledged":
        action = "keep_watching"
    elif has_wo:
        action = "keep_watching"
    elif has_related and sev < 3:
        action = "keep_watching"
    elif sev >= 3:
        action = "wake_investigator"
    elif alarm_count > 5 and repair_rate < 0.1:
        action = "ignore"
    else:
        action = "keep_watching"

    # WO coverage: check if any open WO matches this equipment
    covered = has_wo
    if not covered and work_orders:
        eq_id = alarm.get("equipment_id", "")
        for wo in work_orders:
            if (wo.get("assetnum", "") == eq_id
                    and wo.get("status", "") in ("APPR", "WAPPR", "INPRG")):
                covered = True
                break

    return {
        "action": action,
        "failure_mode": _first_failure_mode(alarm),
        "failure_code": _keyword_fc(alarm),
        "urgency": sev,
        "covered_by_wo": covered,
        "same_root_cause": has_related,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FC_KEYWORDS = {
    "vibration": "FC005",
    "temperature": "FC006",
    "temp": "FC006",
    "overheat": "FC006",
    "flow": "FC004",
    "leak": "FC004",
    "pressure": "FC002",
    "noise": "FC003",
    "start": "FC001",
    "display": "FC007",
    "gauge": "FC008",
    "crack": "FC009",
    "loose": "FC010",
    "misalign": "FC010",
}


def _keyword_fc(alarm: dict) -> str:
    """Map alarm description keywords to a failure code."""
    desc = alarm.get("description", "").lower()
    for kw, fc in _FC_KEYWORDS.items():
        if kw in desc:
            return fc
    return "FC002"


def _first_failure_mode(alarm: dict) -> str:
    """Return the first failure mode for this equipment class (naive)."""
    eq_class = alarm.get("eq_class", "")
    _FM = {
        "chiller": "condenser water-side fouling",
        "pump": "seal leakage",
        "hydraulic_pump": "internal leakage",
        "motor": "bearing wear",
        "compressor": "valve plate failure",
        "ahu": "filter clogging",
    }
    return _FM.get(eq_class, "unknown")


RULE_VARIANTS = {
    "rule_v1_severity_only": rule_v1_severity_only,
    "rule_v2_severity_plus_state": rule_v2_severity_plus_state,
    "rule_v3_full": rule_v3_full,
}


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------

def evaluate(variant_name: str, rule_fn, dataset: dict) -> dict:
    """Run a rule variant on all alarms and score against ground truths."""
    alarms = dataset["alarms"]
    gts = dataset["ground_truths"]
    work_orders = dataset.get("work_orders", [])

    results = {}
    for alarm_id in sorted(alarms):
        if alarm_id not in gts:
            continue
        alarm = alarms[alarm_id]
        predicted = rule_fn(alarm, work_orders=work_orders)
        gt = gts[alarm_id]
        scoring = score_result(predicted, gt)

        match = "Y" if predicted["action"] == gt["action"] else "N"
        results[alarm_id] = {
            "predicted": predicted,
            "ground_truth": gt,
            "scoring": scoring,
        }

    rows = list(results.values())
    n = len(rows)
    if n == 0:
        return {"summary": {"variant": variant_name, "n_alarms": 0}, "results": {}}

    summary = {
        "variant": variant_name,
        "n_alarms": n,
        "avg_weighted_score": round(
            sum(r["scoring"]["weighted_score"] for r in rows) / n, 4
        ),
        "action_accuracy": f"{sum(r['predicted']['action'] == r['ground_truth']['action'] for r in rows)}/{n}",
        "per_field_avg": {
            field: round(
                sum(r["scoring"]["fields"][field]["score"] for r in rows) / n, 4
            )
            for field in WEIGHTS
        },
    }
    return {"summary": summary, "results": results}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="Use full 40-alarm set instead of legacy 8")
    args = ap.parse_args()

    dataset = load_triage_dataset(legacy_only=not args.all)

    out_path = ROOT / "results" / "rule_baseline_results.json"
    out_path.parent.mkdir(exist_ok=True)

    output = {}
    for name, fn in RULE_VARIANTS.items():
        print(f"\n{'='*60}")
        print(f"VARIANT: {name}")
        print(f"{'='*60}")

        result = evaluate(name, fn, dataset)
        output[name] = result

        s = result["summary"]
        print(f"  Score: {s['avg_weighted_score']:.4f}")
        print(f"  Action accuracy: {s['action_accuracy']}")
        print(f"  Per-field: {s['per_field_avg']}")

        for aid, r in sorted(result["results"].items()):
            pred = r["predicted"]["action"]
            gt = r["ground_truth"]["action"]
            match = "Y" if pred == gt else "N"
            print(f"    {aid}: pred={pred:<18} gt={gt:<18} [{match}] score={r['scoring']['weighted_score']:.4f}")

    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
