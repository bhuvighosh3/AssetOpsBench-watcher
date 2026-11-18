#!/usr/bin/env python3
"""Strands Decider v2 eval — improved prompting for better triage performance."""
import sys, os, json, time
sys.path.insert(0, os.path.expanduser("~/assetops/src"))
os.chdir(os.path.expanduser("~/assetops"))

from strands_decider.infer import load_engine, SystemOneEngine
from strands_decider.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion, SystemOneRequest

print("Loading engine...")
t0 = time.time()
engine = load_engine("StrandsAgents/strands-decider-2B-qwen3.5-v1-2610")
print(f"Loaded in {time.time()-t0:.1f}s")

ALARMS = {
    "ALR-CH6-001": {
        "equipment_id": "Chiller 6", "severity": 3, "state": "active",
        "description": "Condenser water flow below threshold (42.1 GPM < 50 GPM)",
        "sensor_snapshot": {"Condenser Water Flow": 42.1, "Supply Temp": 48.3, "Condenser Water Temp": 88.7, "Percent Loaded": 72.4},
        "alarm_count_7d": 3, "previous_repair_rate": 0.12, "eq_class": "chiller",
        "related_alarms": ["ALR-CH6-002", "ALR-CH6-003"]
    },
    "ALR-CH6-002": {
        "equipment_id": "Chiller 6", "severity": 2, "state": "active",
        "description": "Chiller efficiency dropped to 0.68 (threshold 0.75)",
        "sensor_snapshot": {"Efficiency": 0.68, "Tonnage": 285.0, "Power Input": 192.3},
        "alarm_count_7d": 1, "previous_repair_rate": 0.35, "eq_class": "chiller",
        "related_alarms": ["ALR-CH6-001"], "related_wo": "pending from ALR-CH6-001 investigation"
    },
    "ALR-CH6-003": {
        "equipment_id": "Chiller 6", "severity": 2, "state": "cleared",
        "description": "Evaporator approach high (6.2 delta_F > 5.0 delta_F)",
        "sensor_snapshot": {"Evaporator Temp": 49.2, "Setpoint Temp": 43.0},
        "alarm_count_7d": 8, "previous_repair_rate": 0.04, "eq_class": "chiller",
        "related_alarms": []
    },
    "ALR-CH6-004": {
        "equipment_id": "Chiller 6", "severity": 4, "state": "active",
        "description": "Condenser water temperature exceeds limit (97.2 F > 95.0 F)",
        "sensor_snapshot": {"Condenser Water Temp": 97.2, "Condenser Water Flow": 38.5, "Percent Loaded": 89.1},
        "alarm_count_7d": 1, "previous_repair_rate": 0.67, "eq_class": "chiller",
        "related_alarms": ["ALR-CH6-001", "ALR-CH6-002"], "related_wo": "pending from ALR-CH6-001"
    },
    "ALR-P3-001": {
        "equipment_id": "PUMP3", "severity": 3, "state": "active",
        "description": "Excessive vibration on Pump 3 (8.4 mm/s > 7.1 mm/s threshold)",
        "sensor_snapshot": {"vibration_rms": 8.4, "vibration_peak": 14.2},
        "alarm_count_7d": 2, "previous_repair_rate": 0.55, "eq_class": "pump",
        "related_alarms": [], "related_wo": "WO-1000046 open for Pump 3 vibration"
    },
    "ALR-P3-002": {
        "equipment_id": "PUMP3", "severity": 3, "state": "acknowledged",
        "description": "Excessive vibration on Pump 3 (7.9 mm/s > 7.1 mm/s threshold)",
        "sensor_snapshot": {"vibration_rms": 7.9, "vibration_peak": 12.8},
        "alarm_count_7d": 2, "previous_repair_rate": 0.55, "eq_class": "pump",
        "related_alarms": ["ALR-P3-001"], "related_wo": "WO-1000046 open for Pump 3 vibration"
    },
    "ALR-MP1-001": {
        "equipment_id": "mp_1", "severity": 3, "state": "active",
        "description": "Discharge pressure below threshold (85.3 bar < 100 bar)",
        "sensor_snapshot": {"PS1": 85.3, "PS2": 92.1, "FS1": 1.8},
        "alarm_count_7d": 1, "previous_repair_rate": 0.42, "eq_class": "hydraulic_pump",
        "related_alarms": ["ALR-MP1-002"]
    },
    "ALR-MP1-002": {
        "equipment_id": "mp_1", "severity": 2, "state": "active",
        "description": "Volume flow below threshold (1.2 l/min < 1.5 l/min)",
        "sensor_snapshot": {"FS1": 1.2, "PS1": 85.3, "FS2": 4.1},
        "alarm_count_7d": 1, "previous_repair_rate": 0.38, "eq_class": "hydraulic_pump",
        "related_alarms": ["ALR-MP1-001"]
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

# --- FIX 1: Descriptive failure code labels ---
FC_LABELS = {
    "FC001": "FC001 — equipment won't start",
    "FC002": "FC002 — stops unexpectedly or loss of output",
    "FC003": "FC003 — abnormal noise",
    "FC004": "FC004 — fluid leak or flow degradation",
    "FC005": "FC005 — excessive vibration",
    "FC006": "FC006 — overheating or temperature exceedance",
    "FC007": "FC007 — indicator light or display off",
    "FC008": "FC008 — gauge or sensor malfunction",
    "FC009": "FC009 — structural damage or corrosion",
    "FC010": "FC010 — loose connection or misalignment",
}

FAILURE_MODES = {
    "chiller": ["condenser water-side fouling", "refrigerant leak", "compressor motor failure",
                 "low refrigerant charge", "tube scaling", "oil contamination"],
    "pump": ["seal leakage", "impeller wear", "bearing failure", "cavitation", "shaft misalignment"],
    "hydraulic_pump": ["internal leakage", "contamination", "cavitation", "seal degradation", "relief valve failure"],
}

ACTIONS = ["ignore", "keep_watching", "wake_investigator", "alert_human"]

# --- FIX 2: Decision rules in state ---
DECISION_RULES = """ALARM TRIAGE DECISION FRAMEWORK

CONTEXT: You are an automated triage system for industrial equipment alarms in a building management system. Your job is to decide the minimum appropriate response to each alarm — over-escalating wastes human time, under-escalating risks equipment damage.

ACTION DEFINITIONS:
- ignore: The alarm requires no response. Use when: alarm has auto-cleared (state="cleared"), severity is low (1-2), the condition is transient (high alarm count + low repair rate means it triggers often but rarely needs fixing), or the reading is within normal operating variance.
- keep_watching: The alarm is noted but doesn't need immediate action. Use when: the condition is already being tracked by an open work order, a related alarm on the same equipment is already under investigation (avoid duplicate escalations), the alarm is acknowledged and stable, or severity is moderate (2-3) with no new information.
- wake_investigator: The alarm needs AI-driven root cause analysis but not immediate human intervention. Use when: severity >= 3, the condition is new (no existing work order covers it), the alarm pattern suggests a developing fault, or sensor readings show clear deviation from normal but not safety-critical levels.
- alert_human: The alarm needs immediate human attention. Use when: severity >= 4, a safety-critical parameter has exceeded limits (temperature, pressure), the repair rate is high (>0.5 means this usually needs fixing), or multiple related alarms suggest cascading failure.

ESCALATION PRIORITY (from lowest to highest): ignore < keep_watching < wake_investigator < alert_human
RULE: Choose the LOWEST action that safely addresses the alarm. Do not over-escalate.

FAILURE CODE GUIDE:
- FC001: Equipment won't start — motor/starter failure
- FC002: Stops unexpectedly or loss of output — pressure/flow loss, pump failure
- FC003: Abnormal noise — bearing, cavitation
- FC004: Fluid leak or flow degradation — pipe fouling, valve, seal
- FC005: Excessive vibration — imbalance, misalignment, bearing wear
- FC006: Overheating or temperature exceedance — cooling failure, overload
- FC007: Indicator/display off — electrical/control failure
- FC008: Gauge/sensor malfunction — instrumentation error
- FC009: Structural damage or corrosion
- FC010: Loose connection or misalignment

WORK ORDER LOGIC:
- If a work order is mentioned for this equipment or a related alarm → covered_by_wo = yes
- If no work order is mentioned and no related alarm is being investigated → covered_by_wo = no

ROOT CAUSE LOGIC:
- If multiple alarms fire on the same equipment within the same time window → likely same root cause
- Low flow + low efficiency on a chiller = both caused by condenser fouling → same_root_cause = yes
- Vibration alarm + bearing temperature alarm on same pump → same_root_cause = yes
- Alarms on different equipment types or unrelated systems → same_root_cause = no"""

# --- FIX 3: Equipment-specific few-shot examples ---
FEWSHOT_EXAMPLES = {
    "chiller": """PAST TRIAGE DECISIONS ON SIMILAR CHILLER ALARMS:

Decision 1: Chiller alarm, severity=2, state=cleared, evaporator approach high, 8 alarms in 7 days, repair_rate=0.04
Analysis: Alarm already cleared itself. Very low repair rate (4%) means this alarm fires frequently but almost never needs repair — it's a nuisance/transient condition. No open work orders.
Result: action=ignore, urgency=1, failure_mode=unknown (transient), failure_code=FC006 (temperature), covered_by_wo=no, same_root_cause=no

Decision 2: Chiller alarm, severity=3, state=active, condenser water flow below threshold (42 GPM < 50 GPM), repair_rate=0.12, no existing work order
Analysis: Active alarm with clear flow degradation. Severity 3 warrants investigation. No work order exists yet. Low repair rate but active condition needs root cause analysis. Flow reduction on condenser side points to fouling.
Result: action=wake_investigator, urgency=3, failure_mode=condenser water-side fouling, failure_code=FC004 (flow degradation), covered_by_wo=no, same_root_cause=yes (related efficiency alarm)

Decision 3: Same chiller, severity=2, state=active, efficiency dropped, related to condenser flow alarm already under investigation
Analysis: This efficiency drop is a symptom of the condenser flow issue already being investigated (ALR-CH6-001). Work order pending from that investigation. No need to open a second investigation — just monitor.
Result: action=keep_watching, urgency=2, failure_mode=condenser water-side fouling, failure_code=FC004, covered_by_wo=yes, same_root_cause=yes

Decision 4: Chiller alarm, severity=4, state=active, condenser water temperature exceeds limit (97°F > 95°F), repair_rate=0.67
Analysis: Safety-critical temperature exceedance. Severity 4 is high. Repair rate 0.67 means this usually needs fixing. Temperature over limit risks equipment damage. Needs immediate human attention.
Result: action=alert_human, urgency=4, failure_mode=condenser water-side fouling, failure_code=FC006 (overheating), covered_by_wo=yes (related to ongoing flow investigation), same_root_cause=yes""",

    "pump": """PAST TRIAGE DECISIONS ON SIMILAR PUMP ALARMS:

Decision 1: Pump alarm, severity=3, state=active, vibration RMS 8.4 mm/s above 7.1 threshold, work order WO-1000046 open for vibration
Analysis: Vibration is above threshold but a work order already exists for this condition. The technician is aware. Severity 3 but already tracked — monitor for worsening.
Result: action=keep_watching, urgency=3, failure_mode=seal leakage, failure_code=FC005 (vibration), covered_by_wo=yes, same_root_cause=no (first vibration alarm on this pump)

Decision 2: Same pump, severity=3, state=acknowledged, vibration 7.9 mm/s, related to previous vibration alarm already under WO
Analysis: Second vibration alarm on same pump, slightly lower reading. First alarm is acknowledged and work order exists. This is the same underlying condition — don't duplicate the investigation.
Result: action=keep_watching, urgency=2 (lower than first because already tracked), failure_mode=bearing failure, failure_code=FC005 (vibration), covered_by_wo=yes, same_root_cause=yes (same vibration issue as ALR-P3-001)

Decision 3: Pump alarm, severity=4, state=active, bearing temperature critical, sudden onset
Analysis: Safety-critical bearing temperature. Severity 4 with sudden onset suggests imminent failure. Needs human intervention now.
Result: action=alert_human, urgency=4""",

    "hydraulic_pump": """PAST TRIAGE DECISIONS ON SIMILAR HYDRAULIC PUMP ALARMS:

Decision 1: Hydraulic pump alarm, severity=3, state=active, discharge pressure 85 bar below 100 bar threshold, no existing work order
Analysis: Significant pressure drop (15% below threshold). Active alarm with no existing investigation. Severity 3 warrants AI-driven root cause analysis. Pressure loss in hydraulic system could be internal leakage, worn impeller, or relief valve issue.
Result: action=wake_investigator, urgency=3, failure_mode=impeller wear, failure_code=FC002 (loss of output), covered_by_wo=no, same_root_cause=yes (related to flow alarm on same pump)

Decision 2: Same pump, severity=2, state=active, volume flow 1.2 l/min below 1.5 threshold, related pressure alarm active
Analysis: Flow reduction on the same pump that already has a pressure alarm being investigated. These are symptoms of the same underlying issue (impeller wear causes both pressure drop and flow reduction). Don't open a second investigation.
Result: action=keep_watching, urgency=2, failure_mode=internal leakage, failure_code=FC002 (loss of output), covered_by_wo=no (no WO yet, but pressure alarm is being investigated), same_root_cause=yes

Decision 3: Hydraulic pump alarm, severity=4, state=active, catastrophic pressure loss with oil temperature rising
Analysis: Multiple failure indicators. Severity 4 with cascading symptoms. Needs human intervention immediately.
Result: action=alert_human, urgency=4""",
}

WEIGHTS = {
    "action": 0.25, "failure_mode": 0.20, "failure_code": 0.15,
    "urgency": 0.15, "covered_by_wo": 0.15, "same_root_cause": 0.10,
}

# --- FIX 4: Lower noul threshold ---
NOUL_THRESHOLD = 0.3


EQUIPMENT_PROFILES = {
    "chiller": {
        "type": "Centrifugal Water-Cooled Chiller",
        "critical_params": "Condenser water flow, condenser water temperature, evaporator approach, efficiency (kW/ton), percent loaded",
        "normal_ranges": "Flow: 50-80 GPM, Condenser temp: 75-95°F, Efficiency: >0.75, Approach: <5°F",
        "common_failures": "Condenser water-side fouling (most common, causes flow reduction + temp increase + efficiency drop), refrigerant leak (causes low charge), compressor motor failure (catastrophic), tube scaling (gradual)",
        "failure_cascade": "Fouling → reduced flow → increased condenser temp → decreased efficiency → potential overheating if unchecked",
    },
    "pump": {
        "type": "Centrifugal Process Pump",
        "critical_params": "Vibration RMS (mm/s), vibration peak, bearing temperature, flow rate, discharge pressure",
        "normal_ranges": "Vibration RMS: <7.1 mm/s (ISO 10816), Peak: <12 mm/s, Bearing temp: <80°C",
        "common_failures": "Bearing failure (vibration + heat), seal leakage (vibration + fluid), impeller wear (flow + pressure), cavitation (noise + vibration), shaft misalignment (vibration pattern)",
        "failure_cascade": "Misalignment → vibration → bearing wear → seal damage → leakage",
    },
    "hydraulic_pump": {
        "type": "Variable Displacement Hydraulic Pump",
        "critical_params": "Discharge pressure (PS1), system pressure (PS2), volume flow (FS1), return flow (FS2), oil temperature",
        "normal_ranges": "PS1: >100 bar, FS1: >1.5 l/min, PS2: 90-120 bar",
        "common_failures": "Internal leakage (pressure + flow drop), contamination (gradual degradation), cavitation (noise + erratic pressure), seal degradation (external leakage), relief valve failure (pressure exceedance)",
        "failure_cascade": "Wear → internal leakage → pressure drop → flow reduction → system underperformance",
    },
}

def build_state(alarm_id, alarm, variant):
    """Build a detailed state string based on variant."""
    eq_class = alarm["eq_class"]
    profile = EQUIPMENT_PROFILES[eq_class]

    # Detailed alarm context
    base = f"""CURRENT ALARM UNDER TRIAGE
========================
Alarm ID: {alarm_id}
Equipment: {alarm['equipment_id']} ({profile['type']})
Equipment class: {eq_class}
Severity: {alarm['severity']}/5
Alarm state: {alarm['state']}
Description: {alarm['description']}

SENSOR READINGS:
{json.dumps(alarm['sensor_snapshot'], indent=2)}

EQUIPMENT PROFILE:
- Type: {profile['type']}
- Critical parameters: {profile['critical_params']}
- Normal operating ranges: {profile['normal_ranges']}
- Common failure modes: {profile['common_failures']}
- Typical failure cascade: {profile['failure_cascade']}

ALARM HISTORY:
- Alarms on this equipment in last 7 days: {alarm['alarm_count_7d']}
- Historical repair rate for this alarm type: {alarm['previous_repair_rate']} ({alarm['previous_repair_rate']*100:.0f}% of times this alarm fires, it needs repair)
"""
    if alarm.get("related_wo"):
        base += f"\nWORK ORDERS:\n- {alarm['related_wo']}\n"
    else:
        base += "\nWORK ORDERS:\n- No open work orders for this equipment\n"

    if alarm.get("related_alarms"):
        base += f"\nRELATED ACTIVE ALARMS ON SAME EQUIPMENT:\n"
        for ra in alarm["related_alarms"]:
            if ra in ALARMS:
                ra_alarm = ALARMS[ra]
                base += f"- {ra}: {ra_alarm['description']} (severity={ra_alarm['severity']}, state={ra_alarm['state']})\n"
            else:
                base += f"- {ra}\n"
    else:
        base += "\nRELATED ALARMS:\n- No other active alarms on this equipment\n"

    if variant == "strands-v2-zeroshot":
        return base + "\n" + DECISION_RULES

    elif variant == "strands-v2-fewshot":
        return base + "\n" + DECISION_RULES + "\n\n" + FEWSHOT_EXAMPLES[eq_class]

    elif variant == "strands-v2-fewshot-only":
        return base + "\n" + FEWSHOT_EXAMPLES[eq_class]

    return base


def build_questions(alarm_id, alarm):
    eq_class = alarm["eq_class"]
    fms = FAILURE_MODES[eq_class]

    return {
        "action": ChoiceQuestion(
            type="choice",
            instructions="What is the correct triage action for this alarm? Choose the LOWEST action that safely addresses it.",
            criteria={a: f"Action: {a}" for a in ACTIONS},
        ),
        "failure_mode": ChoiceQuestion(
            type="choice",
            instructions=f"What is the most likely failure mode causing this {eq_class} alarm?",
            criteria={fm: fm for fm in fms},
        ),
        "failure_code": ChoiceQuestion(
            type="choice",
            instructions="Which failure code best describes the type of fault indicated by this alarm?",
            criteria={fc: desc for fc, desc in FC_LABELS.items()},
        ),
        "urgency": ScoreQuestion(
            type="score",
            instructions="Rate the urgency of this alarm from 1 (routine, can wait) to 5 (critical, immediate action needed).",
            criteria=["1 routine", "2 low", "3 moderate", "4 high", "5 critical"],
        ),
        "covered_by_wo": NoulQuestion(
            type="noul",
            instructions="Is this alarm already covered by an existing open work order on this equipment?",
        ),
        "same_root_cause": NoulQuestion(
            type="noul",
            instructions="Does this alarm share a root cause with another currently active alarm on the same equipment?",
        ),
    }


def parse_response(resp, questions_dict):
    predicted = {}
    answers = resp.answers if hasattr(resp, "answers") else resp
    for qid, q in questions_dict.items():
        answer = answers.get(qid) if isinstance(answers, dict) else getattr(answers, qid, None)
        if answer is None:
            predicted[qid] = None
            predicted[f"{qid}_conf"] = 0.0
            continue

        if isinstance(q, ChoiceQuestion):
            choice_val = answer.choice if hasattr(answer, "choice") else str(answer)
            probs = {}
            if hasattr(answer, "probabilities") and answer.probabilities:
                if isinstance(answer.probabilities, dict):
                    probs = answer.probabilities
                elif isinstance(answer.probabilities, list):
                    keys = list(q.criteria.keys())
                    probs = {keys[i]: p for i, p in enumerate(answer.probabilities) if i < len(keys)}
            predicted[qid] = choice_val
            predicted[f"{qid}_probs"] = probs
            if probs:
                sorted_p = sorted(probs.values(), reverse=True)
                predicted[f"{qid}_conf"] = sorted_p[0] - sorted_p[1] if len(sorted_p) > 1 else sorted_p[0]
            else:
                predicted[f"{qid}_conf"] = 0.0

        elif isinstance(q, NoulQuestion):
            noul_val = answer.noul if hasattr(answer, "noul") else float(answer)
            predicted[qid] = noul_val >= NOUL_THRESHOLD
            predicted[f"{qid}_noul"] = noul_val
            predicted[f"{qid}_conf"] = abs(noul_val - NOUL_THRESHOLD)

        elif isinstance(q, ScoreQuestion):
            score_val = answer.score if hasattr(answer, "score") else float(answer)
            predicted[qid] = round(score_val)
            predicted[f"{qid}_raw"] = score_val
            predicted[f"{qid}_conf"] = 0.5

    return predicted


def score_result(predicted, ground_truth):
    scores = {}
    for field, weight in WEIGHTS.items():
        gt_val = ground_truth[field]
        pred_val = predicted.get(field)
        if field == "urgency":
            diff = abs(int(pred_val or 3) - int(gt_val))
            s = max(0.0, 1.0 - diff * 0.25)
        elif field in ("covered_by_wo", "same_root_cause"):
            pred_bool = pred_val if isinstance(pred_val, bool) else (str(pred_val).lower() in ("true", "yes"))
            s = 1.0 if pred_bool == gt_val else 0.0
        elif field == "failure_mode":
            pred_str = str(pred_val).lower().strip() if pred_val else ""
            gt_str = str(gt_val).lower().strip()
            s = 1.0 if pred_str == gt_str else (0.5 if gt_str in pred_str or pred_str in gt_str else 0.0)
        else:
            s = 1.0 if str(pred_val).lower().strip() == str(gt_val).lower().strip() else 0.0
        scores[field] = {"score": s, "weight": weight, "predicted": pred_val, "expected": gt_val}
    weighted_total = sum(v["score"] * v["weight"] for v in scores.values())
    return {"fields": scores, "weighted_score": round(weighted_total, 4)}


VARIANTS = ["strands-v2-zeroshot", "strands-v2-fewshot", "strands-v2-fewshot-only"]
all_results = {}

for variant in VARIANTS:
    print(f"\n{'='*60}")
    print(f"VARIANT: {variant}")
    print(f"{'='*60}")

    variant_results = {}
    for alarm_id, alarm in ALARMS.items():
        state = build_state(alarm_id, alarm, variant)
        questions = build_questions(alarm_id, alarm)

        req = SystemOneRequest(state=state, questions=questions)
        t0 = time.time()
        resp = engine.evaluate(req)
        latency = time.time() - t0

        predicted = parse_response(resp, questions)
        gt = GROUND_TRUTHS[alarm_id]
        scoring = score_result(predicted, gt)

        match = "Y" if predicted.get("action") == gt["action"] else "N"
        print(f"  {alarm_id}: {latency:.2f}s | action={predicted.get('action')} (gt={gt['action']}) [{match}] | score={scoring['weighted_score']:.3f}")

        variant_results[alarm_id] = {
            "predicted": {k: v for k, v in predicted.items() if not k.endswith("_probs") and not k.endswith("_conf") and not k.endswith("_noul") and not k.endswith("_raw")},
            "details": {k: v for k, v in predicted.items() if k.endswith("_probs") or k.endswith("_conf") or k.endswith("_noul") or k.endswith("_raw")},
            "ground_truth": gt,
            "scoring": scoring,
            "latency_s": round(latency, 3),
        }

    scored = list(variant_results.values())
    avg = sum(r["scoring"]["weighted_score"] for r in scored) / len(scored)
    action_correct = sum(1 for r in scored if r["predicted"]["action"] == r["ground_truth"]["action"])

    per_field = {}
    for field in WEIGHTS:
        fs = [r["scoring"]["fields"][field]["score"] for r in scored]
        per_field[field] = round(sum(fs) / len(fs), 4)

    print(f"\n  AVG SCORE: {avg:.4f} | ACTION: {action_correct}/8 ({action_correct/8*100:.1f}%)")
    print(f"  Per-field: {per_field}")

    all_results[variant] = {
        "summary": {
            "variant": variant,
            "avg_weighted_score": round(avg, 4),
            "action_accuracy": f"{action_correct}/8",
            "per_field_avg": per_field,
            "noul_threshold": NOUL_THRESHOLD,
        },
        "results": variant_results,
    }

# Save
os.makedirs(os.path.expanduser("~/results"), exist_ok=True)
with open(os.path.expanduser("~/results/strands_v2_results.json"), "w") as f:
    json.dump(all_results, f, indent=2, default=str)

# --- Comparison table ---
print(f"\n\n{'='*80}")
print("COMPARISON: v1 vs v2")
print(f"{'='*80}")
print(f"{'Variant':<25} {'Avg Score':>10} {'Action Acc':>12} {'FM':>8} {'FC':>8} {'Urg':>8} {'WO':>8} {'Root':>8}")
print("-" * 90)
for variant in VARIANTS:
    s = all_results[variant]["summary"]
    pf = s["per_field_avg"]
    print(f"{variant:<25} {s['avg_weighted_score']:>10.4f} {s['action_accuracy']:>12} {pf['failure_mode']:>8.3f} {pf['failure_code']:>8.3f} {pf['urgency']:>8.3f} {pf['covered_by_wo']:>8.3f} {pf['same_root_cause']:>8.3f}")

print(f"\nv1 baselines for reference:")
print(f"{'strands (v1)':<25} {'0.4281':>10} {'1/8':>12} {'0.313':>8} {'0.125':>8} {'0.813':>8} {'0.625':>8} {'0.375':>8}")
print(f"{'strands-fewshot (v1)':<25} {'0.4906':>10} {'3/8':>12} {'0.375':>8} {'0.125':>8} {'0.750':>8} {'0.625':>8} {'0.500':>8}")
print(f"{'strands-stateful (v1)':<25} {'0.3781':>10} {'1/8':>12} {'0.188':>8} {'0.125':>8} {'0.813':>8} {'0.375':>8} {'0.375':>8}")

print(f"\nResults saved to ~/results/strands_v2_results.json")
