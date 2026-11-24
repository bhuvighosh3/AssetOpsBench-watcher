"""Shared triage evaluation utilities.

Extracted from ``strands_eval.py`` so that all eval backends
(strands, kev, jev, qwen, rule_baseline) use one copy of:
  - build_state / build_questions  (prompt engineering)
  - score_result / WEIGHTS          (scoring)
  - FC_LABELS / ACTIONS             (option lists)
  - DECISION_RULES                  (triage framework text)
"""

from __future__ import annotations

import json
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ACTIONS = ["ignore", "keep_watching", "wake_investigator", "alert_human"]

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

WEIGHTS = {
    "action": 0.25, "failure_mode": 0.20, "failure_code": 0.15,
    "urgency": 0.15, "covered_by_wo": 0.15, "same_root_cause": 0.10,
}

NOUL_THRESHOLD = 0.3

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


# ---------------------------------------------------------------------------
# Equipment profile builder (data-driven, replaces hardcoded profiles)
# ---------------------------------------------------------------------------

_HARDCODED_PROFILES = {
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


def get_equipment_profile(eq_class: str, dataset: dict | None = None) -> dict:
    """Return an equipment profile for the given class.

    Uses the hardcoded profiles for backward compatibility with the original
    8 alarms.  For new equipment classes, builds a profile from the dataset's
    asset_profile / failure_modes / alarm_rules data.
    """
    if eq_class in _HARDCODED_PROFILES:
        return _HARDCODED_PROFILES[eq_class]

    if dataset is None:
        return {
            "type": eq_class,
            "critical_params": "See sensor snapshot",
            "normal_ranges": "See alarm thresholds",
            "common_failures": "See failure modes list",
            "failure_cascade": "Consult equipment documentation",
        }

    fm_list = dataset.get("failure_modes", {}).get(eq_class, [])
    rules = [
        r for r in dataset.get("alarm_rules", [])
        if r.get("equipment_class") == eq_class
    ]
    assets = [
        a for a in dataset.get("equipment_profiles", [])
        if a.get("assettype", "").lower().replace("_", "") == eq_class.replace("_", "")
    ]

    sensors = []
    for a in assets:
        sensors.extend(a.get("sensors", []))

    thresholds = []
    for r in rules:
        thresholds.append(
            f"{r['sensor']} {r['condition']} {r['threshold']} {r.get('threshold_unit', '')}"
        )

    return {
        "type": eq_class.replace("_", " ").title(),
        "critical_params": ", ".join(sensors[:8]) if sensors else "See sensor snapshot",
        "normal_ranges": "; ".join(thresholds) if thresholds else "See alarm thresholds",
        "common_failures": ", ".join(fm_list) if fm_list else "Unknown",
        "failure_cascade": "Consult equipment documentation",
    }


# ---------------------------------------------------------------------------
# Few-shot text builder (from pool only, never test set)
# ---------------------------------------------------------------------------

def build_fewshot_text(dataset: dict, eq_class: str) -> str:
    """Generate few-shot examples text from the dataset's fewshot pool.

    Uses only alarms in ``dataset["fewshot_pool"]`` and their ground truths.
    Falls back to examples from the closest available equipment class.
    """
    pool_ids = set(dataset.get("fewshot_pool", []))
    pool_alarms = dataset.get("fewshot_alarms", {})
    pool_gts = {}
    # Load fewshot ground truths if available
    for aid, alarm in pool_alarms.items():
        if aid in pool_ids:
            gt_key = aid
            if gt_key in dataset.get("ground_truths", {}):
                pool_gts[aid] = dataset["ground_truths"][gt_key]

    # Filter to matching equipment class
    matches = [
        (pool_alarms[aid], pool_gts[aid])
        for aid in pool_ids
        if aid in pool_alarms and aid in pool_gts
        and pool_alarms[aid].get("eq_class") == eq_class
    ]

    if not matches:
        # Fall back to any available fewshot examples
        matches = [
            (pool_alarms[aid], pool_gts[aid])
            for aid in pool_ids
            if aid in pool_alarms and aid in pool_gts
        ][:3]

    if not matches:
        return ""

    lines = [f"PAST TRIAGE DECISIONS ON SIMILAR {eq_class.upper()} ALARMS:\n"]
    for i, (alarm, gt) in enumerate(matches, 1):
        src = gt.get("same_root_cause", False)
        src_str = "yes" if src else "no"
        lines.append(
            f"Decision {i}: {alarm['eq_class']} alarm, severity={alarm['severity']}, "
            f"state={alarm['state']}, {alarm['description']}, "
            f"repair_rate={alarm['previous_repair_rate']}\n"
            f"Result: action={gt['action']}, urgency={gt['urgency']}, "
            f"failure_mode={gt['failure_mode']}, failure_code={gt['failure_code']}, "
            f"covered_by_wo={'yes' if gt['covered_by_wo'] else 'no'}, "
            f"same_root_cause={src_str}\n"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Legacy few-shot examples (exact text from original strands_eval.py)
# ---------------------------------------------------------------------------

_LEGACY_FEWSHOT: dict[str, str] = {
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


_CONTRASTIVE_PAIRS = """CONTRASTIVE TRIAGE EXAMPLES — same surface features, different correct actions

Each pair shows two alarms that look similar but require different responses.
Focus on the DISCRIMINATING FACTOR that changes the correct action.

PAIR 1: High severity does NOT always mean alert_human
─────────────────────────────────────────────────────
Alarm A: Chiller, severity=4, state=active, condenser temp 97°F > 95°F limit, repair_rate=0.67, no existing WO, 1 alarm this week
→ action=alert_human | WHY: Safety-critical temp exceedance, high repair rate, no one is working on it yet

Alarm B: Motor, severity=4, state=active, current 16.2A > 15A limit, repair_rate=0.6, BUT motor is already shut down for planned maintenance per WO-9999
→ action=keep_watching | WHY: Despite severity 4, the motor is already offline for maintenance. The overcurrent was a startup test. The WO covers it. Escalating would page someone about a known condition.
DISCRIMINATING FACTOR: Work context overrides severity. A severity-4 alarm during planned maintenance is a known condition, not an emergency.

PAIR 2: Low severity does NOT always mean ignore/keep_watching
──────────────────────────────────────────────────────────────
Alarm A: Pump, severity=2, state=cleared, vibration 7.3 mm/s > 7.1 threshold, 6 alarms this week, repair_rate=0.05
→ action=ignore | WHY: Cleared, fires 6x/week, only 5% need repair — classic nuisance alarm

Alarm B: AHU, severity=2, state=active, filter DP 2.8 inWC > 2.5 threshold, 12 alarms this week, repair_rate=0.85, no WO
→ action=wake_investigator | WHY: Despite low severity, the repair rate is 85% and it fires 12x/week — this alarm almost always means a real problem. No one is investigating yet.
DISCRIMINATING FACTOR: Repair rate + alarm frequency. Low severity with high repair rate = real fault that needs investigation. Low severity with low repair rate = noise.

PAIR 3: Existing work order does NOT always mean covered
────────────────────────────────────────────────────────
Alarm A: Pump, severity=3, state=active, vibration 8.4 mm/s, WO-1000046 open for vibration on this pump
→ covered_by_wo=yes, action=keep_watching | WHY: The WO directly addresses this alarm's condition

Alarm B: Chiller, severity=3, state=active, efficiency drop to 0.68, WO-5500 exists but is for condenser TUBE CLEANING on a DIFFERENT chiller (Chiller 3, not Chiller 6)
→ covered_by_wo=no, action=wake_investigator | WHY: The WO is for a different piece of equipment. Having *any* WO in the system doesn't mean *this* alarm is covered. Check which equipment and which fault the WO addresses.
DISCRIMINATING FACTOR: WO equipment match. A work order only covers an alarm if it's for the SAME equipment AND addresses the SAME or related fault.

PAIR 4: Same equipment does NOT always mean same root cause
───────────────────────────────────────────────────────────
Alarm A: Chiller 6, condenser flow low (42 GPM) + Chiller 6 efficiency drop (0.68)
→ same_root_cause=yes | WHY: Flow reduction causes efficiency drop — both are symptoms of condenser fouling

Alarm B: Chiller 6, condenser flow low + Chiller 6 evaporator approach high (startup transient)
→ same_root_cause=no | WHY: The evaporator alarm fires during every startup and self-clears (8x/week, 4% repair rate). It's a nuisance alarm. The flow alarm is a real fouling problem. Same equipment, independent causes.
DISCRIMINATING FACTOR: Causal mechanism, not co-location. Two alarms on the same equipment can have completely independent causes. Check whether one symptom logically causes or accompanies the other."""


def _get_fewshot_text(
    dataset: dict, eq_class: str, use_legacy: bool,
) -> str:
    """Return few-shot text, using legacy examples when appropriate."""
    if use_legacy and eq_class in _LEGACY_FEWSHOT:
        return _LEGACY_FEWSHOT[eq_class]
    return build_fewshot_text(dataset, eq_class)


# ---------------------------------------------------------------------------
# State builder
# ---------------------------------------------------------------------------

def build_state(
    alarm_id: str,
    alarm: dict,
    variant: str,
    dataset: dict | None = None,
) -> str:
    """Build a detailed state string for the model.

    Parameters
    ----------
    alarm_id : str
        The alarm identifier.
    alarm : dict
        Alarm record (from the dataset's ``alarms`` dict).
    variant : str
        One of ``"strands-v2-zeroshot"``, ``"strands-v2-fewshot"``,
        ``"strands-v2-fewshot-only"``.
    dataset : dict, optional
        The loaded dataset (from ``load_triage_dataset``).  Used for
        looking up related alarm descriptions and generating few-shot
        examples from the pool.  When *None*, related alarms are listed
        by ID only.
    """
    eq_class = alarm["eq_class"]
    profile = get_equipment_profile(eq_class, dataset)

    all_alarms = dataset["alarms"] if dataset else {}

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
        base += "\nRELATED ACTIVE ALARMS ON SAME EQUIPMENT:\n"
        for ra in alarm["related_alarms"]:
            if ra in all_alarms:
                ra_alarm = all_alarms[ra]
                base += (
                    f"- {ra}: {ra_alarm['description']} "
                    f"(severity={ra_alarm['severity']}, state={ra_alarm['state']})\n"
                )
            else:
                base += f"- {ra}\n"
    else:
        base += "\nRELATED ALARMS:\n- No other active alarms on this equipment\n"

    # Determine whether to use legacy few-shot examples.
    # Legacy = no fewshot pool loaded, so we fall back to the original text.
    use_legacy = not dataset or not dataset.get("fewshot_pool")

    if variant == "strands-v2-zeroshot":
        return base + "\n" + DECISION_RULES

    elif variant == "strands-v2-fewshot":
        fewshot = _get_fewshot_text(dataset or {}, eq_class, use_legacy)
        return base + "\n" + DECISION_RULES + "\n\n" + fewshot

    elif variant == "strands-v2-contrastive":
        return base + "\n" + DECISION_RULES + "\n\n" + _CONTRASTIVE_PAIRS

    elif variant == "strands-v2-fewshot-only":
        fewshot = _get_fewshot_text(dataset or {}, eq_class, use_legacy)
        return base + "\n" + fewshot

    return base


# ---------------------------------------------------------------------------
# Question builder
# ---------------------------------------------------------------------------

def build_questions(
    alarm_id: str,
    alarm: dict,
    dataset: dict | None = None,
) -> dict[str, Any]:
    """Build the six triage questions for one alarm.

    Returns a dict keyed by question ID whose values are dicts with
    ``type``, ``instructions``, and (for choice questions) ``criteria``.
    The dict format matches the ChoiceQuestion / NoulQuestion /
    ScoreQuestion schema used by strands_decider and the eval harness.
    """
    eq_class = alarm["eq_class"]

    if dataset:
        fms = dataset["failure_modes"].get(eq_class, [])
    else:
        fms = []

    if not fms:
        from evaluation.alarm_loader import load_triage_dataset
        ds = load_triage_dataset(split="all")
        fms = ds["failure_modes"].get(eq_class, [])

    return {
        "action": {
            "type": "choice",
            "instructions": "What is the correct triage action for this alarm? Choose the LOWEST action that safely addresses it.",
            "criteria": {a: f"Action: {a}" for a in ACTIONS},
        },
        "failure_mode": {
            "type": "choice",
            "instructions": f"What is the most likely failure mode causing this {eq_class} alarm?",
            "criteria": {fm: fm for fm in fms},
        },
        "failure_code": {
            "type": "choice",
            "instructions": "Which failure code best describes the type of fault indicated by this alarm?",
            "criteria": {fc: desc for fc, desc in FC_LABELS.items()},
        },
        "urgency": {
            "type": "score",
            "instructions": "Rate the urgency of this alarm from 1 (routine, can wait) to 5 (critical, immediate action needed).",
            "criteria": ["1 routine", "2 low", "3 moderate", "4 high", "5 critical"],
        },
        "covered_by_wo": {
            "type": "noul",
            "instructions": "Is this alarm already covered by an existing open work order on this equipment?",
        },
        "same_root_cause": {
            "type": "noul",
            "instructions": "Does this alarm share a root cause with another currently active alarm on the same equipment?",
        },
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_result(predicted: dict, ground_truth: dict) -> dict:
    """Score a predicted triage result against ground truth.

    Returns ``{"fields": {field: {score, weight, predicted, expected}},
    "weighted_score": float}``.
    """
    scores: dict[str, dict] = {}
    for field, weight in WEIGHTS.items():
        gt_val = ground_truth[field]
        pred_val = predicted.get(field)
        if field == "urgency":
            diff = abs(int(pred_val or 3) - int(gt_val))
            s = max(0.0, 1.0 - diff * 0.25)
        elif field in ("covered_by_wo", "same_root_cause"):
            pred_bool = (
                pred_val if isinstance(pred_val, bool)
                else (str(pred_val).lower() in ("true", "yes"))
            )
            s = 1.0 if pred_bool == gt_val else 0.0
        elif field == "failure_mode":
            pred_str = str(pred_val).lower().strip() if pred_val else ""
            gt_str = str(gt_val).lower().strip()
            s = (
                1.0 if pred_str == gt_str
                else (0.5 if gt_str in pred_str or pred_str in gt_str else 0.0)
            )
        else:
            s = 1.0 if str(pred_val).lower().strip() == str(gt_val).lower().strip() else 0.0
        scores[field] = {"score": s, "weight": weight, "predicted": pred_val, "expected": gt_val}
    weighted_total = sum(v["score"] * v["weight"] for v in scores.values())
    return {"fields": scores, "weighted_score": round(weighted_total, 4)}
