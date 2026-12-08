"""Tier 2: Rule-based ground-truth label generation with soft probabilities."""

from __future__ import annotations

import math
from typing import Any

from agent.watcher_agent.context import TriageContext
from agent.watcher_agent.questions import build_triage_batch
from jev.models import DecisionRequest, DecisionResult

from .rule_to_label_maps import (
    RULE_TO_FAILURE_CODES,
    RULE_TO_FAILURE_MODES,
    SEVERITY_TO_BASE_URGENCY,
)

_SOFT_TEMPERATURE = 1.5


def _softmax(logits: dict[str, float], temperature: float = _SOFT_TEMPERATURE) -> dict[str, float]:
    scaled = {k: v / temperature for k, v in logits.items()}
    max_val = max(scaled.values())
    exps = {k: math.exp(v - max_val) for k, v in scaled.items()}
    total = sum(exps.values())
    return {k: round(v / total, 4) for k, v in exps.items()}


def _label_action(alarm: dict[str, Any], ctx: TriageContext) -> tuple[str, dict[str, float]]:
    severity = alarm.get("severity", 3)
    repair_rate = alarm.get("previous_repair_rate", 0.0)
    count_7d = alarm.get("alarm_count_7d", 0)
    has_covering_wo = _has_covering_wo(alarm, ctx)

    logits = {"ignore": 0.0, "keep_watching": 0.0, "wake_investigator": 0.0, "alert_human": 0.0}

    if severity >= 4 and repair_rate > 0.5:
        logits["alert_human"] = 3.0
        logits["wake_investigator"] = 1.5
    elif count_7d >= 6 and repair_rate < 0.1:
        logits["ignore"] = 3.0
        logits["keep_watching"] = 1.0
    elif severity >= 3 and not has_covering_wo:
        logits["wake_investigator"] = 2.5
        logits["keep_watching"] = 1.0
        logits["alert_human"] = 0.5
    elif has_covering_wo:
        logits["keep_watching"] = 2.5
        logits["ignore"] = 1.0
    elif severity <= 2 and count_7d <= 2:
        logits["keep_watching"] = 2.0
        logits["ignore"] = 1.5
    else:
        logits["keep_watching"] = 1.5
        logits["wake_investigator"] = 1.0

    probs = _softmax(logits)
    chosen = max(probs, key=probs.get)  # type: ignore[arg-type]
    return chosen, probs


def _has_covering_wo(alarm: dict[str, Any], ctx: TriageContext) -> bool:
    eq_id = alarm.get("equipment_id", "")
    rule_desc = alarm.get("description", "").lower()
    for wo in ctx.open_work_orders:
        wo_eq = wo.get("equipment_id", wo.get("asset", ""))
        if wo_eq and wo_eq != eq_id:
            continue
        wo_desc = wo.get("description", "").lower()
        if any(word in wo_desc for word in rule_desc.split()[:3] if len(word) > 3):
            return True
        if wo.get("failurecode"):
            return True
    return False


def _label_failure_mode(
    alarm: dict[str, Any], ctx: TriageContext
) -> tuple[str, dict[str, float]]:
    rule_id = alarm.get("rule_id", "")
    weighted = RULE_TO_FAILURE_MODES.get(rule_id, [])

    # Ordered, not a set: set iteration order of strings changes with every
    # Python process (hash randomisation), which made tied labels -- and so
    # the generated dataset -- differ from run to run with the same seed.
    available = list(dict.fromkeys(ctx.failure_modes))
    logits: dict[str, float] = {}
    for fm in available:
        logits[fm] = 0.1
    for fm, weight in weighted:
        if fm in available:
            logits[fm] = weight * 5.0

    if not logits:
        return "unknown", {"unknown": 1.0}

    probs = _softmax(logits)
    chosen = max(probs, key=probs.get)  # type: ignore[arg-type]
    return chosen, probs


def _label_failure_code(alarm: dict[str, Any]) -> tuple[str, dict[str, float]]:
    rule_id = alarm.get("rule_id", "")
    weighted = RULE_TO_FAILURE_CODES.get(rule_id, [])

    all_codes = [f"FC{i:03d}" for i in range(1, 11)]
    logits: dict[str, float] = {c: 0.1 for c in all_codes}
    for code, weight in weighted:
        logits[code] = weight * 5.0

    probs = _softmax(logits)
    chosen = max(probs, key=probs.get)  # type: ignore[arg-type]
    return chosen, probs


def _label_urgency(alarm: dict[str, Any]) -> tuple[str, dict[str, float]]:
    severity = alarm.get("severity", 3)
    repair_rate = alarm.get("previous_repair_rate", 0.0)
    count_7d = alarm.get("alarm_count_7d", 0)

    base = SEVERITY_TO_BASE_URGENCY.get(severity, 3.0)
    boost = 0.0
    if repair_rate > 0.5:
        boost += 0.5
    if count_7d > 5:
        boost += 0.3
    raw = base + boost
    urgency = max(1, min(5, round(raw)))

    logits: dict[str, float] = {}
    for level in range(1, 6):
        dist = abs(level - raw)
        logits[str(level)] = max(0.0, 3.0 - dist * 1.5)

    probs = _softmax(logits)
    return str(urgency), probs


def _label_covered_by_wo(alarm: dict[str, Any], ctx: TriageContext) -> tuple[str, dict[str, float]]:
    covered = _has_covering_wo(alarm, ctx)
    if covered:
        probs = {"yes": 0.78, "no": 0.22}
    else:
        probs = {"yes": 0.12, "no": 0.88}
    return "yes" if covered else "no", probs


def _label_same_root_cause(alarm: dict[str, Any], ctx: TriageContext) -> tuple[str, dict[str, float]]:
    eq_id = alarm.get("equipment_id", "")
    for other in ctx.other_active_alarms:
        if other.get("equipment_id") == eq_id:
            return "yes", {"yes": 0.72, "no": 0.28}
    if len(ctx.other_active_alarms) > 0:
        return "no", {"yes": 0.30, "no": 0.70}
    return "no", {"yes": 0.05, "no": 0.95}


_LABELERS = [
    _label_action,
    _label_failure_mode,
    _label_failure_code,
    _label_urgency,
    _label_covered_by_wo,
    _label_same_root_cause,
]


def label_alarm(
    alarm: dict[str, Any], ctx: TriageContext
) -> list[tuple[DecisionRequest, DecisionResult]]:
    """Generate labeled (request, result) pairs for all 6 triage questions."""
    batch = build_triage_batch(alarm, ctx)
    pairs: list[tuple[DecisionRequest, DecisionResult]] = []

    labeler_args = [
        (alarm, ctx),      # action
        (alarm, ctx),      # failure_mode
        (alarm,),          # failure_code
        (alarm,),          # urgency
        (alarm, ctx),      # covered_by_wo
        (alarm, ctx),      # same_root_cause
    ]

    for req, (labeler, args) in zip(batch.requests, zip(_LABELERS, labeler_args)):
        chosen, probs = labeler(*args)
        result = DecisionResult(
            question_id=req.question_id,
            chosen=chosen,
            probabilities=probs,
            latency_ms=0.0,
        )
        pairs.append((req, result))

    return pairs
