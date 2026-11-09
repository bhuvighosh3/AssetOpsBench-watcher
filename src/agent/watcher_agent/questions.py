"""Triage question builders for the Watcher agent.

Translates an alarm + its context into a :class:`TriageBatch` of 6 typed
:class:`DecisionRequest` objects that any :class:`DecisionBackend` can answer.
"""

from __future__ import annotations

from typing import Any

from jev.models import ChoiceOption, DecisionRequest, TriageBatch

from .context import TriageContext


_ACTION_OPTIONS = [
    ChoiceOption(label="ignore", description="No action needed; alarm is noise or a known harmless condition."),
    ChoiceOption(label="keep_watching", description="Monitor the situation; not urgent yet but could develop."),
    ChoiceOption(label="wake_investigator", description="Escalate to the LLM investigator agent for diagnosis and work order drafting."),
    ChoiceOption(label="alert_human", description="Immediately notify a human operator; potential safety-critical condition."),
]


def _build_context_summary(alarm: dict, ctx: TriageContext) -> dict[str, Any]:
    """Build the shared context dict passed to every decision request."""
    return {
        "alarm": {
            "alert_id": alarm.get("alert_id"),
            "equipment_id": alarm.get("equipment_id"),
            "rule_id": alarm.get("rule_id"),
            "severity": alarm.get("severity"),
            "description": alarm.get("description"),
            "sensor_snapshot": alarm.get("sensor_snapshot"),
            "alarm_count_7d": alarm.get("alarm_count_7d"),
            "previous_repair_rate": alarm.get("previous_repair_rate"),
        },
        "equipment_class": ctx.equipment_class,
        "open_work_orders": [
            {"wonum": wo.get("wonum"), "description": wo.get("description"), "status": wo.get("status"), "failurecode": wo.get("failurecode")}
            for wo in ctx.open_work_orders
        ],
        "other_active_alarms": [
            {"alert_id": a.get("alert_id"), "rule_id": a.get("rule_id"), "description": a.get("description")}
            for a in ctx.other_active_alarms
        ],
    }


def build_triage_batch(alarm: dict, ctx: TriageContext) -> TriageBatch:
    """Build the 6 triage questions for one alarm."""
    alarm_id = alarm["alert_id"]
    equip = alarm.get("equipment_id", "unknown")
    desc = alarm.get("description", "")
    shared_ctx = _build_context_summary(alarm, ctx)

    failure_mode_options = [
        ChoiceOption(label=fm, description=None) for fm in ctx.failure_modes
    ] if ctx.failure_modes else [ChoiceOption(label="unknown", description="No failure modes available")]

    failure_code_options = [
        ChoiceOption(label=fc["code"], description=fc.get("description"))
        for fc in ctx.failure_codes
    ] if ctx.failure_codes else [ChoiceOption(label="unknown", description="No failure codes available")]

    requests = [
        DecisionRequest(
            question_id=f"{alarm_id}_action",
            question_text=f"Given this alarm on {equip}: {desc}. What action should be taken?",
            question_type="multiple_choice",
            options=_ACTION_OPTIONS,
            context=shared_ctx,
        ),
        DecisionRequest(
            question_id=f"{alarm_id}_failure_mode",
            question_text=f"Which failure mode is most likely developing on {equip}?",
            question_type="multiple_choice",
            options=failure_mode_options,
            context=shared_ctx,
        ),
        DecisionRequest(
            question_id=f"{alarm_id}_failure_code",
            question_text=f"Which failure code best matches this alarm on {equip}: {desc}?",
            question_type="multiple_choice",
            options=failure_code_options,
            context=shared_ctx,
        ),
        DecisionRequest(
            question_id=f"{alarm_id}_urgency",
            question_text=f"How urgent is this alarm on {equip}? 1=routine, 5=immediate danger.",
            question_type="rating",
            rating_min=1,
            rating_max=5,
            context=shared_ctx,
        ),
        DecisionRequest(
            question_id=f"{alarm_id}_covered_by_wo",
            question_text=f"Is this alarm on {equip} already covered by an open work order?",
            question_type="yes_no",
            context=shared_ctx,
        ),
        DecisionRequest(
            question_id=f"{alarm_id}_same_root_cause",
            question_text=f"Does this alarm on {equip} share a root cause with another active alarm?",
            question_type="yes_no",
            context=shared_ctx,
        ),
    ]

    return TriageBatch(alarm_id=alarm_id, requests=requests)
