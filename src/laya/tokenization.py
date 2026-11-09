"""Serialize DecisionRequest into text for the ModernBERT encoder."""

from __future__ import annotations

from jev.models import DecisionRequest


def serialize_request(request: DecisionRequest) -> str:
    """Convert a DecisionRequest to the Laya input format string.

    The format uses bracketed section markers so the encoder learns to
    attend to structured fields.  Max ~512 tokens after tokenization.
    """
    parts: list[str] = []

    parts.append(f"[QUESTION] {request.question_text}")
    parts.append(f"[TYPE] {request.question_type}")

    if request.question_type == "multiple_choice" and request.options:
        opt_strs = []
        for o in request.options:
            if o.description:
                opt_strs.append(f"{o.label}: {o.description}")
            else:
                opt_strs.append(o.label)
        parts.append(f"[OPTIONS] {' | '.join(opt_strs)}")

    elif request.question_type == "rating":
        lo = request.rating_min or 1
        hi = request.rating_max or 5
        parts.append(f"[RANGE] {lo}-{hi}")

    elif request.question_type == "yes_no":
        parts.append("[OPTIONS] yes | no")

    ctx = request.context
    if ctx:
        alarm = ctx.get("alarm", {})
        eq_class = ctx.get("equipment_class", "unknown")
        eq_id = alarm.get("equipment_id", "unknown")
        parts.append(f"[EQUIPMENT] {eq_class} — {eq_id}")

        severity = alarm.get("severity", "")
        rule_id = alarm.get("rule_id", "")
        count_7d = alarm.get("alarm_count_7d", "")
        repair_rate = alarm.get("previous_repair_rate", "")
        parts.append(
            f"[ALARM] severity={severity}, rule={rule_id}, "
            f"count_7d={count_7d}, repair_rate={repair_rate}"
        )

        snapshot = alarm.get("sensor_snapshot", {})
        if snapshot:
            sensor_strs = [f"{k}={v}" for k, v in snapshot.items()]
            parts.append(f"[SENSORS] {', '.join(sensor_strs[:8])}")

        wos = ctx.get("open_work_orders", [])
        if wos:
            wo_strs = []
            for wo in wos[:3]:
                desc = wo.get("description", "")
                status = wo.get("status", "")
                wo_strs.append(f"{desc} ({status})")
            parts.append(f"[WORK_ORDERS] {len(wos)} open: {', '.join(wo_strs)}")
        else:
            parts.append("[WORK_ORDERS] none")

        other = ctx.get("other_active_alarms", [])
        if other:
            alr_strs = [a.get("description", a.get("alert_id", "")) for a in other[:3]]
            parts.append(f"[OTHER_ALARMS] {len(other)} active: {', '.join(alr_strs)}")
        else:
            parts.append("[OTHER_ALARMS] none")

        examples = ctx.get("examples", [])
        if examples:
            ex_strs = []
            for ex in examples[:3]:
                summary = ex.get("alarm_summary", "")
                answer = ex.get("answer", "")
                conf = ex.get("confidence", "")
                ex_strs.append(f"{summary} → {answer} ({conf})")
            parts.append(f"[EXAMPLES] {' | '.join(ex_strs)}")

    return "\n".join(parts)
