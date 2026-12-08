"""Alarm context -> flat feature dict for classical models.

Input is the Watcher-style context used everywhere else
(``{"alarm": {...}, "equipment_class": str, "open_work_orders": [...],
"other_active_alarms": [...]}``), built by ``bert_baseline.data`` for both
synthetic training alarms and benchmark alarms.  Output is a ``{name: value}``
dict for ``sklearn.feature_extraction.DictVectorizer``.

Sensor values are left out on purpose: sensor names and units differ between
the synthetic generator and the benchmark files, so they would not transfer.
"""

from __future__ import annotations

import math
import re
from typing import Any

_WORD = re.compile(r"[a-z]{3,}")
_STOP = {"the", "and", "for", "with", "from", "this", "that", "than", "above", "below", "alarm"}


def _words(text: str | None) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if w not in _STOP}


def featurize(context: dict[str, Any]) -> dict[str, float]:
    alarm = context.get("alarm", {}) or {}
    eq_class = context.get("equipment_class", "unknown") or "unknown"
    eq_id = alarm.get("equipment_id", "")
    severity = float(alarm.get("severity", 0) or 0)
    count = float(alarm.get("alarm_count_7d", 0) or 0)
    repair = float(alarm.get("previous_repair_rate", 0.0) or 0.0)
    state = (alarm.get("state") or "active").lower()
    desc_words = _words(alarm.get("description"))

    f: dict[str, float] = {
        # history and severity
        "severity": severity,
        "severity_ge4": float(severity >= 4),
        "severity_le2": float(severity <= 2),
        "alarm_count_7d": count,
        "log_alarm_count": math.log1p(count),
        "repair_rate": repair,
        "repair_gt_half": float(repair > 0.5),
        "nuisance": float(count >= 5 and repair < 0.2),   # fires often, rarely needs fixing
        f"state={state}": 1.0,
        f"eq_class={eq_class}": 1.0,
        f"rule={alarm.get('rule_id') or 'none'}": 1.0,
    }
    for w in desc_words:
        f[f"desc={w}"] = 1.0

    # work orders
    wos = context.get("open_work_orders", []) or []
    f["n_work_orders"] = float(len(wos))
    f["has_work_order"] = float(bool(wos))
    wo_overlap = 0
    for wo in wos:
        if wo.get("failurecode"):
            f["wo_has_failurecode"] = 1.0
        if wo.get("equipment_id") and wo.get("equipment_id") == eq_id:
            f["wo_same_equipment"] = 1.0
        wo_overlap = max(wo_overlap, len(desc_words & _words(wo.get("description"))))
    f["wo_desc_overlap"] = float(wo_overlap)

    # other active alarms
    others = context.get("other_active_alarms", []) or []
    same_eq = [a for a in others if a.get("equipment_id", eq_id) == eq_id]
    f["n_other_alarms"] = float(len(others))
    f["n_other_same_equipment"] = float(len(same_eq))
    f["other_desc_overlap"] = float(max(
        (len(desc_words & _words(a.get("description"))) for a in others), default=0))
    return f
