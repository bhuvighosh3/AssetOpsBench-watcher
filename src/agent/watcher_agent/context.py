"""Triage context fetcher for the Watcher agent.

Gathers the context a decision model needs: failure modes, failure codes,
open work orders, and other active alarms for the same equipment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TriageContext:
    """Everything the Watcher needs alongside the alarm itself."""

    equipment_class: str = ""
    failure_modes: list[str] = field(default_factory=list)
    failure_codes: list[dict[str, str]] = field(default_factory=list)
    open_work_orders: list[dict[str, Any]] = field(default_factory=list)
    other_active_alarms: list[dict[str, Any]] = field(default_factory=list)


async def fetch_triage_context(
    alarm: dict,
    couch_url: str = "http://localhost:5984",
    couch_user: str = "admin",
    couch_password: str = "password",
) -> TriageContext:
    """Fetch triage context from CouchDB for the given alarm.

    Queries: asset profile, failure modes, failure codes, open work orders
    for the equipment, and other active alarms.
    """
    import couchdb3

    equipment_id = alarm.get("equipment_id", "")

    server = couchdb3.Server(couch_url, user=couch_user, password=couch_password)

    ctx = TriageContext()

    def _docs(res: object) -> list[dict]:
        return res.get("docs", []) if isinstance(res, dict) else []

    # Failure modes
    try:
        fm_db = server["failure_mode"]
        for doc in _docs(fm_db.find({})):
            modes = doc.get("failure_modes", [])
            if isinstance(modes, list):
                ctx.failure_modes.extend(modes)
            ctx.equipment_class = doc.get("asset_class", ctx.equipment_class)
    except Exception:
        pass

    # Failure codes
    try:
        fc_db = server["failure_code"]
        for doc in _docs(fc_db.find({})):
            ctx.failure_codes.append({
                "code": doc.get("code", ""),
                "description": doc.get("description", ""),
            })
    except Exception:
        pass

    # Open work orders for this equipment
    try:
        wo_db = server["workorder"]
        for doc in _docs(wo_db.find(
            {"assetnum": equipment_id, "status": {"$in": ["WAPPR", "APPR", "INPRG"]}},
            limit=20,
        )):
            ctx.open_work_orders.append({
                k: doc.get(k)
                for k in ("wonum", "description", "status", "failurecode", "wopriority", "assetnum")
            })
    except Exception:
        pass

    # Other active alarms for the same equipment
    try:
        alert_db = server["alert"]
        alarm_id = alarm.get("alert_id", "")
        for doc in _docs(alert_db.find(
            {
                "equipment_id": equipment_id,
                "state": {"$in": ["active", "acknowledged"]},
                "alert_id": {"$ne": alarm_id},
            },
            limit=20,
        )):
            ctx.other_active_alarms.append({
                k: doc.get(k)
                for k in ("alert_id", "rule_id", "description", "severity", "start_time")
            })
    except Exception:
        pass

    return ctx


def build_offline_context(
    alarm: dict,
    failure_modes: list[str] | None = None,
    failure_codes: list[dict[str, str]] | None = None,
    open_work_orders: list[dict[str, Any]] | None = None,
    other_active_alarms: list[dict[str, Any]] | None = None,
) -> TriageContext:
    """Build a TriageContext from pre-loaded data (for tests and offline runs)."""
    return TriageContext(
        equipment_class=alarm.get("equipment_class", "unknown"),
        failure_modes=failure_modes or [],
        failure_codes=failure_codes or [],
        open_work_orders=open_work_orders or [],
        other_active_alarms=other_active_alarms or [],
    )
