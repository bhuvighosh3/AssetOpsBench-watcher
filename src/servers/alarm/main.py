"""Alarm MCP server entry point.

Provides alarm lookup, history, rule catalog, and acknowledgement tools
backed by CouchDB.  Follows the AssetOpsBench FastMCP server convention.

Env: COUCHDB_URL, COUCHDB_USERNAME, COUCHDB_PASSWORD, ALERT_DBNAME.
"""

import logging
import os
from collections import Counter
from typing import Optional, Union

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .models import (
    AlarmHistoryResult,
    AlarmItem,
    AlarmMutationResult,
    AlarmResult,
    AlarmRulesResult,
    AlarmRuleItem,
    AlarmsResult,
    AssetAlarmSummaryResult,
    ErrorResult,
)

load_dotenv()

_log_level = getattr(
    logging, os.environ.get("LOG_LEVEL", "WARNING").upper(), logging.WARNING
)
logging.basicConfig(level=_log_level)

mcp = FastMCP(
    "alarm",
    instructions="Alarm management for industrial assets, backed by CouchDB. "
    "Query active alarms, alarm history, alarm rules, and acknowledge alarms.",
)

_db = None
_rules_cache: list[dict] | None = None


def db():
    global _db
    if _db is None:
        import couchdb3

        server = couchdb3.Server(
            os.environ.get("COUCHDB_URL", "http://localhost:5984"),
            user=os.environ.get("COUCHDB_USERNAME", "admin"),
            password=os.environ.get("COUCHDB_PASSWORD", "password"),
        )
        db_name = os.environ.get("ALERT_DBNAME", "alert")
        _db = server[db_name]
    return _db


def _to_alarm_item(doc: dict) -> AlarmItem:
    d = {k: v for k, v in doc.items() if not k.startswith("_")}
    return AlarmItem.model_validate(d)


def _find(selector: dict, limit: int = 200) -> list[dict]:
    result = db().find(selector, limit=limit)
    return list(result)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True),
)
def list_active_alarms(
    equipment_id: Optional[str] = None,
    severity_min: Optional[int] = None,
    site_id: Optional[str] = None,
) -> Union[AlarmsResult, ErrorResult]:
    """List currently active alarms, optionally filtered by equipment, severity, or site."""
    selector: dict = {"state": {"$in": ["active", "acknowledged"]}}
    if equipment_id:
        selector["equipment_id"] = equipment_id
    if severity_min is not None:
        selector["severity"] = {"$gte": severity_min}
    if site_id:
        selector["site_id"] = site_id

    docs = _find(selector)
    alarms = [_to_alarm_item(d) for d in docs]
    return AlarmsResult(
        total=len(alarms),
        alarms=alarms,
        message=f"Found {len(alarms)} active alarm(s).",
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True),
)
def get_alarm(alert_id: str) -> Union[AlarmResult, ErrorResult]:
    """Get full details for a single alarm by its alert_id."""
    docs = _find({"alert_id": alert_id}, limit=1)
    if not docs:
        return ErrorResult(error=f"No alarm found with alert_id={alert_id!r}")
    return AlarmResult(
        alarm=_to_alarm_item(docs[0]),
        message=f"Alarm {alert_id} retrieved.",
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True),
)
def get_alarm_history(
    equipment_id: str,
    limit: int = 50,
) -> Union[AlarmHistoryResult, ErrorResult]:
    """Get alarm history for an asset, most recent first."""
    docs = _find({"equipment_id": equipment_id}, limit=limit)
    docs.sort(key=lambda d: d.get("start_time", ""), reverse=True)
    alarms = [_to_alarm_item(d) for d in docs]
    return AlarmHistoryResult(
        equipment_id=equipment_id,
        total=len(alarms),
        alarms=alarms,
        message=f"Found {len(alarms)} alarm(s) for {equipment_id}.",
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True),
)
def get_alarm_rules(
    equipment_class: Optional[str] = None,
) -> Union[AlarmRulesResult, ErrorResult]:
    """Get alarm rule definitions, optionally filtered by equipment class."""
    global _rules_cache
    if _rules_cache is None:
        import json
        from pathlib import Path

        rules_path = (
            Path(__file__).resolve().parents[2]
            / "couchdb"
            / "scenarios_data"
            / "shared"
            / "alert"
            / "alarm_rules.json"
        )
        if rules_path.exists():
            _rules_cache = json.loads(rules_path.read_text())
        else:
            _rules_cache = []

    rules = _rules_cache
    if equipment_class:
        rules = [r for r in rules if r.get("equipment_class") == equipment_class]

    items = [AlarmRuleItem.model_validate(r) for r in rules]
    return AlarmRulesResult(
        total=len(items),
        rules=items,
        message=f"Found {len(items)} alarm rule(s).",
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=False),
)
def acknowledge_alarm(
    alert_id: str,
    notes: Optional[str] = None,
) -> Union[AlarmMutationResult, ErrorResult]:
    """Mark an alarm as acknowledged."""
    docs = _find({"alert_id": alert_id}, limit=1)
    if not docs:
        return ErrorResult(error=f"No alarm found with alert_id={alert_id!r}")

    doc = docs[0]
    doc["state"] = "acknowledged"
    if notes:
        doc["ack_notes"] = notes
    db().save(doc)

    return AlarmMutationResult(
        alert_id=alert_id,
        state="acknowledged",
        message=f"Alarm {alert_id} acknowledged.",
    )


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True),
)
def get_asset_alarm_summary(
    equipment_id: str,
) -> Union[AssetAlarmSummaryResult, ErrorResult]:
    """Get aggregated alarm statistics for an asset."""
    docs = _find({"equipment_id": equipment_id}, limit=500)
    alarms = [_to_alarm_item(d) for d in docs]
    active = [a for a in alarms if a.state in ("active", "acknowledged")]

    severity_counts: Counter = Counter()
    rule_counts: Counter = Counter()
    for a in alarms:
        if a.severity is not None:
            severity_counts[str(a.severity)] += 1
        if a.rule_id:
            rule_counts[a.rule_id] += 1

    top_rules = [
        {"rule_id": rid, "count": cnt}
        for rid, cnt in rule_counts.most_common(5)
    ]

    return AssetAlarmSummaryResult(
        equipment_id=equipment_id,
        total_alarms=len(alarms),
        active_alarms=len(active),
        severity_breakdown=dict(severity_counts),
        top_rules=top_rules,
        message=f"{len(alarms)} total alarm(s), {len(active)} active.",
    )


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
