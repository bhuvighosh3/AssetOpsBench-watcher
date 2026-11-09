"""Tier 1: Parametric synthetic alarm + context generator."""

from __future__ import annotations

import random
from typing import Any

from agent.watcher_agent.context import TriageContext

from .fmea_knowledge import EQUIPMENT_CLASSES, get_failure_modes, get_sensor_templates
from .rule_to_label_maps import ALARM_RULES, get_rules_for_class

_EQUIPMENT_IDS: dict[str, list[str]] = {
    "pump": ["PUMP1", "PUMP2", "PUMP3", "PUMP4"],
    "chiller": ["Chiller 1", "Chiller 2", "Chiller 6", "Chiller 8"],
    "motor": ["Motor_01", "Motor_02", "Motor_03"],
    "compressor": ["CMP_01", "CMP_02"],
    "hydraulic_pump": ["hyd_1", "hyd_2", "hyd_3"],
}

_SITES = ["MAIN", "NORTH", "SOUTH", "METRO"]

_WO_DESCRIPTIONS = [
    "Investigate anomaly",
    "Scheduled maintenance",
    "Replace bearing",
    "Inspect seal",
    "Check vibration levels",
    "Lubrication service",
    "Motor rewinding",
    "Filter replacement",
    "Valve inspection",
    "Alignment check",
]

_WO_STATUSES = ["WAPPR", "APPR", "INPRG", "WSCH"]

_FAILURE_CODES = [f"FC{i:03d}" for i in range(1, 11)]


def _random_sensor_snapshot(
    equipment_class: str,
    rule: dict,
    rng: random.Random,
    anomaly_factor: float = 1.5,
) -> dict[str, float]:
    templates = get_sensor_templates(equipment_class)
    snapshot: dict[str, float] = {}
    for t in templates:
        val = rng.gauss(t["nominal"], t["std"])
        if t["name"] == rule.get("sensor"):
            if rule.get("threshold_direction") == "above":
                val = t["nominal"] + anomaly_factor * t["std"] * rng.uniform(0.8, 2.5)
            else:
                val = t["nominal"] - anomaly_factor * t["std"] * rng.uniform(0.8, 2.5)
        snapshot[t["name"]] = round(val, 2)
    return snapshot


def _random_work_orders(
    equipment_id: str,
    rng: random.Random,
    n: int = 0,
) -> list[dict[str, Any]]:
    wos = []
    for i in range(n):
        wo: dict[str, Any] = {
            "wonum": str(1000100 + rng.randint(0, 9999)),
            "description": rng.choice(_WO_DESCRIPTIONS),
            "status": rng.choice(_WO_STATUSES),
            "failurecode": rng.choice(_FAILURE_CODES) if rng.random() < 0.4 else None,
            "equipment_id": equipment_id,
        }
        wos.append(wo)
    return wos


def _random_other_alarms(
    equipment_class: str,
    equipment_id: str,
    current_rule_id: str,
    rng: random.Random,
    n: int = 0,
) -> list[dict[str, Any]]:
    rules = get_rules_for_class(equipment_class)
    other_rules = [r for r in rules if r["rule_id"] != current_rule_id]
    alarms = []
    for i in range(min(n, len(other_rules))):
        r = other_rules[i]
        alarms.append({
            "alert_id": f"ALR-SYN-{rng.randint(10000, 99999)}",
            "rule_id": r["rule_id"],
            "description": r["description"],
            "equipment_id": equipment_id if rng.random() < 0.6 else rng.choice(
                _EQUIPMENT_IDS.get(equipment_class, ["UNKNOWN"])
            ),
        })
    return alarms


def generate_synthetic_alarms(
    n: int = 5000,
    equipment_classes: list[str] | None = None,
    seed: int = 42,
) -> list[tuple[dict[str, Any], TriageContext]]:
    """Generate n synthetic (alarm_dict, TriageContext) pairs."""
    rng = random.Random(seed)
    classes = equipment_classes or EQUIPMENT_CLASSES
    results: list[tuple[dict[str, Any], TriageContext]] = []

    for i in range(n):
        eq_class = rng.choice(classes)
        rules = get_rules_for_class(eq_class)
        if not rules:
            continue
        rule = rng.choice(rules)
        eq_id = rng.choice(_EQUIPMENT_IDS.get(eq_class, ["UNKNOWN_01"]))
        severity = rng.randint(1, 5)
        alarm_count_7d = rng.randint(0, 20)
        repair_rate = round(rng.uniform(0.0, 1.0), 2)

        alarm: dict[str, Any] = {
            "alert_id": f"ALR-SYN-{i:05d}",
            "equipment_id": eq_id,
            "equipment_class": eq_class,
            "site_id": rng.choice(_SITES),
            "rule_id": rule["rule_id"],
            "severity": severity,
            "state": "active",
            "description": rule["description"],
            "sensor_snapshot": _random_sensor_snapshot(eq_class, rule, rng),
            "alarm_count_7d": alarm_count_7d,
            "previous_repair_rate": repair_rate,
        }

        n_wos = rng.choices([0, 1, 2, 3], weights=[0.5, 0.3, 0.15, 0.05])[0]
        n_other = rng.choices([0, 1, 2], weights=[0.4, 0.4, 0.2])[0]

        ctx = TriageContext(
            equipment_class=eq_class,
            failure_modes=get_failure_modes(eq_class),
            failure_codes=[{"code": fc, "description": f"Failure code {fc}"} for fc in _FAILURE_CODES],
            open_work_orders=_random_work_orders(eq_id, rng, n_wos),
            other_active_alarms=_random_other_alarms(eq_class, eq_id, rule["rule_id"], rng, n_other),
        )

        results.append((alarm, ctx))

    return results
