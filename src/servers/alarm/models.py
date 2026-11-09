"""Pydantic result models for the Alarm MCP server."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class ErrorResult(BaseModel):
    error: str


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="allow")


class AlarmItem(_Lenient):
    alert_id: str
    equipment_id: str
    site_id: Optional[str] = None
    rule_id: Optional[str] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    severity: Optional[int] = None
    state: Optional[str] = None
    description: Optional[str] = None
    sensor_snapshot: Optional[Dict[str, Any]] = None
    alarm_count_7d: Optional[int] = None
    previous_repair_rate: Optional[float] = None
    related_wo: Optional[str] = None


class AlarmsResult(BaseModel):
    total: int
    alarms: List[AlarmItem]
    message: str


class AlarmResult(BaseModel):
    alarm: AlarmItem
    message: str


class AlarmHistoryResult(BaseModel):
    equipment_id: str
    total: int
    alarms: List[AlarmItem]
    message: str


class AlarmRuleItem(BaseModel):
    rule_id: str
    description: Optional[str] = None
    equipment_class: Optional[str] = None
    sensor: Optional[str] = None
    condition: Optional[str] = None
    threshold: Optional[float] = None
    threshold_unit: Optional[str] = None
    severity: Optional[int] = None


class AlarmRulesResult(BaseModel):
    total: int
    rules: List[AlarmRuleItem]
    message: str


class AlarmMutationResult(BaseModel):
    alert_id: str
    state: str
    message: str


class AssetAlarmSummaryResult(BaseModel):
    equipment_id: str
    total_alarms: int
    active_alarms: int
    severity_breakdown: Dict[str, int]
    top_rules: List[Dict[str, Any]]
    message: str
