"""Strands Decider typed decision backend.

An open-source, self-hosted alternative to TypeSafe Jev.  Strands Decider
is a small decision model that picks between options, rates on a scale, and
answers yes/no — with calibrated probabilities, in milliseconds.

The user runs ``strands-decider serve <model> --port 8000`` and this backend
calls it over HTTP at ``/v1/systemone``.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from .base import DecisionBackend
from .models import DecisionRequest, DecisionResult
from .state_store import DecisionRecord, DecisionStore

_NOUL_THRESHOLD = 0.3

_DECISION_RULES = """ALARM TRIAGE DECISION FRAMEWORK

CONTEXT: You are an automated triage system for industrial equipment alarms. Your job is to decide the minimum appropriate response — over-escalating wastes human time, under-escalating risks equipment damage.

ACTION DEFINITIONS:
- ignore: No response needed. Alarm has auto-cleared (state="cleared"), severity is low (1-2), condition is transient (high alarm count + low repair rate), or reading is within normal variance.
- keep_watching: Noted but no immediate action. Already covered by an open work order, related alarm on same equipment already under investigation, alarm is acknowledged and stable, or severity is moderate (2-3) with no new information.
- wake_investigator: Needs AI-driven root cause analysis but not immediate human intervention. Severity >= 3, no existing work order covers it, sensor readings show clear deviation but not safety-critical.
- alert_human: Needs immediate human attention. Severity >= 4, safety-critical parameter exceeded, repair rate > 0.5, or multiple related alarms suggest cascading failure.

ESCALATION PRIORITY: ignore < keep_watching < wake_investigator < alert_human
RULE: Choose the LOWEST action that safely addresses the alarm.

WORK ORDER LOGIC:
- Work order exists for this equipment or related alarm → covered_by_wo = yes
- No work order mentioned → covered_by_wo = no

ROOT CAUSE LOGIC:
- Multiple alarms on same equipment in same time window → likely same root cause
- Alarms on different equipment types → same_root_cause = no"""

_FC_LABELS = {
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

_EQUIPMENT_PROFILES = {
    "chiller": {
        "type": "Centrifugal Water-Cooled Chiller",
        "critical_params": "Condenser water flow, condenser water temperature, evaporator approach, efficiency (kW/ton), percent loaded",
        "normal_ranges": "Flow: 50-80 GPM, Condenser temp: 75-95°F, Efficiency: >0.75, Approach: <5°F",
        "common_failures": "Condenser water-side fouling (flow reduction + temp increase + efficiency drop), refrigerant leak, compressor motor failure, tube scaling",
        "failure_cascade": "Fouling → reduced flow → increased condenser temp → decreased efficiency → potential overheating",
    },
    "pump": {
        "type": "Centrifugal Process Pump",
        "critical_params": "Vibration RMS (mm/s), vibration peak, bearing temperature, flow rate, discharge pressure",
        "normal_ranges": "Vibration RMS: <7.1 mm/s (ISO 10816), Peak: <12 mm/s, Bearing temp: <80°C",
        "common_failures": "Bearing failure (vibration + heat), seal leakage (vibration + fluid), impeller wear (flow + pressure), cavitation, shaft misalignment",
        "failure_cascade": "Misalignment → vibration → bearing wear → seal damage → leakage",
    },
    "hydraulic_pump": {
        "type": "Variable Displacement Hydraulic Pump",
        "critical_params": "Discharge pressure (PS1), system pressure (PS2), volume flow (FS1), return flow (FS2), oil temperature",
        "normal_ranges": "PS1: >100 bar, FS1: >1.5 l/min, PS2: 90-120 bar",
        "common_failures": "Internal leakage (pressure + flow drop), contamination, cavitation, seal degradation, relief valve failure",
        "failure_cascade": "Wear → internal leakage → pressure drop → flow reduction → system underperformance",
    },
}


class StrandsDeciderBackend(DecisionBackend):
    """Calls a self-hosted Strands Decider server for typed decisions.

    Question type mapping::

        multiple_choice  →  choice
        yes_no           →  noul
        rating           →  score

    When ``stateful=True``, past decisions are persisted and injected into
    the ``state`` field, mirroring :class:`jev.client.JevClient`'s behavior.

    Env var: ``STRANDS_BASE_URL`` (default ``http://localhost:8000``).
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout_ms: int = 5000,
        stateful: bool = False,
        store_path: str = "data/strands_decisions.jsonl",
        max_past_decisions: int = 3,
    ) -> None:
        self._base_url = (
            base_url
            or os.environ.get("STRANDS_BASE_URL", "http://localhost:8000")
        ).rstrip("/")
        self._timeout = timeout_ms / 1000.0
        self._client: httpx.AsyncClient | None = None
        self._stateful = stateful
        self._store = DecisionStore(store_path) if stateful else None
        self._max_past = max_past_decisions

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers={"Content-Type": "application/json"},
                timeout=self._timeout,
            )
        return self._client

    # -- State & question building -----------------------------------------

    def _build_state(self, request: DecisionRequest) -> str:
        """Build a detailed text state from the request context.

        Includes equipment profile, sensor readings, related alarms,
        work orders, and decision rules so the pointer head has enough
        signal to triage correctly.
        """
        ctx = request.context
        alarm = ctx.get("alarm", {})
        eq_class = ctx.get("equipment_class", "unknown")
        profile = _EQUIPMENT_PROFILES.get(eq_class, {})

        severity = alarm.get("severity", 0)
        state_val = alarm.get("state", "unknown")
        repair_rate = alarm.get("previous_repair_rate", 0.0)

        parts = [
            "CURRENT ALARM UNDER TRIAGE",
            "========================",
            f"Alarm ID: {alarm.get('alert_id', request.question_id)}",
            f"Equipment: {alarm.get('equipment_id', 'unknown')} ({profile.get('type', eq_class)})",
            f"Equipment class: {eq_class}",
            f"Severity: {severity}/5",
            f"Alarm state: {state_val}",
            f"Description: {alarm.get('description', '')}",
            "",
            "SENSOR READINGS:",
            json.dumps(alarm.get("sensor_snapshot", {}), indent=2),
        ]

        if profile:
            parts += [
                "",
                "EQUIPMENT PROFILE:",
                f"- Type: {profile.get('type', '')}",
                f"- Critical parameters: {profile.get('critical_params', '')}",
                f"- Normal operating ranges: {profile.get('normal_ranges', '')}",
                f"- Common failure modes: {profile.get('common_failures', '')}",
                f"- Typical failure cascade: {profile.get('failure_cascade', '')}",
            ]

        parts += [
            "",
            "ALARM HISTORY:",
            f"- Alarms on this equipment in last 7 days: {alarm.get('alarm_count_7d', 0)}",
            f"- Historical repair rate: {repair_rate} ({repair_rate*100:.0f}% of times this alarm fires, it needs repair)",
        ]

        wos = ctx.get("open_work_orders", [])
        if wos:
            parts += ["", "WORK ORDERS:"]
            for wo in wos:
                parts.append(f"- {wo}")
        else:
            parts += ["", "WORK ORDERS:", "- No open work orders for this equipment"]

        other = ctx.get("other_active_alarms", [])
        if other:
            parts += ["", "RELATED ACTIVE ALARMS ON SAME EQUIPMENT:"]
            for oa in other:
                if isinstance(oa, dict):
                    parts.append(f"- {oa.get('alarm_id', '')}: {oa.get('description', '')} (severity={oa.get('severity', '')}, state={oa.get('state', '')})")
                else:
                    parts.append(f"- {oa}")
        else:
            parts += ["", "RELATED ALARMS:", "- No other active alarms on this equipment"]

        state_text = "\n".join(parts) + "\n\n" + _DECISION_RULES

        if self._stateful and self._store:
            past = self._store.retrieve(
                question_type=request.question_type,
                equipment_class=eq_class,
                rule_id=alarm.get("rule_id", ""),
                max_results=self._max_past,
            )
            if past:
                state_text += "\n\nPAST DECISIONS ON SIMILAR ALARMS:\n"
                for i, r in enumerate(past, 1):
                    state_text += f"{i}. {r.summary_for_state()}\n"

        return state_text

    def _build_question(
        self, request: DecisionRequest
    ) -> dict[str, Any]:
        """Map a DecisionRequest to a Strands question dict.

        Strands v0.3+ uses ``criteria`` — a dict for choice (option→description),
        an array of strings for score, and optional for noul.

        For failure code questions, uses descriptive labels so the pointer
        head has semantic signal (e.g. "FC004 — fluid leak" instead of bare "FC004").
        """
        if request.question_type == "multiple_choice":
            criteria: dict[str, str] = {}
            if request.options:
                for o in request.options:
                    label = o.label
                    desc = _FC_LABELS.get(label, o.description)
                    criteria[label] = desc
            return {
                "type": "choice",
                "instructions": request.question_text,
                "criteria": criteria,
            }
        if request.question_type == "yes_no":
            return {
                "type": "noul",
                "instructions": request.question_text,
            }
        if request.question_type == "rating":
            lo = request.rating_min or 1
            hi = request.rating_max or 5
            criteria_list = [str(i) for i in range(lo, hi + 1)]
            return {
                "type": "score",
                "instructions": request.question_text,
                "criteria": criteria_list,
            }
        raise ValueError(f"unsupported question type: {request.question_type}")

    # -- Response parsing --------------------------------------------------

    @staticmethod
    def _parse_choice(answer: dict[str, Any]) -> tuple[str, dict[str, float]]:
        chosen = answer.get("choice", "")
        probs = answer.get("probabilities", {})
        return chosen, probs

    @staticmethod
    def _parse_noul(answer: dict[str, Any]) -> tuple[str, dict[str, float]]:
        noul_val = answer.get("noul", 0.5)
        chosen = "yes" if noul_val >= _NOUL_THRESHOLD else "no"
        probs = {"yes": round(noul_val, 4), "no": round(1 - noul_val, 4)}
        return chosen, probs

    @staticmethod
    def _parse_score(
        answer: dict[str, Any], request: DecisionRequest
    ) -> tuple[str, dict[str, float]]:
        score_val = answer.get("score", 0.0)
        probs = answer.get("probabilities", {})

        lo = request.rating_min or 1
        hi = request.rating_max or 5
        chosen = str(max(lo, min(hi, round(score_val))))

        if not probs and "probabilities" not in answer:
            probs = {str(i): 0.0 for i in range(lo, hi + 1)}
            if chosen in probs:
                probs[chosen] = 1.0
        return chosen, probs

    def _parse_answer(
        self, answer: dict[str, Any], request: DecisionRequest
    ) -> tuple[str, dict[str, float]]:
        atype = answer.get("type", "")
        if atype == "choice":
            return self._parse_choice(answer)
        if atype == "noul":
            return self._parse_noul(answer)
        if atype == "score":
            return self._parse_score(answer, request)
        raise ValueError(f"unexpected answer type from Strands: {atype}")

    # -- Decision storage (stateful mode) ----------------------------------

    def _store_decision(
        self, request: DecisionRequest, result: DecisionResult
    ) -> None:
        if not self._stateful or not self._store:
            return
        ctx = request.context
        alarm = ctx.get("alarm", {})
        top_prob = (
            max(result.probabilities.values()) if result.probabilities else 0.0
        )
        self._store.store(
            DecisionRecord(
                alarm_id=alarm.get("alert_id", request.question_id),
                question_id=request.question_id,
                question_type=request.question_type,
                equipment_class=ctx.get("equipment_class", ""),
                rule_id=alarm.get("rule_id", ""),
                severity=alarm.get("severity", 0),
                chosen=result.chosen,
                confidence=top_prob,
            )
        )

    def record_override(
        self, alarm_id: str, question_id: str, correction: str
    ) -> None:
        """Record that the Investigator overrode a Watcher decision."""
        if self._store:
            self._store.record_override(alarm_id, question_id, correction)

    # -- DecisionBackend interface -----------------------------------------

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        results = await self.decide_batch([request])
        return results[0]

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        """Send all questions in one /v1/systemone call."""
        client = await self._get_client()

        state = self._build_state(requests[0]) if requests else ""
        questions: dict[str, Any] = {}
        for req in requests:
            questions[req.question_id] = self._build_question(req)

        payload = {"state": state, "questions": questions}

        t0 = time.perf_counter()
        resp = await client.post("/v1/systemone", json=payload)
        total_latency_ms = (time.perf_counter() - t0) * 1000

        resp.raise_for_status()
        body = resp.json()
        answers = body.get("answers", {})

        per_q_latency = total_latency_ms / max(len(requests), 1)
        results = []
        for req in requests:
            answer = answers.get(req.question_id, {})
            chosen, probs = self._parse_answer(answer, req)
            result = DecisionResult(
                question_id=req.question_id,
                chosen=chosen,
                probabilities=probs,
                latency_ms=per_q_latency,
            )
            self._store_decision(req, result)
            results.append(result)
        return results

    @property
    def provider_name(self) -> str:
        if self._stateful:
            return "strands-stateful"
        return "strands"

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
