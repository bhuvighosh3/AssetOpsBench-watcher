"""Watcher agent runner using typed decision backends (Jev/Laya/Kev).

Unlike LLM-based runners, the Watcher does not subclass :class:`AgentRunner`
(which requires an :class:`LLMBackend`).  It produces the same
:class:`AgentResult` so the evaluation pipeline works unchanged.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone

from jev.base import DecisionBackend
from jev.models import TriageVerdict
from observability import agent_run_span, persist_trajectory

from ..models import AgentResult, Trajectory, ToolCall, TurnRecord
from .context import TriageContext, build_offline_context, fetch_triage_context
from .questions import build_triage_batch


_ALARM_ID_RE = re.compile(r"ALR-\w+-\d+", re.IGNORECASE)


def _extract_alarm_id(question: str) -> str | None:
    m = _ALARM_ID_RE.search(question)
    return m.group(0) if m else None


async def _fetch_alarm_doc(
    alarm_id: str,
    couch_url: str,
    couch_user: str,
    couch_password: str,
) -> dict | None:
    import couchdb3

    server = couchdb3.Server(couch_url, user=couch_user, password=couch_password)
    try:
        alert_db = server["alert"]
        res = alert_db.find({"alert_id": alarm_id}, limit=1)
        docs = res.get("docs", []) if isinstance(res, dict) else []
        return docs[0] if docs else None
    except Exception:
        return None


def _verdict_to_answer(alarm_id: str, verdict: TriageVerdict) -> dict:
    """Convert a TriageVerdict into the JSON answer dict."""
    answer: dict = {"alarm_id": alarm_id}
    confidence: dict = {}

    for r in verdict.results:
        qid = r.question_id
        suffix = qid.split("_", 2)[-1] if "_" in qid else qid

        if suffix == "action":
            answer["action"] = r.chosen
            confidence["action"] = max(r.probabilities.values()) if r.probabilities else 0.0
        elif suffix == "failure_mode":
            answer["failure_mode"] = r.chosen
            confidence["failure_mode"] = max(r.probabilities.values()) if r.probabilities else 0.0
        elif suffix == "failure_code":
            answer["failure_code"] = r.chosen
            confidence["failure_code"] = max(r.probabilities.values()) if r.probabilities else 0.0
        elif suffix == "urgency":
            try:
                answer["urgency"] = int(r.chosen)
            except ValueError:
                answer["urgency"] = r.chosen
            confidence["urgency"] = max(r.probabilities.values()) if r.probabilities else 0.0
        elif suffix == "covered_by_wo":
            answer["covered_by_wo"] = r.chosen.lower() in ("yes", "true", "1")
        elif suffix == "same_root_cause":
            answer["same_root_cause"] = {
                "yes": r.chosen.lower() in ("yes", "true", "1"),
                "related_alarm": None,
            }

    answer["confidence"] = confidence
    return answer


class WatcherAgentRunner:
    """Watcher agent: typed decision model for alarm triage."""

    def __init__(
        self,
        decision_backend: DecisionBackend,
        couch_url: str | None = None,
        couch_user: str | None = None,
        couch_password: str | None = None,
    ) -> None:
        self._backend = decision_backend
        self._couch_url = couch_url or os.environ.get("COUCHDB_URL", "http://localhost:5984")
        self._couch_user = couch_user or os.environ.get("COUCHDB_USERNAME", "admin")
        self._couch_password = couch_password or os.environ.get("COUCHDB_PASSWORD", "password")

    async def run(self, question: str) -> AgentResult:
        """Triage an alarm and return a structured verdict."""
        with agent_run_span(
            "watcher-agent",
            model=self._backend.provider_name,
            question=question,
        ) as span:
            started = datetime.now(timezone.utc).isoformat()
            t0 = time.perf_counter()

            alarm_id = _extract_alarm_id(question)
            if not alarm_id:
                return AgentResult(
                    question=question,
                    answer=json.dumps({"error": "No alarm ID found in question"}),
                    trajectory=Trajectory(started_at=started),
                )

            alarm = await _fetch_alarm_doc(
                alarm_id, self._couch_url, self._couch_user, self._couch_password
            )
            if not alarm:
                return AgentResult(
                    question=question,
                    answer=json.dumps({"error": f"Alarm {alarm_id} not found"}),
                    trajectory=Trajectory(started_at=started),
                )

            ctx = await fetch_triage_context(
                alarm, self._couch_url, self._couch_user, self._couch_password
            )

            batch = build_triage_batch(alarm, ctx)

            decide_t0 = time.perf_counter()
            results = await self._backend.decide_batch(batch.requests)
            decide_ms = (time.perf_counter() - decide_t0) * 1000

            verdict = TriageVerdict(alarm_id=alarm_id, results=results)
            answer_dict = _verdict_to_answer(alarm_id, verdict)
            answer_json = json.dumps(answer_dict, ensure_ascii=False, indent=2)

            total_ms = (time.perf_counter() - t0) * 1000

            tool_calls = [
                ToolCall(
                    name="jev.decide_batch",
                    input={"alarm_id": alarm_id, "num_questions": len(batch.requests)},
                    output={"num_results": len(results), "latency_ms": decide_ms},
                    duration_ms=decide_ms,
                )
            ]

            trajectory = Trajectory(
                started_at=started,
                turns=[
                    TurnRecord(
                        index=0,
                        text=answer_json,
                        tool_calls=tool_calls,
                        input_tokens=0,
                        output_tokens=0,
                        duration_ms=total_ms,
                    )
                ],
            )

            span.set_attribute("agent.answer.length", len(answer_json))
            span.set_attribute("agent.duration_ms", total_ms)
            span.set_attribute("agent.decide_time_ms", decide_ms)
            span.set_attribute("agent.tool_calls", 1)

            persist_trajectory(
                runner_name="watcher-agent",
                model=self._backend.provider_name,
                question=question,
                answer=answer_json,
                trajectory=trajectory,
            )

            return AgentResult(
                question=question,
                answer=answer_json,
                trajectory=trajectory,
            )
