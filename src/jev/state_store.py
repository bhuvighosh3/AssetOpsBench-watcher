"""Persistent decision store for Jev's stateful few-shot learning.

Stores past triage decisions and their outcomes (confirmed/overridden by
the Investigator) so that future requests include relevant experience in
the System One ``state`` field.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DecisionRecord:
    """One past decision and its outcome."""

    __slots__ = (
        "alarm_id", "question_id", "question_type",
        "equipment_class", "rule_id", "severity",
        "chosen", "confidence",
        "was_overridden", "correction",
    )

    def __init__(
        self,
        alarm_id: str,
        question_id: str,
        question_type: str,
        equipment_class: str,
        rule_id: str,
        severity: int,
        chosen: str,
        confidence: float,
        was_overridden: bool = False,
        correction: str | None = None,
    ) -> None:
        self.alarm_id = alarm_id
        self.question_id = question_id
        self.question_type = question_type
        self.equipment_class = equipment_class
        self.rule_id = rule_id
        self.severity = severity
        self.chosen = chosen
        self.confidence = confidence
        self.was_overridden = was_overridden
        self.correction = correction

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "alarm_id": self.alarm_id,
            "question_id": self.question_id,
            "question_type": self.question_type,
            "equipment_class": self.equipment_class,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "chosen": self.chosen,
            "confidence": self.confidence,
        }
        if self.was_overridden:
            d["was_overridden"] = True
            d["correction"] = self.correction
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DecisionRecord:
        return cls(
            alarm_id=d["alarm_id"],
            question_id=d["question_id"],
            question_type=d["question_type"],
            equipment_class=d.get("equipment_class", ""),
            rule_id=d.get("rule_id", ""),
            severity=d.get("severity", 0),
            chosen=d["chosen"],
            confidence=d.get("confidence", 0.0),
            was_overridden=d.get("was_overridden", False),
            correction=d.get("correction"),
        )

    def summary_for_state(self) -> dict[str, Any]:
        """Compact representation for the System One state field."""
        s: dict[str, Any] = {
            "alarm": f"{self.equipment_class}, rule={self.rule_id}, severity={self.severity}",
            "answer": self.chosen,
            "confidence": round(self.confidence, 2),
        }
        if self.was_overridden:
            s["was_overridden"] = True
            s["correct_answer"] = self.correction
        else:
            s["was_correct"] = True
        return s


class DecisionStore:
    """Persistent JSON-lines store of past decisions.

    Records are indexed in memory by ``question_type:equipment_class:rule_id``
    for fast retrieval of similar past decisions.
    """

    def __init__(self, path: str = "data/jev_decisions.jsonl") -> None:
        self._path = Path(path)
        self._records: list[DecisionRecord] = []
        self._index: dict[str, list[int]] = {}
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self._path.exists():
            return
        with open(self._path) as f:
            for line in f:
                rec = DecisionRecord.from_dict(json.loads(line))
                self._append_to_index(rec)

    def _append_to_index(self, rec: DecisionRecord) -> None:
        idx = len(self._records)
        self._records.append(rec)
        key = f"{rec.question_type}:{rec.equipment_class}:{rec.rule_id}"
        self._index.setdefault(key, []).append(idx)

    def store(self, record: DecisionRecord) -> None:
        """Append a new decision record and persist to disk."""
        self._load()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "a") as f:
            f.write(json.dumps(record.to_dict()) + "\n")
        self._append_to_index(record)

    def record_override(
        self, alarm_id: str, question_id: str, correction: str
    ) -> None:
        """Mark a past decision as overridden by the Investigator."""
        self._load()
        for rec in reversed(self._records):
            if rec.alarm_id == alarm_id and rec.question_id == question_id:
                rec.was_overridden = True
                rec.correction = correction
                self._rewrite()
                return

    def _rewrite(self) -> None:
        """Rewrite the full store after an in-place update."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w") as f:
            for rec in self._records:
                f.write(json.dumps(rec.to_dict()) + "\n")

    def retrieve(
        self,
        question_type: str,
        equipment_class: str,
        rule_id: str,
        max_results: int = 3,
    ) -> list[DecisionRecord]:
        """Find similar past decisions, preferring exact matches."""
        self._load()

        # Exact: same question type + equipment + rule
        exact_key = f"{question_type}:{equipment_class}:{rule_id}"
        if exact_key in self._index:
            idxs = self._index[exact_key][-max_results:]
            return [self._records[i] for i in idxs]

        # Relax: same question type + equipment
        prefix = f"{question_type}:{equipment_class}:"
        relaxed = []
        for key, idxs in self._index.items():
            if key.startswith(prefix):
                relaxed.extend(idxs[-2:])
        if relaxed:
            relaxed.sort()
            return [self._records[i] for i in relaxed[-max_results:]]

        # Fallback: same question type
        prefix2 = f"{question_type}:"
        fallback = []
        for key, idxs in self._index.items():
            if key.startswith(prefix2):
                fallback.extend(idxs[-1:])
                if len(fallback) >= max_results * 2:
                    break
        fallback.sort()
        return [self._records[i] for i in fallback[-max_results:]]

    @property
    def size(self) -> int:
        self._load()
        return len(self._records)
