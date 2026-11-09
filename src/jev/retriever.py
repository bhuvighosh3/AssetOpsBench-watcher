"""Few-shot example retrieval for decision backends.

Searches the training data for solved alarms similar to the current one
and formats them as examples to inject into DecisionRequest.context.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class FewShotRetriever:
    """Retrieves similar solved examples from the training JSONL.

    The training JSONL stores serialized text (``input_text``) rather than
    structured context, so we parse equipment class and rule from the text
    and index by ``question_type:equipment:rule``.
    """

    def __init__(
        self,
        data_path: str = "data/laya_training/train.jsonl",
        max_examples: int = 3,
    ) -> None:
        self._max_examples = max_examples
        self._index: dict[str, list[dict]] = {}
        self._loaded = False
        self._data_path = data_path

    def _load(self) -> None:
        if self._loaded:
            return
        path = Path(self._data_path)
        if not path.exists():
            self._loaded = True
            return
        with open(path) as f:
            for line in f:
                ex = json.loads(line)
                parsed = self._parse_input_text(ex.get("input_text", ""))
                ex["_parsed"] = parsed
                key = self._make_key(ex)
                self._index.setdefault(key, []).append(ex)
        self._loaded = True

    _RE_EQUIPMENT = re.compile(r"\[EQUIPMENT\]\s*(\S+)\s*[—–-]\s*(.+)")
    _RE_ALARM = re.compile(r"\[ALARM\]\s*(.+)")

    @classmethod
    def _parse_input_text(cls, text: str) -> dict[str, str]:
        parsed: dict[str, str] = {}
        m = cls._RE_EQUIPMENT.search(text)
        if m:
            parsed["equipment_class"] = m.group(1).strip()
            parsed["equipment_id"] = m.group(2).strip()
        m = cls._RE_ALARM.search(text)
        if m:
            alarm_str = m.group(1)
            parsed["alarm_line"] = alarm_str.strip()
            rule_m = re.search(r"rule=(\S+?)(?:,|$)", alarm_str)
            if rule_m:
                parsed["rule_id"] = rule_m.group(1)
            sev_m = re.search(r"severity=(\d+)", alarm_str)
            if sev_m:
                parsed["severity"] = sev_m.group(1)
        return parsed

    @staticmethod
    def _make_key(example: dict) -> str:
        qt = example.get("question_type", "")
        p = example.get("_parsed", {})
        eq = p.get("equipment_class", "")
        rule = p.get("rule_id", "")
        return f"{qt}:{eq}:{rule}"

    def retrieve(
        self,
        question_type: str,
        context: dict[str, Any],
    ) -> list[dict[str, str]]:
        """Find up to max_examples solved examples for a question."""
        self._load()

        candidates = self._find_candidates(question_type, context)
        examples = []
        for ex in candidates[: self._max_examples]:
            examples.append({
                "alarm_summary": self._summarize(ex),
                "answer": ex.get("label", ""),
                "confidence": str(round(
                    max(ex.get("probabilities", {}).values(), default=0.5), 2
                )),
            })
        return examples

    def _find_candidates(
        self, question_type: str, context: dict[str, Any]
    ) -> list[dict]:
        eq = context.get("equipment_class", "")
        rule = context.get("alarm", {}).get("rule_id", "")

        exact_key = f"{question_type}:{eq}:{rule}"
        if exact_key in self._index:
            return self._index[exact_key]

        relaxed = []
        prefix = f"{question_type}:{eq}:"
        for key, examples in self._index.items():
            if key.startswith(prefix):
                relaxed.extend(examples)
        if relaxed:
            return relaxed

        prefix2 = f"{question_type}:"
        fallback = []
        for key, examples in self._index.items():
            if key.startswith(prefix2):
                fallback.extend(examples[:2])
                if len(fallback) >= self._max_examples * 2:
                    break
        return fallback

    @staticmethod
    def _summarize(example: dict) -> str:
        p = example.get("_parsed", {})
        eq = p.get("equipment_class", "unknown")
        eq_id = p.get("equipment_id", "unknown")
        rule = p.get("rule_id", "?")
        sev = p.get("severity", "?")
        return f"{eq} {eq_id}, rule={rule}, severity={sev}"


def inject_few_shot(
    context: dict[str, Any],
    examples: list[dict[str, str]],
) -> dict[str, Any]:
    """Return a new context dict with few-shot examples added."""
    if not examples:
        return context
    enriched = dict(context)
    enriched["examples"] = examples
    return enriched
