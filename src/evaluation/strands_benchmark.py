"""Load the 8-alarm Strands v2 triage benchmark without its GPU engine.

``strands_eval.py`` imports ``strands_decider`` and loads a model at import
time, so it can't be imported directly.  Like ``kev_eval.py``, we pull its
constants and helper functions out of the source with ``ast`` and execute
only those, so every backend (Strands, Kev, OpenAI, plain BERT) is scored on
the same alarms, prompts, ground truths and scoring function.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

_SOURCE = Path(__file__).resolve().parent / "strands_eval.py"

_CONSTANTS = {
    "ALARMS", "GROUND_TRUTHS", "FC_LABELS", "FAILURE_MODES", "ACTIONS",
    "DECISION_RULES", "FEWSHOT_EXAMPLES", "WEIGHTS", "EQUIPMENT_PROFILES",
}
_FUNCTIONS = {"build_state", "build_questions", "score_result"}

# The benchmark's own variant names; other backends map their names onto these.
STRANDS_VARIANTS = ["strands-v2-zeroshot", "strands-v2-fewshot", "strands-v2-fewshot-only"]
VARIANT_SUFFIXES = ["zeroshot", "fewshot", "fewshot-only"]


def load() -> SimpleNamespace:
    tree = ast.parse(_SOURCE.read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in _CONSTANTS for t in node.targets
        ):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in _FUNCTIONS:
            nodes.append(node)
    ns: dict = {
        "json": json,
        # The real classes come from strands_decider; plain dicts are enough here.
        "ChoiceQuestion": dict,
        "NoulQuestion": dict,
        "ScoreQuestion": dict,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_SOURCE), "exec"), ns)
    return SimpleNamespace(**{k: ns[k] for k in _CONSTANTS | _FUNCTIONS})


_TYPES = {"choice": "multiple_choice", "score": "rating", "noul": "yes_no"}


def make_requests(bench: SimpleNamespace, alarm_id: str, alarm: dict,
                  variant: str = "zeroshot", context: dict | None = None):
    """The benchmark's 6 questions for one alarm as Watcher DecisionRequests.

    ``context["benchmark_state"]`` carries the exact Strands state text for
    ``variant`` (LLM backends use it); pass extra keys in ``context`` for
    backends that read structured fields instead (e.g. plain BERT).
    """
    from jev.models import ChoiceOption, DecisionRequest

    ctx = dict(context or {})
    ctx["benchmark_state"] = bench.build_state(alarm_id, alarm, f"strands-v2-{variant}")
    reqs = []
    for qid, q in bench.build_questions(alarm_id, alarm).items():
        qtype = _TYPES[q["type"]]
        kwargs: dict = {}
        if qtype == "multiple_choice":
            kwargs["options"] = [ChoiceOption(label=k, description=v) for k, v in q["criteria"].items()]
        elif qtype == "rating":
            kwargs.update(rating_min=1, rating_max=5)
        reqs.append(DecisionRequest(
            question_id=qid, question_text=q["instructions"], question_type=qtype,
            context=ctx, **kwargs,
        ))
    return reqs


def to_predicted(requests, results, yes_threshold: float) -> dict:
    """DecisionResults -> the dict ``score_result`` expects."""
    pred = {}
    for req, res in zip(requests, results):
        if req.question_type == "yes_no":
            pred[req.question_id] = res.probabilities.get("yes", 0.0) >= yes_threshold
        elif req.question_type == "rating":
            pred[req.question_id] = int(res.chosen)
        else:
            pred[req.question_id] = res.chosen
    return pred


def true_labels(gt: dict) -> dict[str, str]:
    """Ground truth as option labels, for calibration metrics."""
    return {
        "action": gt["action"],
        "failure_mode": gt["failure_mode"],
        "failure_code": gt["failure_code"],
        "urgency": str(gt["urgency"]),
        "covered_by_wo": "yes" if gt["covered_by_wo"] else "no",
        "same_root_cause": "yes" if gt["same_root_cause"] else "no",
    }
