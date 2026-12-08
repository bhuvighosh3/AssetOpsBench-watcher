"""The team's triage benchmark (45 alarms by default), for our eval scripts.

Thin wrapper over the team's shared modules so every backend here (plain
BERT, OpenAI chat, OpenAI Decisions, Strands via ``decision_eval``) is scored
on exactly the same alarms, prompts, questions and scoring as
``strands_eval.py``, ``laya_eval.py`` and ``qwen_eval.py``:

* ``evaluation.alarm_loader.load_triage_dataset`` — alarms, ground truths,
  failure modes, few-shot pool and the leak-free test split (``split.json``)
* ``evaluation.triage_common`` — ``build_state``, ``build_questions``,
  ``score_result``, ``WEIGHTS``

``load()`` gives the 45-alarm test set (same as ``strands_eval.py --all``);
``load(legacy=True)`` gives the original 8 alarms.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

from evaluation import triage_common
from evaluation.alarm_loader import load_triage_dataset

# Variant names follow strands_eval.py ("strands-v2-<suffix>").
VARIANT_SUFFIXES = ["zeroshot", "fewshot", "fewshot-only", "contrastive"]


def load(legacy: bool = False) -> SimpleNamespace:
    """Benchmark namespace: ALARMS, GROUND_TRUTHS, WEIGHTS, FAILURE_MODES,
    build_state, build_questions, score_result, plus the raw dataset.

    ``ALL_ALARMS`` also holds alarms outside the test split, so related-alarm
    lookups (e.g. for BERT's structured context) always resolve.
    """
    dataset = load_triage_dataset(legacy_only=legacy)
    all_alarms = load_triage_dataset(split="all")["alarms"]
    return SimpleNamespace(
        ALARMS=dataset["alarms"],
        GROUND_TRUTHS=dataset["ground_truths"],
        ALL_ALARMS=all_alarms,
        FAILURE_MODES=dataset["failure_modes"],
        WEIGHTS=triage_common.WEIGHTS,
        DATASET=dataset,
        NAME="legacy-8" if legacy else f"{len(dataset['alarms'])}-alarm",
        SUFFIX="" if legacy else f"_{len(dataset['alarms'])}",
        build_state=partial(triage_common.build_state, dataset=dataset),
        build_questions=partial(triage_common.build_questions, dataset=dataset),
        score_result=triage_common.score_result,
    )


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
