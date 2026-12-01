#!/usr/bin/env python3
"""Evaluate Kev using the Strands v2 benchmark."""

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.alarm_loader import load_triage_dataset
from evaluation.triage_common import (
    WEIGHTS,
    build_questions,
    build_state,
    score_result,
)
from jev.kev_backend import KevDecisionBackend
from jev.models import DecisionRequest

_DATASET = load_triage_dataset(legacy_only=True)
ALARMS = _DATASET["alarms"]
GROUND_TRUTHS = _DATASET["ground_truths"]

VARIANTS = [
    "kev-v2-zeroshot",
    "kev-v2-fewshot",
    "kev-v2-fewshot-only",
]


class KevEvalBackend(KevDecisionBackend):
    """Use the exact Strands benchmark prompts."""

    def _build_state(self, request):
        return request.context["benchmark_state"]

    def _build_question(self, request):
        return request.context["benchmark_questions"][
            request.question_id
        ]


def make_requests(alarm_id, alarm, variant):
    state = build_state(
        alarm_id,
        alarm,
        variant.replace("kev-", "strands-", 1),
        _DATASET,
    )

    questions = build_questions(alarm_id, alarm, _DATASET)

    context = {
        "benchmark_state": state,
        "benchmark_questions": questions,
    }

    types = {
        "choice": "multiple_choice",
        "score": "rating",
        "noul": "yes_no",
    }

    requests = []

    for qid, question in questions.items():
        requests.append(
            DecisionRequest(
                question_id=qid,
                question_text=question["instructions"],
                question_type=types[question["type"]],
                context=context,
            )
        )

    return requests


def summarize(results, variant):
    rows = list(results.values())
    n = len(rows)

    return {
        "variant": variant,
        "model": "Kev-0.8B v1.0",
        "n_alarms": n,
        "avg_weighted_score": round(
            sum(r["scoring"]["weighted_score"]
                for r in rows) / n, 4
        ),
        "action_accuracy": (
            f"{sum(r['predicted']['action'] == r['ground_truth']['action'] for r in rows)}/{n}"
        ),
        "avg_latency_s": round(
            sum(r["latency_s"] for r in rows) / n, 3
        ),
        "per_field_avg": {
            field: round(
                sum(
                    r["scoring"]["fields"][field]["score"]
                    for r in rows
                ) / n, 4
            )
            for field in WEIGHTS
        },
        "noul_threshold": 0.30,
    }


async def evaluate(backend, variant):
    print(f"\n{'=' * 60}")
    print(f"EVALUATING: {variant}")
    print("=" * 60)

    results = {}

    for alarm_id, alarm in ALARMS.items():
        requests = make_requests(alarm_id, alarm, variant)

        start = time.perf_counter()
        responses = await backend.decide_batch(requests)
        latency = time.perf_counter() - start

        predicted = {}
        probabilities = {}

        for req, res in zip(requests, responses):
            qid = req.question_id
            probabilities[qid] = res.probabilities

            if req.question_type == "yes_no":
                predicted[qid] = (
                    res.probabilities["yes"] >= 0.30
                )
            elif req.question_type == "rating":
                predicted[qid] = int(str(res.chosen).split()[0])
            else:
                predicted[qid] = res.chosen

        gt = GROUND_TRUTHS[alarm_id]
        scoring = score_result(predicted, gt)

        # Calculate the default Kev threshold separately.
        predicted_050 = predicted.copy()

        for qid in ("covered_by_wo", "same_root_cause"):
            predicted_050[qid] = (
                probabilities[qid]["yes"] >= 0.50
            )

        results[alarm_id] = {
            "predicted": predicted,
            "probabilities": probabilities,
            "ground_truth": gt,
            "scoring": scoring,
            "predicted_threshold_050": predicted_050,
            "scoring_threshold_050": score_result(
                predicted_050, gt
            ),
            "latency_s": round(latency, 3),
        }

        match = "Y" if predicted["action"] == gt["action"] else "N"

        print(
            f"{alarm_id}: {latency:.2f}s | "
            f"action={predicted['action']} | "
            f"gt={gt['action']} [{match}] | "
            f"score={scoring['weighted_score']:.4f}",
            flush=True,
        )

    summary = summarize(results, variant)

    summary["avg_score_threshold_050"] = round(
        sum(
            r["scoring_threshold_050"]["weighted_score"]
            for r in results.values()
        ) / len(results), 4
    )

    print(json.dumps(summary, indent=2))

    return {"summary": summary, "results": results}


async def main():
    backend = KevEvalBackend(timeout_ms=300000)

    output = {}
    out_path = ROOT / "results/kev_eval_results.json"
    out_path.parent.mkdir(exist_ok=True)

    variants = sys.argv[1:] or VARIANTS[:1]

    try:
        for variant in variants:
            if variant not in VARIANTS:
                raise ValueError(f"Unknown variant: {variant}")

            output[variant] = await evaluate(backend, variant)

            out_path.write_text(
                json.dumps(output, indent=2, default=str)
            )

            print(f"\nResults saved to {out_path}")

    finally:
        await backend.close()


if __name__ == "__main__":
    asyncio.run(main())
