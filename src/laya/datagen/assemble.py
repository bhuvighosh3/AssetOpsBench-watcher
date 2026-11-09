"""Assemble synthetic data into train/val/test JSONL splits."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from laya.tokenization import serialize_request

from .labeler import label_alarm
from .synthetic_alarms import generate_synthetic_alarms


def assemble_dataset(
    output_dir: str = "data/laya_training",
    n_synthetic: int = 5000,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, int]:
    """Generate and split training data into JSONL files.

    Returns a dict with counts per split.
    """
    rng = random.Random(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    alarms = generate_synthetic_alarms(n=n_synthetic, seed=seed)

    examples: list[dict] = []
    for alarm, ctx in alarms:
        pairs = label_alarm(alarm, ctx)
        for req, result in pairs:
            option_labels = [o.label for o in req.options] if req.options else []
            if req.question_type == "rating":
                option_labels = [str(i) for i in range(req.rating_min or 1, (req.rating_max or 5) + 1)]
            elif req.question_type == "yes_no":
                option_labels = ["yes", "no"]

            label_index = option_labels.index(result.chosen) if result.chosen in option_labels else 0

            examples.append({
                "input_text": serialize_request(req),
                "question_id": req.question_id,
                "question_type": req.question_type,
                "label": result.chosen,
                "label_index": label_index,
                "num_options": len(option_labels),
                "option_labels": option_labels,
                "probabilities": result.probabilities,
            })

    rng.shuffle(examples)

    n_total = len(examples)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    splits = {
        "train": examples[:n_train],
        "val": examples[n_train : n_train + n_val],
        "test": examples[n_train + n_val :],
    }

    counts: dict[str, int] = {}
    for name, data in splits.items():
        path = out / f"{name}.jsonl"
        with open(path, "w") as f:
            for row in data:
                f.write(json.dumps(row) + "\n")
        counts[name] = len(data)

    return counts
