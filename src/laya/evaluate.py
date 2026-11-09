"""Evaluation metrics for the Laya model: accuracy, ECE, Brier score."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from laya.model import LayaTriageModel
from laya.train import TriageDataset, _build_options_mask, _collate


def evaluate(
    checkpoint_path: str,
    test_path: str,
    max_seq_len: int = 512,
    batch_size: int = 32,
    ece_bins: int = 10,
) -> dict[str, float]:
    """Evaluate a trained model on the test set."""
    import os
    device_env = os.environ.get("LAYA_DEVICE", "auto")
    if device_env == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_env)

    model = LayaTriageModel.from_pretrained(checkpoint_path, device=str(device))
    model.eval()
    tokenizer = model.get_tokenizer()

    test_ds = TriageDataset(test_path, tokenizer, max_seq_len)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)

    all_preds: dict[str, list] = {"mc": [], "rating": [], "yn": []}
    all_labels: dict[str, list] = {"mc": [], "rating": [], "yn": []}
    all_probs: dict[str, list] = {"mc": [], "rating": [], "yn": []}

    with torch.no_grad():
        for batch in test_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            opts_mask = _build_options_mask(batch["num_options"], model.max_mc_options, device)

            outputs = model(ids, mask, batch["question_types"], opts_mask)

            for head, logits_key, idx_key in [
                ("mc", "mc_logits", "mc_idx"),
                ("rating", "rating_logits", "rating_idx"),
                ("yn", "yn_logits", "yn_idx"),
            ]:
                idx = outputs[idx_key]
                if len(idx) == 0 or logits_key not in outputs:
                    continue
                logits = outputs[logits_key]
                probs = F.softmax(logits, dim=-1)
                preds = logits.argmax(dim=-1)
                labels = batch["label_indices"].to(device)[idx.cpu()]

                all_preds[head].extend(preds.cpu().tolist())
                all_labels[head].extend(labels.cpu().tolist())
                all_probs[head].extend(probs.cpu().tolist())

    metrics: dict[str, float] = {}

    for head in ["mc", "rating", "yn"]:
        preds = all_preds[head]
        labels = all_labels[head]
        probs = all_probs[head]

        if not preds:
            continue

        acc = sum(p == l for p, l in zip(preds, labels)) / len(preds)
        metrics[f"{head}_accuracy"] = round(acc, 4)
        metrics[f"{head}_ece"] = round(_expected_calibration_error(probs, labels, preds, ece_bins), 4)
        metrics[f"{head}_brier"] = round(_brier_score(probs, labels), 4)
        metrics[f"{head}_count"] = len(preds)

    weights = {"mc": 0.60, "rating": 0.15, "yn": 0.25}
    weighted_acc = sum(
        weights[h] * metrics.get(f"{h}_accuracy", 0.0) for h in weights
    )
    metrics["weighted_accuracy"] = round(weighted_acc, 4)

    return metrics


def _expected_calibration_error(
    probs_list: list[list[float]],
    labels: list[int],
    preds: list[int],
    n_bins: int = 10,
) -> float:
    confidences = [max(p) for p in probs_list]
    corrects = [int(pred == label) for pred, label in zip(preds, labels)]

    bin_boundaries = [i / n_bins for i in range(n_bins + 1)]
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = [(c, cr) for c, cr in zip(confidences, corrects) if lo < c <= hi]
        if not in_bin:
            continue
        avg_conf = sum(c for c, _ in in_bin) / len(in_bin)
        avg_acc = sum(cr for _, cr in in_bin) / len(in_bin)
        ece += (len(in_bin) / len(confidences)) * abs(avg_acc - avg_conf)
    return ece


def _brier_score(probs_list: list[list[float]], labels: list[int]) -> float:
    total = 0.0
    for probs, label in zip(probs_list, labels):
        for i, p in enumerate(probs):
            target = 1.0 if i == label else 0.0
            total += (p - target) ** 2
    return total / max(len(labels), 1)
