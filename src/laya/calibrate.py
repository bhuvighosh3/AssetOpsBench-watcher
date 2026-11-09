"""Post-training temperature scaling for probability calibration."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from laya.model import LayaTriageModel
from laya.train import TriageDataset, _build_options_mask, _collate


def calibrate(
    checkpoint_path: str,
    val_path: str,
    max_seq_len: int = 512,
    batch_size: int = 32,
) -> dict[str, float]:
    """Optimize per-head temperature on the validation set.

    Overwrites calibration.json in the checkpoint directory.
    """
    import os
    device_env = os.environ.get("LAYA_DEVICE", "auto")
    if device_env == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_env)

    model = LayaTriageModel.from_pretrained(checkpoint_path, device=str(device))
    model.eval()
    tokenizer = model.get_tokenizer()

    val_ds = TriageDataset(val_path, tokenizer, max_seq_len)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)

    # Collect raw logits per head (before temperature)
    model.mc_temperature.data.fill_(1.0)
    model.rating_temperature.data.fill_(1.0)
    model.yn_temperature.data.fill_(1.0)

    head_logits: dict[str, list[torch.Tensor]] = {"mc": [], "rating": [], "yn": []}
    head_labels: dict[str, list[torch.Tensor]] = {"mc": [], "rating": [], "yn": []}

    with torch.no_grad():
        for batch in val_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            opts_mask = _build_options_mask(batch["num_options"], model.max_mc_options, device)

            cls_embeds = model.encode(ids, mask)

            for head, idx_list, fwd in [
                ("mc", [i for i, t in enumerate(batch["question_types"]) if t == "multiple_choice"], "forward_mc"),
                ("rating", [i for i, t in enumerate(batch["question_types"]) if t == "rating"], "forward_rating"),
                ("yn", [i for i, t in enumerate(batch["question_types"]) if t == "yes_no"], "forward_yn"),
            ]:
                if not idx_list:
                    continue
                idx_t = torch.tensor(idx_list, device=device)
                embeds = cls_embeds[idx_t]
                if head == "mc":
                    logits = model.mc_head(embeds)
                elif head == "rating":
                    logits = model.rating_head(embeds)
                else:
                    logits = model.yn_head(embeds)

                labels = batch["label_indices"].to(device)[idx_t]
                head_logits[head].append(logits.cpu())
                head_labels[head].append(labels.cpu())

    temps: dict[str, float] = {}
    for head in ["mc", "rating", "yn"]:
        if not head_logits[head]:
            temps[f"{head}_temperature"] = 1.0
            continue
        all_logits = torch.cat(head_logits[head], dim=0)
        all_labels = torch.cat(head_labels[head], dim=0)
        temps[f"{head}_temperature"] = _optimize_temperature(all_logits, all_labels)

    # Save calibration
    cal_path = Path(checkpoint_path) / "calibration.json"
    cal_path.write_text(json.dumps(temps, indent=2))

    # Update model parameters
    model.mc_temperature.data.fill_(temps["mc_temperature"])
    model.rating_temperature.data.fill_(temps["rating_temperature"])
    model.yn_temperature.data.fill_(temps["yn_temperature"])
    model.save_pretrained(checkpoint_path)

    return temps


def _optimize_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    lr: float = 0.01,
    max_iter: int = 200,
) -> float:
    """Find optimal temperature by minimizing NLL on logits/labels."""
    temp = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.LBFGS([temp], lr=lr, max_iter=max_iter)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        scaled = logits / temp.clamp(min=0.01)
        loss = F.cross_entropy(scaled, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return temp.item()
