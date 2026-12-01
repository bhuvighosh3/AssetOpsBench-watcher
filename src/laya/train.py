"""Training loop for the Laya multi-task triage model."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from laya.model import LayaTriageModel


class TriageDataset(Dataset):
    """JSONL dataset for Laya training."""

    def __init__(self, path: str, tokenizer: AutoTokenizer, max_len: int = 512) -> None:
        self.examples: list[dict] = []
        with open(path) as f:
            for line in f:
                self.examples.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex["input_text"],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "question_type": ex["question_type"],
            "label_index": ex["label_index"],
            "num_options": ex["num_options"],
            "probabilities": ex["probabilities"],
            "option_labels": ex["option_labels"],
        }


def _collate(batch: list[dict]) -> dict:
    """Custom collate that handles mixed types."""
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "question_types": [b["question_type"] for b in batch],
        "label_indices": torch.tensor([b["label_index"] for b in batch], dtype=torch.long),
        "num_options": [b["num_options"] for b in batch],
        "probabilities": [b["probabilities"] for b in batch],
        "option_labels": [b["option_labels"] for b in batch],
    }


def _build_options_mask(num_options: list[int], max_opts: int, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(len(num_options), max_opts, dtype=torch.bool, device=device)
    for i, n in enumerate(num_options):
        mask[i, :n] = True
    return mask


def _compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict,
    loss_cfg: dict,
    device: torch.device,
) -> torch.Tensor:
    total_loss = torch.tensor(0.0, device=device)

    all_labels = batch["label_indices"]

    mc_idx = outputs["mc_idx"]
    if len(mc_idx) > 0 and "mc_logits" in outputs:
        mc_labels = all_labels[mc_idx.cpu()].to(device)
        mc_loss = F.cross_entropy(outputs["mc_logits"], mc_labels)
        total_loss = total_loss + loss_cfg["mc_weight"] * mc_loss

    rating_idx = outputs["rating_idx"]
    if len(rating_idx) > 0 and "rating_logits" in outputs:
        rating_labels = all_labels[rating_idx.cpu()].to(device)
        rating_loss = F.cross_entropy(outputs["rating_logits"], rating_labels)
        total_loss = total_loss + loss_cfg["rating_weight"] * rating_loss

    yn_idx = outputs["yn_idx"]
    if len(yn_idx) > 0 and "yn_logits" in outputs:
        yn_labels = all_labels[yn_idx.cpu()].to(device)
        yn_loss = F.cross_entropy(outputs["yn_logits"], yn_labels)
        total_loss = total_loss + loss_cfg["yn_weight"] * yn_loss

    if loss_cfg.get("kl_weight", 0) > 0:
        kl = _compute_kl_loss(outputs, batch, device)
        total_loss = total_loss + loss_cfg["kl_weight"] * kl

    return total_loss.clamp(max=100.0)


def _compute_kl_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict,
    device: torch.device,
) -> torch.Tensor:
    """KL divergence between predicted and soft target distributions."""
    kl_total = torch.tensor(0.0, device=device)
    count = 0

    for head_key, idx_key in [("mc_logits", "mc_idx"), ("rating_logits", "rating_idx"), ("yn_logits", "yn_idx")]:
        idx = outputs[idx_key]
        if len(idx) == 0 or head_key not in outputs:
            continue
        logits = outputs[head_key]
        log_probs = F.log_softmax(logits, dim=-1)

        for i, global_i in enumerate(idx.tolist()):
            prob_dict = batch["probabilities"][global_i]
            labels = batch["option_labels"][global_i]
            target = torch.zeros(logits.size(-1), device=device)
            for j, lbl in enumerate(labels):
                if j < target.size(0) and lbl in prob_dict:
                    target[j] = prob_dict[lbl]
            target_sum = target.sum()
            if target_sum > 0:
                target = target / target_sum
                target = target.clamp(min=1e-8)
                kl_total = kl_total + F.kl_div(log_probs[i], target, reduction="sum")
                count += 1

    return kl_total / max(count, 1)


def _evaluate(
    model: LayaTriageModel,
    loader: DataLoader,
    loss_cfg: dict,
    device: torch.device,
    max_mc_options: int,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = {"mc": 0, "rating": 0, "yn": 0}
    total = {"mc": 0, "rating": 0, "yn": 0}

    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            opts_mask = _build_options_mask(batch["num_options"], max_mc_options, device)

            outputs = model(ids, mask, batch["question_types"], opts_mask)
            loss = _compute_loss(outputs, batch, loss_cfg, device)
            total_loss += loss.item()

            for head, idx_key, logits_key in [
                ("mc", "mc_idx", "mc_logits"),
                ("rating", "rating_idx", "rating_logits"),
                ("yn", "yn_idx", "yn_logits"),
            ]:
                idx = outputs[idx_key]
                if len(idx) > 0 and logits_key in outputs:
                    preds = outputs[logits_key].argmax(dim=-1)
                    labels = batch["label_indices"][idx.cpu()].to(device)
                    correct[head] += (preds == labels).sum().item()
                    total[head] += len(idx)

    metrics: dict[str, float] = {"val_loss": total_loss / max(len(loader), 1)}
    for head in ["mc", "rating", "yn"]:
        metrics[f"{head}_accuracy"] = correct[head] / max(total[head], 1)
    metrics["weighted_accuracy"] = (
        0.60 * metrics["mc_accuracy"]
        + 0.15 * metrics["rating_accuracy"]
        + 0.25 * metrics["yn_accuracy"]
    )
    return metrics


def train(config_path: str = "src/laya/config/train_default.yaml", resume_from: str | None = None, start_epoch: int = 0) -> str:
    """Run training and return path to best checkpoint."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    loss_cfg = cfg["loss"]
    out_cfg = cfg["output"]

    device_env = os.environ.get("LAYA_DEVICE", "auto")
    if device_env == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_env)

    if resume_from:
        print(f"Resuming from checkpoint: {resume_from}", flush=True)
        model = LayaTriageModel.from_pretrained(resume_from, device=str(device))
    else:
        model = LayaTriageModel(
            base_model=model_cfg["base_model"],
            max_mc_options=model_cfg["max_mc_options"],
            num_rating_levels=model_cfg["num_rating_levels"],
            dropout=model_cfg["dropout"],
        ).to(device)

    tokenizer = model.get_tokenizer()

    train_ds = TriageDataset(cfg["data"]["train_path"], tokenizer, model_cfg["max_seq_len"])
    val_ds = TriageDataset(cfg["data"]["val_path"], tokenizer, model_cfg["max_seq_len"])

    train_loader = DataLoader(
        train_ds, batch_size=train_cfg["batch_size"], shuffle=True, collate_fn=_collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_cfg["batch_size"], shuffle=False, collate_fn=_collate
    )

    head_params = list(model.mc_head.parameters()) + list(model.rating_head.parameters()) + list(model.yn_head.parameters())
    head_params += [model.mc_temperature, model.rating_temperature, model.yn_temperature]
    encoder_params = list(model.encoder.parameters())

    optimizer = AdamW([
        {"params": head_params, "lr": train_cfg["learning_rate"]},
        {"params": encoder_params, "lr": train_cfg["learning_rate"] * train_cfg["encoder_lr_factor"]},
    ], weight_decay=train_cfg["weight_decay"])

    total_steps = len(train_loader) * train_cfg["epochs"] // train_cfg.get("gradient_accumulation_steps", 1)
    warmup_steps = int(total_steps * train_cfg["warmup_ratio"])

    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" and train_cfg.get("fp16") else None

    freeze_epochs = model_cfg.get("freeze_encoder_epochs", 0)
    if freeze_epochs > 0:
        model.freeze_encoder()

    ckpt_dir = Path(out_cfg["checkpoint_dir"])
    best_dir = ckpt_dir / "best"
    best_val_loss = float("inf")
    accum_steps = train_cfg.get("gradient_accumulation_steps", 1)

    print(
        f"Starting training: {train_cfg['epochs']} epochs, "
        f"{len(train_ds)} train / {len(val_ds)} val examples, "
        f"device={device}, batch_size={train_cfg['batch_size']}",
        flush=True,
    )

    for epoch in range(start_epoch, train_cfg["epochs"]):
        if epoch == freeze_epochs and freeze_epochs > 0:
            model.unfreeze_encoder()

        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            opts_mask = _build_options_mask(batch["num_options"], model_cfg["max_mc_options"], device)

            if scaler:
                with torch.amp.autocast("cuda"):
                    outputs = model(ids, attn, batch["question_types"], opts_mask)
                    loss = _compute_loss(outputs, batch, loss_cfg, device) / accum_steps
                scaler.scale(loss).backward()
                if (step + 1) % accum_steps == 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), train_cfg.get("max_grad_norm", 1.0))
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
            else:
                outputs = model(ids, attn, batch["question_types"], opts_mask)
                loss = _compute_loss(outputs, batch, loss_cfg, device) / accum_steps
                loss.backward()
                if (step + 1) % accum_steps == 0:
                    nn.utils.clip_grad_norm_(model.parameters(), train_cfg.get("max_grad_norm", 1.0))
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()

            epoch_loss += loss.item() * accum_steps

        avg_train_loss = epoch_loss / max(len(train_loader), 1)
        val_metrics = _evaluate(model, val_loader, loss_cfg, device, model_cfg["max_mc_options"])

        print(
            f"Epoch {epoch + 1}/{train_cfg['epochs']}  "
            f"train_loss={avg_train_loss:.4f}  "
            f"val_loss={val_metrics['val_loss']:.4f}  "
            f"mc_acc={val_metrics['mc_accuracy']:.3f}  "
            f"rating_acc={val_metrics['rating_accuracy']:.3f}  "
            f"yn_acc={val_metrics['yn_accuracy']:.3f}  "
            f"weighted_acc={val_metrics['weighted_accuracy']:.3f}",
            flush=True,
        )

        if out_cfg.get("save_best") and val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            model.save_pretrained(str(best_dir))
            metadata = {
                "epoch": epoch + 1,
                "val_loss": val_metrics["val_loss"],
                "val_metrics": val_metrics,
                "train_loss": avg_train_loss,
            }
            (best_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2))

        if out_cfg.get("save_every_n_epochs") and (epoch + 1) % out_cfg["save_every_n_epochs"] == 0:
            epoch_dir = ckpt_dir / f"epoch_{epoch + 1}"
            model.save_pretrained(str(epoch_dir))

    return str(best_dir)
