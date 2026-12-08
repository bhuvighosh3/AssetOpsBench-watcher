"""Fine-tune the plain ModernBERT baseline, then temperature-scale each head.

Standard recipe on purpose (this is the "plain" baseline): hard-label
cross-entropy summed over the six heads, AdamW, linear warmup/decay, best
epoch by validation loss, then post-hoc temperature scaling per head on the
validation set.

    uv run python -m bert_baseline.train                       # ModernBERT-large, laya input
    uv run python -m bert_baseline.train --input-format full
    uv run python -m bert_baseline.train --base-model answerdotai/ModernBERT-base --epochs 2   # quick check
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bert_baseline import HEADS
from bert_baseline.data import label_vocab, read_jsonl, serialize_context, write_splits
from bert_baseline.model import PlainBertClassifier


def _encode_split(rows, vocab, input_format):
    texts = [serialize_context(r["context"], input_format) for r in rows]
    labels = {h: [vocab[h].index(r["labels"][h]) for r in rows] for h in HEADS}
    return texts, labels


class _Batcher:
    """Tokenizes on the fly with dynamic padding."""

    def __init__(self, tokenizer, max_len):
        self.tok = tokenizer
        self.max_len = max_len

    def __call__(self, batch):
        texts = [b[0] for b in batch]
        enc = self.tok(texts, max_length=self.max_len, truncation=True, padding=True, return_tensors="pt")
        labels = {h: torch.tensor([b[1][h] for b in batch], dtype=torch.long) for h in HEADS}
        return enc["input_ids"], enc["attention_mask"], labels


def _as_items(texts, labels):
    return [(t, {h: labels[h][i] for h in HEADS}) for i, t in enumerate(texts)]


def _autocast(amp_dtype):
    """Mixed precision on CUDA when available; a no-op otherwise."""
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=amp_dtype)


def _amp_settings(device):
    if device.type != "cuda":
        return None, None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, None
    return torch.float16, torch.amp.GradScaler("cuda")


@torch.no_grad()
def collect_logits(model, loader, device, amp_dtype):
    model.eval()
    logits = {h: [] for h in HEADS}
    labels = {h: [] for h in HEADS}
    for ids, mask, y in loader:
        ids, mask = ids.to(device), mask.to(device)
        with _autocast(amp_dtype):
            out = model(ids, mask)
        for h in HEADS:
            logits[h].append(out[h].float().cpu())
            labels[h].append(y[h])
    return {h: torch.cat(logits[h]) for h in HEADS}, {h: torch.cat(labels[h]) for h in HEADS}


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Single temperature minimizing NLL on held-out logits."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20.0))


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/bert_baseline")
    ap.add_argument("--n-alarms", type=int, default=5000, help="used only if the data dir is empty")
    ap.add_argument("--input-format", default="laya", choices=["laya", "full"])
    ap.add_argument("--base-model", default="answerdotai/ModernBERT-large",
                    help="same backbone as Laya by default")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5, help="encoder learning rate")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="default: checkpoints/bert_baseline/<input-format>")
    args = ap.parse_args(argv)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, scaler = _amp_settings(device)

    data_dir = Path(args.data_dir)
    if not (data_dir / "train.jsonl").exists():
        print(f"Generating {args.n_alarms} synthetic alarms into {data_dir} ...", flush=True)
        print(write_splits(str(data_dir), args.n_alarms, args.seed), flush=True)

    vocab = label_vocab()
    train_rows = read_jsonl(data_dir / "train.jsonl")
    val_rows = read_jsonl(data_dir / "val.jsonl")

    model = PlainBertClassifier(vocab, base_model=args.base_model).to(device)
    tok = model.get_tokenizer()
    collate = _Batcher(tok, args.max_len)

    train_items = _as_items(*_encode_split(train_rows, vocab, args.input_format))
    val_items = _as_items(*_encode_split(val_rows, vocab, args.input_format))
    train_loader = DataLoader(train_items, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_items, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate)

    head_params = [p for n, p in model.named_parameters() if n.startswith("heads.")]
    enc_params = [p for n, p in model.named_parameters() if not n.startswith("heads.")]
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    total = len(train_loader) * args.epochs
    warm = max(1, int(total * args.warmup_ratio))
    def lr_factor(step: int) -> float:  # linear warmup, then linear decay to 0
        if step < warm:
            return (step + 1) / warm
        return max(0.0, (total - step) / max(1, total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    out_dir = Path(args.out or f"checkpoints/bert_baseline/{args.input_format}")
    best_dir = out_dir / "best"
    best_val = math.inf
    history = []
    print(f"Training plain BERT: {args.base_model}, input={args.input_format}, "
          f"{len(train_items)} train / {len(val_items)} val alarms, device={device}, amp={amp_dtype}",
          flush=True)
    t_start = time.time()

    for epoch in range(args.epochs):
        model.train()
        run_loss, steps = 0.0, 0
        for ids, mask, y in train_loader:
            ids, mask = ids.to(device), mask.to(device)
            with _autocast(amp_dtype):
                out = model(ids, mask)
                loss = sum(F.cross_entropy(out[h].float(), y[h].to(device)) for h in HEADS) / len(HEADS)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            run_loss += loss.item()
            steps += 1

        val_logits, val_labels = collect_logits(model, val_loader, device, amp_dtype)
        val_loss = sum(F.cross_entropy(val_logits[h], val_labels[h]).item() for h in HEADS) / len(HEADS)
        accs = {h: round((val_logits[h].argmax(-1) == val_labels[h]).float().mean().item(), 4) for h in HEADS}
        history.append({"epoch": epoch + 1, "train_loss": round(run_loss / steps, 4),
                        "val_loss": round(val_loss, 4), "val_acc": accs})
        print(f"epoch {epoch + 1}/{args.epochs} train_loss={run_loss / steps:.4f} "
              f"val_loss={val_loss:.4f} val_acc={accs}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            model.save_pretrained(best_dir, extra={"input_format": args.input_format})

    train_time = time.time() - t_start

    # Temperature scaling on the validation set, using the best checkpoint.
    model = PlainBertClassifier.from_pretrained(best_dir, device=str(device))
    val_logits, val_labels = collect_logits(model, val_loader, device, amp_dtype)
    temps, nll_before, nll_after = {}, {}, {}
    for i, h in enumerate(HEADS):
        nll_before[h] = round(F.cross_entropy(val_logits[h], val_labels[h]).item(), 4)
        temps[h] = fit_temperature(val_logits[h], val_labels[h])
        nll_after[h] = round(F.cross_entropy(val_logits[h] / temps[h], val_labels[h]).item(), 4)
        model.temperatures[i] = temps[h]
    model.save_pretrained(best_dir, extra={"input_format": args.input_format})

    meta = {
        "args": vars(args),
        "history": history,
        "best_val_loss": round(best_val, 4),
        "temperatures": {h: round(t, 4) for h, t in temps.items()},
        "val_nll_before_temp": nll_before,
        "val_nll_after_temp": nll_after,
        "train_time_s": round(train_time, 1),
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    (best_dir / "training_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Temperatures: {meta['temperatures']}")
    print(f"Val NLL before/after: {nll_before} -> {nll_after}")
    print(f"Saved best checkpoint to {best_dir} ({train_time:.0f}s)")
    return str(best_dir)


if __name__ == "__main__":
    main()
