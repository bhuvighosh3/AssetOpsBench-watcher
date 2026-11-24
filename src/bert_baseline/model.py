"""ModernBERT encoder + one standard linear classification head per question."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from bert_baseline import HEADS


class PlainBertClassifier(nn.Module):
    """Shared encoder, [CLS] pooling, dropout + Linear per head.

    Unlike Laya there is no question/option text in the input and each head
    has a fixed label set.  Each head carries a temperature (a buffer, fitted
    after training on the validation set; 1.0 means uncalibrated).
    """

    def __init__(
        self,
        vocab: dict[str, list[str]],
        base_model: str = "answerdotai/ModernBERT-large",
        dropout: float = 0.1,
        pretrained_weights: bool = True,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        self.base_model = base_model
        self._tokenizer_path = base_model
        if pretrained_weights:
            self.encoder = AutoModel.from_pretrained(base_model)
        else:  # weights come from a checkpoint right after; skip the download
            from transformers import AutoConfig

            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(base_model))
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({h: nn.Linear(hidden, len(vocab[h])) for h in HEADS})
        self.register_buffer("temperatures", torch.ones(len(HEADS)))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """Raw (un-tempered) logits per head."""
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(out.last_hidden_state[:, 0, :])
        return {h: self.heads[h](cls) for h in HEADS}

    def temperature(self, head: str) -> torch.Tensor:
        return self.temperatures[HEADS.index(head)].clamp(min=0.05)

    def get_tokenizer(self):
        return AutoTokenizer.from_pretrained(self._tokenizer_path)

    # -- persistence ---------------------------------------------------------

    def save_pretrained(self, path: str | Path, extra: dict | None = None) -> None:
        from safetensors.torch import save_file

        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().contiguous().cpu() for k, v in self.state_dict().items()}
        save_file(state, str(p / "model.safetensors"))
        cfg = {
            "base_model": self.base_model,
            "vocab": self.vocab,
            "temperatures": {h: float(self.temperatures[i]) for i, h in enumerate(HEADS)},
            **(extra or {}),
        }
        (p / "config.json").write_text(json.dumps(cfg, indent=2))
        self.get_tokenizer().save_pretrained(str(p))

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str = "cpu") -> "PlainBertClassifier":
        from safetensors.torch import load_file

        p = Path(path)
        cfg = json.loads((p / "config.json").read_text())
        model = cls(vocab=cfg["vocab"], base_model=cfg["base_model"], pretrained_weights=False)
        model.load_state_dict(load_file(str(p / "model.safetensors"), device="cpu"))
        if (p / "tokenizer_config.json").exists():
            model._tokenizer_path = str(p)
        model.config = cfg  # type: ignore[attr-defined]
        return model.to(device)
