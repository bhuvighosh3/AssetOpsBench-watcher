"""LayaTriageModel: ModernBERT encoder + 3 classification heads."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class LayaTriageModel(nn.Module):
    """Shared ModernBERT encoder with task-specific heads.

    Heads:
      mc_head     — multiple-choice (padded to max_mc_options)
      rating_head — ordinal regression over num_rating_levels
      yn_head     — binary yes/no
    """

    def __init__(
        self,
        base_model: str = "answerdotai/ModernBERT-large",
        max_mc_options: int = 16,
        num_rating_levels: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model)
        hidden = self.encoder.config.hidden_size

        self.mc_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, max_mc_options),
        )

        self.rating_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_rating_levels),
        )

        self.yn_head = nn.Sequential(
            nn.Linear(hidden, hidden // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 4, 2),
        )

        self.mc_temperature = nn.Parameter(torch.ones(1))
        self.rating_temperature = nn.Parameter(torch.ones(1))
        self.yn_temperature = nn.Parameter(torch.ones(1))

        self.max_mc_options = max_mc_options
        self.num_rating_levels = num_rating_levels
        self._base_model_name = base_model

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return [CLS] embeddings from the encoder."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]

    def forward_mc(
        self,
        cls_embeds: torch.Tensor,
        num_options_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multiple-choice logits, shape (batch, max_mc_options)."""
        logits = self.mc_head(cls_embeds) / self.mc_temperature.clamp(min=0.01)
        if num_options_mask is not None:
            logits = logits.masked_fill(~num_options_mask, float("-inf"))
        return logits

    def forward_rating(self, cls_embeds: torch.Tensor) -> torch.Tensor:
        """Rating logits, shape (batch, num_rating_levels)."""
        return self.rating_head(cls_embeds) / self.rating_temperature.clamp(min=0.01)

    def forward_yn(self, cls_embeds: torch.Tensor) -> torch.Tensor:
        """Yes/no logits, shape (batch, 2)."""
        return self.yn_head(cls_embeds) / self.yn_temperature.clamp(min=0.01)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        question_types: list[str],
        num_options_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full forward pass routing each example to its head.

        Returns a dict with keys 'mc_logits', 'rating_logits', 'yn_logits'
        each shaped (n_of_that_type, num_classes). Also returns index
        tensors 'mc_idx', 'rating_idx', 'yn_idx' for reconstructing order.
        """
        cls_embeds = self.encode(input_ids, attention_mask)

        mc_idx = [i for i, t in enumerate(question_types) if t == "multiple_choice"]
        rating_idx = [i for i, t in enumerate(question_types) if t == "rating"]
        yn_idx = [i for i, t in enumerate(question_types) if t == "yes_no"]

        result: dict[str, torch.Tensor] = {}

        if mc_idx:
            mc_embeds = cls_embeds[mc_idx]
            mc_mask = num_options_mask[mc_idx] if num_options_mask is not None else None
            result["mc_logits"] = self.forward_mc(mc_embeds, mc_mask)
        result["mc_idx"] = torch.tensor(mc_idx, dtype=torch.long, device=cls_embeds.device)

        if rating_idx:
            result["rating_logits"] = self.forward_rating(cls_embeds[rating_idx])
        result["rating_idx"] = torch.tensor(rating_idx, dtype=torch.long, device=cls_embeds.device)

        if yn_idx:
            result["yn_logits"] = self.forward_yn(cls_embeds[yn_idx])
        result["yn_idx"] = torch.tensor(yn_idx, dtype=torch.long, device=cls_embeds.device)

        return result

    def freeze_encoder(self) -> None:
        for param in self.encoder.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self) -> None:
        for param in self.encoder.parameters():
            param.requires_grad = True

    def get_tokenizer(self) -> AutoTokenizer:
        return AutoTokenizer.from_pretrained(self._base_model_name)

    def save_pretrained(self, path: str) -> None:
        """Save model weights and config in HuggingFace-compatible format."""
        import json as _json
        from pathlib import Path as _Path
        from safetensors.torch import save_file

        out = _Path(path)
        out.mkdir(parents=True, exist_ok=True)

        state = self.state_dict()
        save_file(state, str(out / "model.safetensors"))

        config = {
            "base_model": self._base_model_name,
            "max_mc_options": self.max_mc_options,
            "num_rating_levels": self.num_rating_levels,
            "hidden_size": self.encoder.config.hidden_size,
        }
        (out / "config.json").write_text(_json.dumps(config, indent=2))

        calibration = {
            "mc_temperature": self.mc_temperature.item(),
            "rating_temperature": self.rating_temperature.item(),
            "yn_temperature": self.yn_temperature.item(),
        }
        (out / "calibration.json").write_text(_json.dumps(calibration, indent=2))

        tokenizer = self.get_tokenizer()
        tokenizer.save_pretrained(str(out))

    @classmethod
    def from_pretrained(cls, path: str, device: str = "cpu") -> "LayaTriageModel":
        """Load a saved model from a checkpoint directory."""
        import json as _json
        from pathlib import Path as _Path
        from safetensors.torch import load_file

        p = _Path(path)
        config = _json.loads((p / "config.json").read_text())

        model = cls(
            base_model=config["base_model"],
            max_mc_options=config.get("max_mc_options", 16),
            num_rating_levels=config.get("num_rating_levels", 5),
        )

        state = load_file(str(p / "model.safetensors"), device=device)
        model.load_state_dict(state)

        cal_path = p / "calibration.json"
        if cal_path.exists():
            cal = _json.loads(cal_path.read_text())
            model.mc_temperature.data.fill_(cal["mc_temperature"])
            model.rating_temperature.data.fill_(cal["rating_temperature"])
            model.yn_temperature.data.fill_(cal["yn_temperature"])

        return model.to(device)
