"""Export a trained Laya model to ONNX format for production serving."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from laya.model import LayaTriageModel


def export_onnx(
    checkpoint_path: str,
    output_path: str | None = None,
    max_seq_len: int = 512,
    opset_version: int = 17,
) -> str:
    """Export the encoder + heads to a single ONNX model.

    The exported model takes input_ids and attention_mask and produces
    mc_logits, rating_logits, and yn_logits. Head routing by question_type
    is done at the serving layer.
    """
    out = Path(output_path or checkpoint_path) / "model.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)

    model = LayaTriageModel.from_pretrained(checkpoint_path, device="cpu")
    model.eval()
    tokenizer = model.get_tokenizer()

    dummy_input = tokenizer(
        "[QUESTION] test [TYPE] multiple_choice",
        max_length=max_seq_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    class _OnnxWrapper(torch.nn.Module):
        """Wrapper that outputs all three heads for ONNX export."""

        def __init__(self, laya: LayaTriageModel) -> None:
            super().__init__()
            self.laya = laya

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            cls_embeds = self.laya.encode(input_ids, attention_mask)
            mc = self.laya.mc_head(cls_embeds) / self.laya.mc_temperature.clamp(min=0.01)
            rating = self.laya.rating_head(cls_embeds) / self.laya.rating_temperature.clamp(min=0.01)
            yn = self.laya.yn_head(cls_embeds) / self.laya.yn_temperature.clamp(min=0.01)
            return mc, rating, yn

    wrapper = _OnnxWrapper(model)
    wrapper.eval()

    torch.onnx.export(
        wrapper,
        (dummy_input["input_ids"], dummy_input["attention_mask"]),
        str(out),
        input_names=["input_ids", "attention_mask"],
        output_names=["mc_logits", "rating_logits", "yn_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "mc_logits": {0: "batch"},
            "rating_logits": {0: "batch"},
            "yn_logits": {0: "batch"},
        },
        opset_version=opset_version,
    )

    meta = {
        "format": "onnx",
        "opset_version": opset_version,
        "max_seq_len": max_seq_len,
        "mc_options": model.max_mc_options,
        "rating_levels": model.num_rating_levels,
    }
    (out.parent / "onnx_metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"ONNX model exported to {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return str(out)
