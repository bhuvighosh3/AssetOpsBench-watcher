"""Tests for LayaTriageModel forward pass shapes (CPU-only, tiny model)."""

import pytest
import torch

try:
    from laya.model import LayaTriageModel
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

pytestmark = pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed")


@pytest.fixture
def tiny_model():
    """A small model for shape tests — uses the real base but tiny inputs."""
    model = LayaTriageModel(
        base_model="answerdotai/ModernBERT-large",
        max_mc_options=8,
        num_rating_levels=5,
        dropout=0.0,
    )
    model.eval()
    return model


@pytest.mark.slow
def test_encode_shape(tiny_model):
    tok = tiny_model.get_tokenizer()
    enc = tok(["test input"], return_tensors="pt", padding=True, truncation=True, max_length=32)
    cls = tiny_model.encode(enc["input_ids"], enc["attention_mask"])
    assert cls.shape == (1, tiny_model.encoder.config.hidden_size)


@pytest.mark.slow
def test_mc_head_shape(tiny_model):
    hidden = tiny_model.encoder.config.hidden_size
    fake_cls = torch.randn(2, hidden)
    logits = tiny_model.forward_mc(fake_cls)
    assert logits.shape == (2, 8)


@pytest.mark.slow
def test_rating_head_shape(tiny_model):
    hidden = tiny_model.encoder.config.hidden_size
    fake_cls = torch.randn(3, hidden)
    logits = tiny_model.forward_rating(fake_cls)
    assert logits.shape == (3, 5)


@pytest.mark.slow
def test_yn_head_shape(tiny_model):
    hidden = tiny_model.encoder.config.hidden_size
    fake_cls = torch.randn(1, hidden)
    logits = tiny_model.forward_yn(fake_cls)
    assert logits.shape == (1, 2)
