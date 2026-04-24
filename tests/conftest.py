# CONFIDENTIAL - PATENT PENDING
"""Shared test fixtures and a minimal fake GPT-2-like model for offline tests."""

from __future__ import annotations

import pytest
import torch
from torch import nn


class FakeGPT2Block(nn.Module):
    """Minimal block that matches the attribute paths SOFAR expects for GPT-2."""

    def __init__(self, d_model: int = 32, d_mlp: int = 64):
        super().__init__()
        self.attn = nn.Module()
        # GPT-2 uses fused QKV in c_attn; c_proj is the output projection
        self.attn.c_attn = nn.Linear(d_model, 3 * d_model, bias=False)
        self.attn.c_proj = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Module()
        self.mlp.c_fc = nn.Linear(d_model, d_mlp, bias=False)
        self.mlp.c_proj = nn.Linear(d_mlp, d_model, bias=False)


class FakeGPT2Config:
    _name_or_path = "fake/gpt2-mini"
    n_embd = 32
    model_type = "gpt2"
    hidden_size = 32


class FakeGPT2Model(nn.Module):
    """Tiny GPT-2-shaped model sufficient to exercise the mapper pipeline."""

    def __init__(
        self, num_layers: int = 3, d_model: int = 32, d_mlp: int = 64
    ):
        super().__init__()
        self.config = FakeGPT2Config()
        self.config.hidden_size = d_model
        self.config.n_embd = d_model
        self.transformer = nn.Module()
        self.transformer.h = nn.ModuleList(
            [FakeGPT2Block(d_model, d_mlp) for _ in range(num_layers)]
        )


@pytest.fixture
def fake_gpt2() -> FakeGPT2Model:
    torch.manual_seed(0)
    return FakeGPT2Model()
