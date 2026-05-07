# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""Shared test fixtures and a minimal fake GPT-2-like model for offline tests."""

from __future__ import annotations

import pytest
import torch
from torch import nn


class Conv1D(nn.Module):
    """Minimal stand-in for HuggingFace's ``Conv1D`` (weight shape ``(in, out)``).

    HuggingFace's real ``Conv1D`` stores its weight in the transpose of
    ``nn.Linear``. The mapper relies on :func:`_weight_as_dmodel_cols` to
    normalise that orientation; this shim lets us exercise the Conv1D branch
    without importing transformers in the unit test path.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))


class FakeGPT2Block(nn.Module):
    """Minimal block that matches the attribute paths AND the weight
    orientation (``Conv1D``-style) SOFAR expects for real GPT-2."""

    def __init__(self, d_model: int = 32, d_mlp: int = 64):
        super().__init__()
        self.attn = nn.Module()
        # GPT-2 uses fused QKV in c_attn; c_proj is the output projection.
        # Real GPT-2 stores these as Conv1D with weight shape (in, out).
        self.attn.c_attn = Conv1D(d_model, 3 * d_model)
        self.attn.c_proj = Conv1D(d_model, d_model)
        self.mlp = nn.Module()
        self.mlp.c_fc = Conv1D(d_model, d_mlp)
        self.mlp.c_proj = Conv1D(d_mlp, d_model)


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
