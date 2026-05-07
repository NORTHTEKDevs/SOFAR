# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""End-to-end integration tests using real HuggingFace GPT-2 (tiny config).

These tests exercise the full pipeline against a real ``GPT2LMHeadModel`` so
that orientation differences between ``nn.Linear`` and HuggingFace's
``Conv1D`` are caught - the fake-model tests alone are not sufficient.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")

from sofar.attention import patch
from sofar.benchmarks import BenchmarkResults, SuiteResult
from sofar.mapper import ChannelMap, map_channels


@pytest.fixture(scope="module")
def tiny_gpt2():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(
        vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=2,
    )
    model = GPT2LMHeadModel(cfg)
    model.eval()
    return model


def test_real_gpt2_map_channels(tiny_gpt2):
    cm = map_channels(tiny_gpt2, model_name="gpt2-tiny", top_k=8)
    assert cm.architecture == "gpt2"
    assert cm.num_layers == 2
    assert cm.d_model == 32
    assert len(cm.layers) == 2
    for layer in cm.layers:
        assert layer.directions.shape == (8, 32)
        assert layer.scores.max() <= 1.0 + 1e-6
        assert layer.scores.min() >= -1e-6


def test_real_gpt2_patch_and_forward(tiny_gpt2):
    cm = map_channels(tiny_gpt2, top_k=8)
    patched = patch(tiny_gpt2, cm, rank=4, top_k_directions=4)
    input_ids = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        out = patched(input_ids=input_ids)
    assert out.logits.shape == (1, 16, 64)
    assert torch.isfinite(out.logits).all()


def test_patched_model_identity_at_init(tiny_gpt2):
    """A freshly patched model must produce the same logits as the baseline.

    This is the LoRA-convention guarantee SOFAR promises in the README:
    untrained adapters must not perturb the base model's output.
    """
    input_ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        baseline = tiny_gpt2(input_ids=input_ids).logits.clone()
    cm = map_channels(tiny_gpt2, top_k=8)
    patched = patch(tiny_gpt2, cm, rank=4, top_k_directions=4)
    with torch.no_grad():
        after = patched(input_ids=input_ids).logits
    assert torch.allclose(baseline, after, atol=1e-5), (
        f"max abs diff = {(baseline - after).abs().max().item():.3e}"
    )


def test_patch_hook_handles_kwargs_call(tiny_gpt2):
    """HuggingFace models may call attention via kwargs; hook must not break."""
    cm = map_channels(tiny_gpt2, top_k=4)
    patched = patch(tiny_gpt2, cm, rank=2, top_k_directions=2)
    # Forward uses transformer.h[0].attn(...) positionally, but the hook's
    # with_kwargs=True path is exercised when attention modules elsewhere use
    # kwargs. Stress-test by invoking the attention directly with kwargs.
    attn = patched.transformer.h[0].attn
    hidden = torch.randn(1, 8, 32)
    # Calling positionally first (normal path):
    attn(hidden)
    # And via kwargs (hook's fallback path):
    attn(hidden_states=hidden)


def test_benchmark_results_json_roundtrip(tmp_path: Path):
    r = BenchmarkResults(
        model_name="gpt2-tiny", patched=True,
        context_lengths=[128, 256],
    )
    r.suites["needle"] = SuiteResult(
        suite="needle", model_name="gpt2-tiny", patched=True,
        per_length={128: 0.6, 256: 0.4},
    )
    out = tmp_path / "r.json"
    r.save(out)
    loaded = BenchmarkResults.load(out)
    # integer key lookup must still work after a save+load cycle
    assert loaded.accuracy_at(128, suite="needle") == pytest.approx(0.6)
    assert loaded.accuracy_at(256, suite="needle") == pytest.approx(0.4)
    # and the keys are ints, not strings
    keys = list(loaded.suites["needle"].per_length.keys())
    assert all(isinstance(k, int) for k in keys)


def test_low_band_encoder_all_masked_no_nan():
    from sofar.encoder import LowBandEncoder

    enc = LowBandEncoder(16)
    h = torch.randn(2, 8, 16)
    mask = torch.zeros(2, 8)
    out = enc(h, mask=mask)
    assert torch.isfinite(out).all()
    assert not torch.isnan(out).any()


def test_beam_adapter_identity_at_init():
    from sofar.attention import BeamSteeringAdapter

    dirs = np.random.RandomState(0).randn(4, 16).astype(np.float32)
    adapter = BeamSteeringAdapter(
        d_model=16, channel_directions=dirs, rank=4,
        num_layers=2, layer_idx=0,
    )
    h = torch.randn(1, 8, 16)
    delta = adapter(h)
    # zero-init on lora_up + beam_gate means the delta must be exactly zero
    assert torch.allclose(delta, torch.zeros_like(delta), atol=1e-6), (
        f"max abs = {delta.abs().max().item():.3e}"
    )


def test_llama_shape_extraction_via_generic_adapter():
    """Reproduce a Llama-like block with Linear projections and a square
    ``o_proj``. This catches the subtle bug where the writing projection
    (d_model->d_model) had ambiguous axis alignment under the old heuristic.
    """
    from sofar.mapper import _extract_residual_projections, _w_read, _w_write

    d_model, d_mlp = 16, 32

    class LlamaLikeAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(d_model, d_model, bias=False)
            self.k_proj = torch.nn.Linear(d_model, d_model, bias=False)
            self.v_proj = torch.nn.Linear(d_model, d_model, bias=False)
            self.o_proj = torch.nn.Linear(d_model, d_model, bias=False)

    class LlamaLikeMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(d_model, d_mlp, bias=False)
            self.up_proj = torch.nn.Linear(d_model, d_mlp, bias=False)
            self.down_proj = torch.nn.Linear(d_mlp, d_model, bias=False)

    class LlamaLikeBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = LlamaLikeAttn()
            self.mlp = LlamaLikeMLP()

    block = LlamaLikeBlock()
    # read/write helpers must produce matrices with d_model on columns:
    q = _w_read(block.self_attn.q_proj, d_model)
    o = _w_write(block.self_attn.o_proj, d_model)
    down = _w_write(block.mlp.down_proj, d_model)
    assert q.shape[1] == d_model
    assert o.shape[1] == d_model
    assert down.shape[1] == d_model

    stack = _extract_residual_projections(block, "llama", d_model)
    assert stack.shape[1] == d_model  # every residual projection aligns on cols
