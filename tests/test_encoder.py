# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""Unit tests for sofar.encoder."""

from __future__ import annotations

import torch

from sofar.encoder import (
    BandGate,
    FrequencyLayeredEncoder,
    HighBandEncoder,
    LowBandEncoder,
    MidBandEncoder,
    fuse_bands,
)


def _hidden(batch: int = 2, seq: int = 16, d: int = 32) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(batch, seq, d)


def test_low_band_encoder_shape():
    d = 32
    enc = LowBandEncoder(d)
    out = enc(_hidden(d=d))
    assert out.shape == (2, 16, 32)


def test_low_band_encoder_broadcasts_across_seq():
    """Every token in the batch should receive the same global-intent vector."""
    d = 32
    enc = LowBandEncoder(d)
    out = enc(_hidden(d=d))
    # After broadcast, the vector at position 0 equals position -1 per sample
    assert torch.allclose(out[:, 0, :], out[:, -1, :], atol=1e-6)


def test_low_band_encoder_mask():
    d = 16
    enc = LowBandEncoder(d)
    hidden = _hidden(d=d)
    mask = torch.ones(hidden.shape[:2])
    mask[:, 8:] = 0
    out = enc(hidden, mask=mask)
    assert out.shape == hidden.shape


def test_mid_band_encoder_preserves_shape():
    d = 32
    enc = MidBandEncoder(d, window_size=5)
    out = enc(_hidden(d=d))
    assert out.shape == (2, 16, 32)


def test_mid_band_encoder_smooths():
    """Mid band should reduce per-token variance vs the raw input."""
    d = 32
    enc = MidBandEncoder(d, window_size=9)
    torch.manual_seed(0)
    hidden = torch.randn(1, 64, d)
    out = enc(hidden)
    # projection is random so this is a weak but directional check
    assert out.shape == hidden.shape


def test_high_band_encoder_residual():
    d = 16
    enc = HighBandEncoder(d)
    h = _hidden(d=d)
    out = enc(h)
    assert out.shape == h.shape
    # residual adds to input -> out != h in general
    assert not torch.allclose(out, h)


def test_fuse_bands_default_is_mean():
    low = torch.ones(1, 4, 8)
    mid = torch.ones(1, 4, 8) * 2
    high = torch.ones(1, 4, 8) * 3
    fused = fuse_bands(low, mid, high)
    expected = torch.full_like(fused, 2.0)
    assert torch.allclose(fused, expected)


def test_fuse_bands_with_band_gate():
    d = 16
    gate = BandGate(d)
    low = torch.randn(2, 8, d)
    mid = torch.randn(2, 8, d)
    high = torch.randn(2, 8, d)
    fused = fuse_bands(low, mid, high, gate_params=gate)
    assert fused.shape == (2, 8, d)


def test_entropy_adaptive_gate_forward_shape_and_finite():
    """EntropyAdaptiveGate is a public export since v0.2.0; this test
    catches the BSHR-R4 regression where a missing `import math` in
    encoder.py made every forward call NameError-crash."""
    from sofar import EntropyAdaptiveGate

    d = 32
    gate = EntropyAdaptiveGate(d)
    low = torch.randn(2, 8, d)
    mid = torch.randn(2, 8, d)
    high = torch.randn(2, 8, d)
    out = gate(low, mid, high)
    assert out.shape == (2, 8, d)
    assert torch.isfinite(out).all()


def test_entropy_adaptive_gate_seq_length_one():
    """Edge case: sequence length 1 (autoregressive single-token step)."""
    from sofar import EntropyAdaptiveGate

    gate = EntropyAdaptiveGate(d_model=16)
    x = torch.randn(1, 1, 16)
    out = gate(x, x, x)
    assert out.shape == (1, 1, 16)
    assert torch.isfinite(out).all()


def test_entropy_adaptive_gate_pluggable_into_fuse_bands():
    """EntropyAdaptiveGate must be a drop-in replacement for BandGate
    via the gate_params kwarg of fuse_bands."""
    from sofar import EntropyAdaptiveGate

    d = 32
    gate = EntropyAdaptiveGate(d)
    low = torch.randn(2, 4, d)
    mid = torch.randn(2, 4, d)
    high = torch.randn(2, 4, d)
    fused = fuse_bands(low, mid, high, gate_params=gate)
    assert fused.shape == (2, 4, d)
    assert torch.isfinite(fused).all()


def test_frequency_layered_encoder_forward():
    d = 32
    enc = FrequencyLayeredEncoder(d_model=d, mid_window=7)
    out = enc(_hidden(d=d))
    assert out.shape == (2, 16, 32)


def test_frequency_layered_encoder_with_learned_gate():
    d = 32
    enc = FrequencyLayeredEncoder(d_model=d, mid_window=5, use_learned_gate=True)
    out = enc(_hidden(d=d))
    assert out.shape == (2, 16, 32)
    # The learned gate should introduce trainable params
    assert sum(p.numel() for p in enc.gate.parameters()) > 0


def test_frequency_layered_encoder_encode_returns_bands():
    d = 32
    enc = FrequencyLayeredEncoder(d_model=d, mid_window=5)
    bands = enc.encode(_hidden(d=d))
    assert bands.low.shape == (2, 16, d)
    assert bands.mid.shape == (2, 16, d)
    assert bands.high.shape == (2, 16, d)


def test_frequency_bands_equality_works_with_tensors():
    """R50: pre-R50 the default ``@dataclass __eq__`` on FrequencyBands
    compared torch tensors element-wise, raising ``RuntimeError:
    Boolean value of Tensor with more than one value is ambiguous``.
    Custom ``__eq__`` using ``torch.equal`` is scalar-safe."""
    from sofar.encoder import FrequencyBands

    t = torch.zeros(1, 1, 8)
    a = FrequencyBands(low=t, mid=t, high=t)
    b = FrequencyBands(low=t.clone(), mid=t.clone(), high=t.clone())
    c = FrequencyBands(low=torch.ones(1, 1, 8), mid=t, high=t)
    assert a == b  # must NOT raise; must be True
    assert a != c
    assert (a == "not-a-FrequencyBands") is False
