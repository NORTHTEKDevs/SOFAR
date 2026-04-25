# CONFIDENTIAL - PATENT PENDING
"""Smoke tests for sofar.attention."""

from __future__ import annotations

import numpy as np
import torch

from sofar.attention import (
    BeamMode,
    BeamSteeringAdapter,
    patch,
    select_beam_mode,
)
from sofar.mapper import map_channels


def test_beam_mode_enum_values():
    assert {m.value for m in BeamMode} == {"focus", "sweep", "track"}


def test_select_beam_mode_alignment_or_depth():
    """The v0.2.0 selector is alignment-driven with a depth fallback.

    With orthogonal random tensors (low alignment), the policy falls through
    to a depth schedule with a 0.65 transition: early/middle = SWEEP, late =
    FOCUS. To force the high-alignment branch, we explicitly construct
    aligned hidden states.
    """
    torch.manual_seed(0)
    direction = torch.randn(8)
    # Random hidden -> low alignment with `direction` -> depth-fallback path.
    random_hidden = torch.randn(1, 4, 8)
    early = select_beam_mode(random_hidden, direction, layer_idx=0, num_layers=10)
    late = select_beam_mode(random_hidden, direction, layer_idx=9, num_layers=10)
    assert early == BeamMode.SWEEP, f"early random = {early}"
    assert late == BeamMode.FOCUS, f"late random = {late}"

    # Construct hidden that's strongly aligned with `direction`.
    aligned = direction.unsqueeze(0).unsqueeze(0).expand(1, 4, 8).clone()
    chosen = select_beam_mode(aligned, direction, layer_idx=5, num_layers=10)
    assert chosen == BeamMode.TRACK, f"high alignment = {chosen}"


def test_adapter_forward_shape_and_zero_init():
    d = 16
    dirs = np.random.randn(4, d).astype(np.float32)
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=4, num_layers=2, layer_idx=0,
    )
    hidden = torch.randn(1, 8, d)
    delta = adapter(hidden)
    assert delta.shape == hidden.shape
    # lora_up weights + beam_gate are zero-initialised, so a fresh adapter
    # produces an exact zero delta (LoRA-convention identity-at-init).
    assert torch.allclose(delta, torch.zeros_like(delta), atol=1e-6)


def test_adapter_respects_explicit_mode():
    d = 16
    dirs = np.random.randn(4, d).astype(np.float32)
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=4, num_layers=2, layer_idx=0,
    )
    # Force beam_gate away from zero so the three modes produce distinct
    # deltas (at init, all three modes correctly produce zero).
    with torch.no_grad():
        adapter.beam_gate.fill_(1.0)
    hidden = torch.randn(1, 8, d)
    d_focus = adapter(hidden, mode=BeamMode.FOCUS)
    d_sweep = adapter(hidden, mode=BeamMode.SWEEP)
    d_track = adapter(hidden, mode=BeamMode.TRACK)
    assert d_focus.shape == d_sweep.shape == d_track.shape == hidden.shape
    # Different modes should produce different envelopes -> different deltas
    assert not torch.allclose(d_focus, d_sweep)
    assert not torch.allclose(d_sweep, d_track)


def test_patch_attaches_adapters(fake_gpt2):
    cm = map_channels(fake_gpt2, top_k=8)
    patched = patch(fake_gpt2, cm, rank=4, top_k_directions=4)
    assert len(patched.sofar_adapters) == cm.num_layers
    # Each adapter carries its layer's channel directions
    for i, adapter in enumerate(patched.sofar_adapters):
        assert adapter.layer_idx == i
        assert adapter.channel_directions.shape == (4, cm.d_model)
