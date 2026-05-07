# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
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


# ------------------------------------------------------------------
# top_k_directions semantics — locked in to 10/10 (R59, business-logic)
# ------------------------------------------------------------------


def test_direction_mix_is_one_hot_at_init():
    """Pre-v0.4.2 the adapter only consumed ``channel_directions[0]``; v0.4.2
    introduced a learnable ``direction_mix`` that mixes ALL k directions.
    To preserve published benchmark numbers, ``direction_mix`` must
    initialise to a one-hot on direction[0] so an untrained adapter is
    bit-identical to the v0.4.1 implementation."""
    d = 16
    k = 4
    dirs = np.random.randn(k, d).astype(np.float32)
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=4, num_layers=2, layer_idx=0,
    )
    assert isinstance(adapter.direction_mix, torch.nn.Parameter)
    assert adapter.direction_mix.shape == (k,)
    expected = torch.zeros(k)
    expected[0] = 1.0
    assert torch.equal(adapter.direction_mix.data, expected)
    # And the combined direction equals direction[0] (init-equivalence).
    combined = adapter._combined_direction()
    assert torch.allclose(combined, adapter.channel_directions[0])


def test_direction_mix_mutation_changes_combined_direction():
    """Lock in that ``top_k_directions`` is now functionally meaningful:
    redistributing weight to a non-zero index changes the projection
    target. Pre-v0.4.2 this test would have failed - the adapter only
    consumed direction[0] regardless of the mix."""
    d = 16
    k = 4
    dirs = np.eye(k, d, dtype=np.float32)  # k orthonormal directions
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=4, num_layers=2, layer_idx=0,
    )
    initial = adapter._combined_direction().clone()

    with torch.no_grad():
        # Rebalance: half-weight on direction[0], half on direction[2].
        adapter.direction_mix.data = torch.tensor([0.5, 0.0, 0.5, 0.0])
    rebalanced = adapter._combined_direction()
    assert not torch.allclose(initial, rebalanced), (
        "direction_mix mutation must change combined direction; "
        "if not, top_k_directions is still effectively top-1 only"
    )
    # Specifically: rebalanced should be 0.5 * dirs[0] + 0.5 * dirs[2].
    expected = 0.5 * adapter.channel_directions[0] + 0.5 * adapter.channel_directions[2]
    assert torch.allclose(rebalanced, expected)


def test_direction_mix_is_trainable():
    """The mix must be a Parameter (requires_grad=True by default) so it
    appears in optimizer.parameters() during train_adapter."""
    dirs = np.random.randn(4, 16).astype(np.float32)
    adapter = BeamSteeringAdapter(
        d_model=16, channel_directions=dirs,
        rank=4, num_layers=2, layer_idx=0,
    )
    assert adapter.direction_mix.requires_grad


def test_direction_mix_gradient_flows_via_forward():
    """Gradient must flow into ``direction_mix`` during a backward pass
    so training can actually update the mixture."""
    d = 16
    k = 4
    dirs = np.eye(k, d, dtype=np.float32)
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=4, num_layers=2, layer_idx=0,
    )
    # Force beam_gate non-zero so the channel-mixture path contributes.
    with torch.no_grad():
        adapter.beam_gate.fill_(1.0)
    hidden = torch.randn(1, 8, d)
    delta = adapter(hidden)
    delta.sum().backward()
    assert adapter.direction_mix.grad is not None
    assert torch.isfinite(adapter.direction_mix.grad).all()
    assert adapter.direction_mix.grad.abs().sum() > 0, (
        "direction_mix gradient is zero; multi-direction routing is dead"
    )


# ------------------------------------------------------------------
# Fast-path optimisation (R59 — closes C scalability gap)
# ------------------------------------------------------------------


def test_adapter_fast_path_returns_exact_zero_at_init_eval():
    """R59 C-fix: an adapter at LoRA-convention identity (lora_up zero
    + beam_gate zero) MUST short-circuit to a zero delta in eval mode
    without paying the per-layer matmul + envelope + projection cost.
    The output is bit-exact zero, not 'numerically close' - the README
    promises identity at init and the fast path preserves that."""
    d = 16
    k = 4
    dirs = np.random.randn(k, d).astype(np.float32)
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=4, num_layers=2, layer_idx=0,
    )
    adapter.eval()
    # No mutation: lora_up.weight is zero-init, beam_gate is zero-init.
    hidden = torch.randn(2, 8, d)
    delta = adapter(hidden)
    assert torch.equal(delta, torch.zeros_like(delta)), (
        "fast path must return EXACT zero (not float-close) at init"
    )


def test_adapter_fast_path_disabled_after_lora_mutation():
    """Once any LoRA weight or beam_gate becomes non-zero, the fast
    path must DISABLE so a trained adapter actually contributes."""
    d = 16
    k = 4
    dirs = np.eye(k, d, dtype=np.float32)
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=4, num_layers=2, layer_idx=0,
    )
    adapter.eval()
    with torch.no_grad():
        adapter.beam_gate.fill_(0.5)  # break identity
    hidden = torch.randn(2, 8, d)
    delta = adapter(hidden)
    # delta should have NON-zero entries since beam_gate != 0 and
    # channel_directions / hidden produce real alignment.
    assert delta.abs().sum() > 1e-6, (
        "after beam_gate mutation, fast path must NOT short-circuit"
    )


def test_adapter_fast_path_training_mode_always_runs_full_math():
    """Training mode must NEVER short-circuit even if weights are
    zero-init - gradient flow into lora_up + beam_gate depends on the
    full forward computation actually running."""
    d = 16
    k = 4
    dirs = np.eye(k, d, dtype=np.float32)
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=4, num_layers=2, layer_idx=0,
    )
    adapter.train()  # <-- key
    hidden = torch.randn(2, 8, d, requires_grad=False)
    delta = adapter(hidden)
    # Add a downstream loss and backward.
    loss = delta.sum()
    loss.backward()
    # lora_up.weight must accumulate non-zero gradient.
    assert adapter.lora_up.weight.grad is not None
    # The gradient won't be zero because the LoRA path consumes hidden
    # and the chain rule propagates loss through it.
    assert adapter.lora_up.weight.grad.abs().sum() > 0, (
        "training-mode forward must run full math so gradients flow; "
        "if fast path leaks into train mode, lora_up gradient is dead"
    )


def test_eval_combined_direction_cache_roundtrips():
    """The eval-time ``_eval_combined_cache`` must:
    1. Be ``None`` before any ``.eval()`` call (fresh module is in train mode).
    2. Be EAGERLY populated by ``.eval()`` itself (R60 thread-safety fix:
       lazy population would race two concurrent threads).
    3. Be consulted by eval forwards (no recompute).
    4. Be invalidated by ``.train(True)``.
    """
    d = 16
    k = 4
    dirs = np.eye(k, d, dtype=np.float32)
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=4, num_layers=2, layer_idx=0,
    )
    # Fresh adapter starts in train mode; cache is None.
    assert adapter._eval_combined_cache is None

    # Force fast path off so _combined_direction would otherwise run.
    with torch.no_grad():
        adapter.beam_gate.fill_(0.1)

    # .eval() eagerly populates the cache so concurrent forward calls
    # don't race to write the attribute.
    adapter.eval()
    assert adapter._eval_combined_cache is not None
    cached = adapter._eval_combined_cache.clone()

    out1 = adapter(torch.randn(1, 4, d))
    out2 = adapter(torch.randn(1, 4, d))
    assert torch.isfinite(out1).all() and torch.isfinite(out2).all()
    # Cache value is unchanged across eval forwards.
    assert torch.equal(adapter._eval_combined_cache, cached)

    # Switching to train mode invalidates the cache.
    adapter.train()
    assert adapter._eval_combined_cache is None
