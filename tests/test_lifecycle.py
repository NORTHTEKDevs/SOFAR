# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""Lifecycle tests: patch/unpatch/re-patch + determinism + grad freeze + CLI validators."""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")

from sofar import patch, unpatch, map_channels
from sofar.cli import _parse_context_lengths, _positive_int, _safe as _cli_safe


@pytest.fixture(scope="module")
def tiny_gpt2():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(
        vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=2,
    )
    return GPT2LMHeadModel(cfg).eval()


def _hook_count(model) -> int:
    """Count SOFAR pre-hooks on every attention module in the model."""
    return sum(
        len(getattr(block.attn, "_forward_pre_hooks", {}))
        for block in model.transformer.h
    )


def test_unpatch_removes_hooks_and_attributes(tiny_gpt2):
    cm = map_channels(tiny_gpt2, top_k=4)
    patched = patch(tiny_gpt2, cm, rank=2)
    assert hasattr(patched, "sofar_adapters")
    assert _hook_count(patched) == cm.num_layers

    unpatch(patched)
    assert not hasattr(patched, "sofar_adapters")
    assert not hasattr(patched, "sofar_hook_handles")
    assert not hasattr(patched, "sofar_channel_map")
    assert _hook_count(patched) == 0


def test_unpatch_is_idempotent_and_safe_on_unpatched_model(tiny_gpt2):
    # Calling unpatch on a never-patched model must not raise
    unpatch(tiny_gpt2)
    # Multiple unpatches are harmless too
    cm = map_channels(tiny_gpt2, top_k=4)
    patched = patch(tiny_gpt2, cm, rank=2)
    unpatch(patched)
    unpatch(patched)
    assert _hook_count(patched) == 0


def test_repeated_patch_does_not_leak_hooks(tiny_gpt2):
    cm = map_channels(tiny_gpt2, top_k=4)
    patch(tiny_gpt2, cm, rank=2)
    patch(tiny_gpt2, cm, rank=2)
    patch(tiny_gpt2, cm, rank=2)
    # one hook per attention block, even after three patch calls
    assert _hook_count(tiny_gpt2) == cm.num_layers


def test_seed_makes_patch_deterministic(tiny_gpt2):
    cm = map_channels(tiny_gpt2, top_k=4)
    patch(tiny_gpt2, cm, rank=4, seed=123)
    w1 = tiny_gpt2.sofar_adapters[0].lora_down.weight.detach().clone()
    patch(tiny_gpt2, cm, rank=4, seed=123)
    w2 = tiny_gpt2.sofar_adapters[0].lora_down.weight.detach().clone()
    assert torch.equal(w1, w2)


def test_patch_restores_caller_rng_state(tiny_gpt2):
    cm = map_channels(tiny_gpt2, top_k=4)
    # Snapshot caller RNG, patch with a specific seed, confirm caller RNG
    # is restored so downstream randomness is unaffected.
    torch.manual_seed(999)
    before = torch.randn(8)
    torch.manual_seed(999)
    patch(tiny_gpt2, cm, rank=4, seed=42)
    after = torch.randn(8)
    assert torch.equal(before, after)


def test_patch_rng_restored_even_on_mid_construction_exception(tiny_gpt2):
    """RNG must be restored via try/finally, not only on the success path.

    Simulates a future regression where adapter construction raises after
    the seed has been mutated. Without try/finally, the caller's RNG would
    silently be left in the patch's local-seed state.
    """
    import sofar.attention as attention_mod

    cm = map_channels(tiny_gpt2, top_k=4)
    real_adapter = attention_mod.BeamSteeringAdapter

    class ExplodingAdapter(real_adapter):
        def __init__(self, *args, **kwargs):
            raise RuntimeError("simulated mid-patch failure")

    torch.manual_seed(777)
    before = torch.randn(8)
    torch.manual_seed(777)

    attention_mod.BeamSteeringAdapter = ExplodingAdapter
    try:
        with pytest.raises(RuntimeError, match="simulated mid-patch failure"):
            patch(tiny_gpt2, cm, rank=4, seed=42)
    finally:
        attention_mod.BeamSteeringAdapter = real_adapter

    after = torch.randn(8)
    assert torch.equal(before, after), (
        "patch() leaked its local seed=42 into caller RNG on exception"
    )


def test_freeze_base_default_freezes_host_trains_adapter(tiny_gpt2):
    cm = map_channels(tiny_gpt2, top_k=4)
    patch(tiny_gpt2, cm, rank=2)
    # host model params should now all be frozen
    base_params = [p for n, p in tiny_gpt2.named_parameters() if "sofar_adapters" not in n]
    assert all(not p.requires_grad for p in base_params)
    # adapter params should remain trainable
    adapter_params = list(tiny_gpt2.sofar_adapters.parameters())
    assert all(p.requires_grad for p in adapter_params)


def test_freeze_base_false_leaves_params_trainable(tiny_gpt2):
    # Reset grads by un-patching first
    unpatch(tiny_gpt2)
    for p in tiny_gpt2.parameters():
        p.requires_grad_(True)
    cm = map_channels(tiny_gpt2, top_k=4)
    patch(tiny_gpt2, cm, rank=2, freeze_base=False)
    assert all(p.requires_grad for p in tiny_gpt2.parameters())


def test_patch_rejects_non_positive_rank(tiny_gpt2):
    cm = map_channels(tiny_gpt2, top_k=4)
    with pytest.raises(ValueError, match="rank must be positive"):
        patch(tiny_gpt2, cm, rank=0)
    with pytest.raises(ValueError, match="rank must be positive"):
        patch(tiny_gpt2, cm, rank=-3)


def test_patch_rejects_non_positive_top_k(tiny_gpt2):
    cm = map_channels(tiny_gpt2, top_k=4)
    with pytest.raises(ValueError, match="top_k_directions must be positive"):
        patch(tiny_gpt2, cm, top_k_directions=0)


def test_map_channels_rejects_non_positive_top_k(tiny_gpt2):
    with pytest.raises(ValueError, match="top_k must be positive"):
        map_channels(tiny_gpt2, top_k=0)
    with pytest.raises(ValueError, match="top_k must be positive"):
        map_channels(tiny_gpt2, top_k=-1)


def test_cli_positive_int_validator():
    import argparse

    assert _positive_int("4") == 4
    with pytest.raises(argparse.ArgumentTypeError):
        _positive_int("0")
    with pytest.raises(argparse.ArgumentTypeError):
        _positive_int("-2")
    with pytest.raises(argparse.ArgumentTypeError):
        _positive_int("abc")


def test_cli_context_lengths_parser():
    import argparse

    assert _parse_context_lengths("512,1024") == [512, 1024]
    assert _parse_context_lengths(" 256 , 512 ") == [256, 512]
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_context_lengths("")
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_context_lengths("512,-1024")
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_context_lengths("512,abc")


def test_patch_rejects_channel_map_with_wrong_d_model(tiny_gpt2):
    """R10 L10-2: pre-R10 a ChannelMap with the wrong ``d_model`` was
    accepted by ``patch()``; failure was deferred to the first forward
    pass and surfaced as a cryptic
    ``RuntimeError: inconsistent tensor size`` from inside the hook.

    Now the mismatch is rejected at patch time with a fix-it message."""
    import numpy as np

    from sofar.attention import patch
    from sofar.mapper import ChannelMap, LayerChannels

    bogus = ChannelMap(
        model_name="gpt2", architecture="gpt2",
        num_layers=2, d_model=99,  # tiny_gpt2 has d_model=32
        layers=[
            LayerChannels(
                layer_idx=i,
                directions=np.zeros((4, 99), dtype=np.float32),
                scores=np.zeros(4, dtype=np.float32),
                singular_values=np.zeros(4, dtype=np.float32),
            )
            for i in range(2)
        ],
    )
    with pytest.raises(ValueError, match="d_model"):
        patch(tiny_gpt2, bogus, rank=4, top_k_directions=4, seed=0)


def test_patch_with_encoder_breaks_identity_at_init(tiny_gpt2):
    """R10 L10-3: the LoRA adapter is identity at init (zero LoRA up +
    zero beam_gate), but the FrequencyLayeredEncoder uses random
    nn.Linear inits and DOES alter hidden states from step 0. Lock in
    that behaviour so a future contributor does not accidentally
    regress to "encoder also identity at init", which would silently
    break the trained-encoder benchmarks."""
    import torch

    from sofar.attention import patch, unpatch
    from sofar.mapper import map_channels

    input_ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        baseline = tiny_gpt2(input_ids=input_ids).logits.clone()

    cm = map_channels(tiny_gpt2, top_k=8)
    patched = patch(
        tiny_gpt2, cm, rank=4, top_k_directions=4,
        seed=0, use_frequency_encoder=True,
    )
    try:
        with torch.no_grad():
            after = patched(input_ids=input_ids).logits
        diff = (baseline - after).abs().max().item()
        # By DESIGN, encoder is randomly initialised so logits MUST diverge.
        assert diff > 1e-4, (
            "use_frequency_encoder=True should NOT be identity at init "
            f"(this is documented behaviour); got diff={diff}"
        )
    finally:
        unpatch(patched)


def test_cli_safe_strips_path_separators_on_both_platforms():
    """R10 M10-1: ``_safe`` must collapse forward slashes, backslashes,
    and colons so the default output filename never crosses directory
    boundaries even on Windows where ``\\`` is a path separator."""
    assert _cli_safe("org/model") == "org_model"
    assert _cli_safe("org:tag") == "org_tag"
    # Forward-slash traversal collapses to a single segment.
    assert "/" not in _cli_safe("../../etc/passwd")
    # Backslash traversal must also collapse - pre-R10 the function left
    # backslashes intact and Path() resolved out of CWD on Windows.
    assert "\\" not in _cli_safe("..\\..\\etc\\passwd")
    # Mixed separators all flatten.
    assert _cli_safe("a/b\\c:d") == "a_b_c_d"
    # Unicode passes through untouched.
    assert _cli_safe("org/モデル") == "org_モデル"
