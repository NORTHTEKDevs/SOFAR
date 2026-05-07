# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""Integration tests proving FrequencyLayeredEncoder is wired into the
SOFAR pipeline (R8 audit CRIT-1).

Before R8, FrequencyLayeredEncoder shipped as an exported, unit-tested
module that was NEVER imported by attention.py, training.py, cli.py,
export.py, or any benchmark. The "three mechanisms" marketing claim
held only two of them at runtime. These tests pin the wired-up path so
that future refactors cannot silently re-orphan the encoder.
"""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")

from sofar.attention import _intercept_hidden_states, patch, unpatch
from sofar.mapper import map_channels
from sofar.training import (
    load_adapter_checkpoint,
    save_adapter_checkpoint,
)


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


def _fresh_tiny_gpt2():
    """Return a freshly-initialised tiny GPT-2 (avoids test cross-contamination
    when tests both patch + mutate state)."""
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(
        vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=2,
    )
    model = GPT2LMHeadModel(cfg)
    model.eval()
    return model


def test_patch_with_encoder_attaches_encoder_module():
    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched = patch(
        model, cm, rank=4, top_k_directions=4,
        seed=0, use_frequency_encoder=True,
    )
    assert hasattr(patched, "sofar_encoder"), (
        "patch(use_frequency_encoder=True) must attach model.sofar_encoder; "
        "the orphan that R8 caught will reappear if this regresses."
    )
    # Encoder is real nn.Module with trainable parameters.
    enc_params = list(patched.sofar_encoder.parameters())
    assert len(enc_params) > 0


def test_patch_without_encoder_does_not_attach():
    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched = patch(model, cm, rank=4, top_k_directions=4, seed=0)
    assert not hasattr(patched, "sofar_encoder")


def test_patched_with_encoder_forward_pass_is_finite():
    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched = patch(
        model, cm, rank=4, top_k_directions=4,
        seed=0, use_frequency_encoder=True,
    )
    input_ids = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        out = patched(input_ids=input_ids)
    assert out.logits.shape == (1, 16, 64)
    assert torch.isfinite(out.logits).all()


def test_unpatch_removes_encoder():
    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched = patch(
        model, cm, rank=4, top_k_directions=4,
        seed=0, use_frequency_encoder=True,
    )
    unpatch(patched)
    assert not hasattr(patched, "sofar_encoder")
    assert not hasattr(patched, "sofar_adapters")


def test_double_patch_with_encoder_is_idempotent():
    """Two consecutive patch(use_frequency_encoder=True) calls must not
    accumulate encoder modules or hooks. Idempotency is the property
    that matters; we assert via hook count rather than object identity
    (CPython id() can reuse memory addresses for freed objects)."""
    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patch(model, cm, rank=4, top_k_directions=4, seed=0,
          use_frequency_encoder=True)
    first_handles = list(model.sofar_hook_handles)
    patch(model, cm, rank=4, top_k_directions=4, seed=0,
          use_frequency_encoder=True)
    # Hook handles list should be exactly (n_layers + 1) — n attention
    # hooks plus one encoder hook. If unpatch/repatch leaks handles, the
    # count grows linearly with each patch call.
    assert len(model.sofar_hook_handles) == cm.num_layers + 1
    # Old handles should have been .remove()'d during unpatch; verify
    # by attempting to re-remove (a pre-removed handle is a no-op error
    # we swallow internally, but the key invariant: the new list is a
    # separate object, not first_handles mutated in place).
    assert model.sofar_hook_handles is not first_handles


def test_save_load_checkpoint_roundtrips_encoder_state(tmp_path):
    """A v2 checkpoint must include encoder state and load it back into a
    re-patched model."""
    model_a = _fresh_tiny_gpt2()
    cm = map_channels(model_a, top_k=8)
    patched_a = patch(
        model_a, cm, rank=4, top_k_directions=4,
        seed=0, use_frequency_encoder=True,
    )
    # Mutate encoder weights so we can detect a mismatched load.
    with torch.no_grad():
        for p in patched_a.sofar_encoder.parameters():
            p.add_(0.5)
    enc_ref = {
        k: v.detach().clone()
        for k, v in patched_a.sofar_encoder.state_dict().items()
    }

    ckpt = tmp_path / "ckpt.pt"
    save_adapter_checkpoint(patched_a, ckpt)

    model_b = _fresh_tiny_gpt2()
    patched_b = patch(
        model_b, cm, rank=4, top_k_directions=4,
        seed=999,  # different seed -> different encoder init
        use_frequency_encoder=True,
    )
    load_adapter_checkpoint(patched_b, ckpt)

    enc_loaded = patched_b.sofar_encoder.state_dict()
    assert enc_ref.keys() == enc_loaded.keys()
    for k in enc_ref:
        assert torch.allclose(enc_ref[k], enc_loaded[k]), (
            f"encoder param '{k}' did not round-trip through save/load"
        )


def test_load_pre_v042_checkpoint_into_v042_adapter(tmp_path):
    """R59: pre-v0.4.2 adapters had no ``direction_mix`` Parameter; now
    they do. Loading an old checkpoint must inject the init default
    (one-hot on direction[0]) for the missing key so the loaded
    adapter behaves bit-identically to the pre-v0.4.2 implementation -
    preserving the published benchmark numbers measured against the
    old code."""
    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched = patch(model, cm, rank=4, top_k_directions=4, seed=0)

    # Hand-craft a state dict that EXCLUDES direction_mix (simulating
    # a pre-v0.4.2 checkpoint).
    full_state = patched.sofar_adapters.state_dict()
    legacy_state = {
        k: v for k, v in full_state.items() if "direction_mix" not in k
    }
    # Verify the legacy state really lacks the new key.
    assert any("direction_mix" not in k for k in legacy_state)
    assert not any("direction_mix" in k for k in legacy_state)

    ckpt = tmp_path / "pre_v042.pt"
    torch.save(legacy_state, ckpt)

    # Fresh patch + load - should not raise on the missing key.
    model2 = _fresh_tiny_gpt2()
    patched2 = patch(model2, cm, rank=4, top_k_directions=4, seed=42)
    load_adapter_checkpoint(patched2, ckpt)

    # direction_mix on every adapter must equal the init default
    # (one-hot on [0]) since the checkpoint did not override it.
    for adapter in patched2.sofar_adapters:
        expected = torch.zeros(adapter.direction_mix.shape[0])
        expected[0] = 1.0
        assert torch.equal(adapter.direction_mix.data, expected), (
            f"missing-key load should inject one-hot default; "
            f"got {adapter.direction_mix.data}"
        )


def test_load_legacy_v1_checkpoint_into_no_encoder_model(tmp_path):
    """A pre-encoder (v1) checkpoint - raw nn.ModuleList state_dict - must
    still load into a non-encoder patched model so existing customer
    artifacts keep working after the v2 schema rollout."""
    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched = patch(model, cm, rank=4, top_k_directions=4, seed=0)
    # Hand-craft a v1-style checkpoint (raw state_dict, no namespacing).
    ckpt = tmp_path / "legacy.pt"
    torch.save(patched.sofar_adapters.state_dict(), ckpt)

    model2 = _fresh_tiny_gpt2()
    patched2 = patch(model2, cm, rank=4, top_k_directions=4, seed=42)
    # Must not raise.
    load_adapter_checkpoint(patched2, ckpt)


def test_v2_checkpoint_with_encoder_state_into_no_encoder_model_raises(tmp_path):
    """If a v2 checkpoint carries encoder state but the model is patched
    without the encoder, refuse loudly rather than silently dropping the
    encoder weights on the floor."""
    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched = patch(
        model, cm, rank=4, top_k_directions=4,
        seed=0, use_frequency_encoder=True,
    )
    ckpt = tmp_path / "with_enc.pt"
    save_adapter_checkpoint(patched, ckpt)

    model2 = _fresh_tiny_gpt2()
    patched2 = patch(model2, cm, rank=4, top_k_directions=4, seed=0)
    with pytest.raises(RuntimeError, match="encoder state"):
        load_adapter_checkpoint(patched2, ckpt)


def test_v2_no_encoder_ckpt_into_encoder_model_raises(tmp_path):
    """R16: symmetric to the previous test - loading a no-encoder
    checkpoint into an encoder-patched model is also wrong, since the
    adapter weights were trained against RAW hidden states and a fresh
    random-init encoder would alter them. Pre-R16 this was silently
    accepted; now it raises."""
    # Save a v2 checkpoint WITHOUT encoder.
    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched_no_enc = patch(model, cm, rank=4, top_k_directions=4, seed=0)
    ckpt = tmp_path / "no_enc.pt"
    save_adapter_checkpoint(patched_no_enc, ckpt)

    # Load into a model patched WITH encoder.
    model2 = _fresh_tiny_gpt2()
    patched_with_enc = patch(
        model2, cm, rank=4, top_k_directions=4,
        seed=0, use_frequency_encoder=True,
    )
    with pytest.raises(RuntimeError, match="no encoder state"):
        load_adapter_checkpoint(patched_with_enc, ckpt)


def test_export_bundle_does_not_duplicate_adapter_state_in_safetensors(tmp_path):
    """R23: export_bundle used to save SOFAR adapter state TWICE - once
    inside model.safetensors via ``save_pretrained`` (silently ignored
    on reload) AND again in ``sofar_adapters.pt``. On a 7B+ host model
    this nearly doubled export size for no benefit.

    Verify the base-model safetensors no longer carries any
    ``sofar_*`` keys, and that ``from_pretrained`` still produces an
    identical-logits roundtrip after the de-duplication."""
    import json

    from safetensors.torch import load_file as safetensors_load
    from sofar.export import export_bundle, from_pretrained

    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched = patch(
        model, cm, rank=4, top_k_directions=4,
        seed=0, use_frequency_encoder=True,
    )

    bundle = tmp_path / "bundle"
    export_bundle(patched, bundle, base_model_name="gpt2-tiny")

    # Reload model.safetensors and assert no sofar_* keys leaked in.
    st_path = bundle / "model" / "model.safetensors"
    if st_path.exists():
        keys = set(safetensors_load(st_path).keys())
    else:
        # Fallback for transformers builds that emit pytorch_model.bin
        bin_path = bundle / "model" / "pytorch_model.bin"
        keys = set(torch.load(bin_path, map_location="cpu", weights_only=True).keys())
    sofar_leaked = [k for k in keys if "sofar_" in k]
    assert not sofar_leaked, (
        f"export_bundle leaked SOFAR state into the base-model "
        f"safetensors: {sofar_leaked[:5]}"
    )

    # Manifest still records that encoder was active.
    manifest = json.loads((bundle / "sofar_bundle.json").read_text())
    assert manifest["use_frequency_encoder"] is True

    # End-to-end roundtrip: from_pretrained -> identical-logits property
    # was already covered by test_training_corpora_export's roundtrip
    # test for the no-encoder path; this one re-verifies it for the
    # encoder path after the de-duplication change.
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        logits_before = patched(input_ids=ids).logits.detach().clone()

    m_loaded, _tok = from_pretrained(bundle)
    with torch.no_grad():
        logits_after = m_loaded(input_ids=ids).logits
    diff = (logits_before - logits_after).abs().max().item()
    assert diff < 1e-4, f"export/load roundtrip drifted by {diff:.4e}"


def test_legacy_v1_ckpt_into_encoder_model_raises(tmp_path):
    """R16: a pre-encoder (v1) checkpoint into an encoder-patched model
    is also a configuration mistake; refuse it rather than silently
    coupling raw-trained adapter weights with a fresh-init encoder."""
    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched_no_enc = patch(model, cm, rank=4, top_k_directions=4, seed=0)
    # Hand-craft a legacy v1 checkpoint (raw state_dict).
    ckpt = tmp_path / "legacy.pt"
    torch.save(patched_no_enc.sofar_adapters.state_dict(), ckpt)

    model2 = _fresh_tiny_gpt2()
    patched_with_enc = patch(
        model2, cm, rank=4, top_k_directions=4,
        seed=0, use_frequency_encoder=True,
    )
    with pytest.raises(RuntimeError, match="legacy v1"):
        load_adapter_checkpoint(patched_with_enc, ckpt)


# ------------------------------------------------------------------
# _intercept_hidden_states helper (R9 — closes coverage gap on hook
# kwargs branch that was unexercised by every-architecture tests)
# ------------------------------------------------------------------


def test_intercept_positional_hidden_states():
    """Positional (B, T, d) tensor must be transformed and returned in args."""
    h = torch.zeros(2, 4, 8)
    result = _intercept_hidden_states((h,), {}, lambda x: x + 1.0)
    assert result is not None
    new_args, new_kwargs = result
    assert torch.allclose(new_args[0], torch.ones(2, 4, 8))
    assert new_kwargs == {}


def test_intercept_positional_with_extra_args_preserved():
    """Extra positional args after hidden_states must pass through unchanged."""
    h = torch.zeros(1, 4, 8)
    extras = (torch.tensor([1, 2, 3]), "passthrough")
    result = _intercept_hidden_states((h, *extras), {}, lambda x: x * 2.0)
    assert result is not None
    new_args, _ = result
    assert torch.allclose(new_args[0], torch.zeros(1, 4, 8))  # 0*2 = 0
    assert new_args[1] is extras[0]  # tensor passed through by reference
    assert new_args[2] == "passthrough"


@pytest.mark.parametrize("kw_name", ["hidden_states", "x", "input"])
def test_intercept_kwarg_hidden_states(kw_name: str):
    """Each of the three kwarg names recognised by SOFAR must hit the kwargs
    branch; this is the path that future non-positional architectures will
    go through, and was uncovered before R9."""
    h = torch.zeros(1, 4, 8)
    result = _intercept_hidden_states((), {kw_name: h, "other": 42}, lambda x: x + 5.0)
    assert result is not None
    new_args, new_kwargs = result
    assert new_args == ()
    assert torch.allclose(new_kwargs[kw_name], torch.full((1, 4, 8), 5.0))
    # Other kwargs must round-trip untouched.
    assert new_kwargs["other"] == 42


def test_intercept_no_3d_tensor_returns_none():
    """When neither args[0] nor kwargs contain a (B, T, d) tensor, the hook
    must return None so PyTorch leaves the call site unmodified."""
    assert _intercept_hidden_states((torch.zeros(1, 4),), {}, lambda x: x) is None
    assert _intercept_hidden_states((), {"foo": "bar"}, lambda x: x) is None
    assert _intercept_hidden_states((42, "hello"), {}, lambda x: x) is None


def test_patched_model_is_picklable():
    """R40: pre-R40 the SOFAR forward_pre_hooks were closures created
    inside ``patch.<locals>.make_hook``, which made the patched model
    unpicklable. Multiprocessing DataLoader workers, Ray / TorchServe
    replicas, and ``copy.deepcopy`` all hit
    ``PicklingError: Can't pickle local object``. Promoting the hooks
    to module-level callable classes (_AdapterHook / _EncoderHook)
    closes that gap; this test locks in the fix."""
    import pickle

    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched = patch(
        model, cm, rank=4, top_k_directions=4,
        seed=0, use_frequency_encoder=True,
    )

    blob = pickle.dumps(patched)
    restored = pickle.loads(blob)

    # Restored model retains both SOFAR sub-modules.
    assert hasattr(restored, "sofar_adapters")
    assert hasattr(restored, "sofar_encoder")

    # And produces bit-identical logits to the original (pickle
    # preserves shared references so hook.adapter IS sofar_adapters[i]).
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        before = patched(input_ids=ids).logits
        after = restored(input_ids=ids).logits
    assert torch.equal(before, after), (
        f"pickle roundtrip changed behavior: max diff = "
        f"{(before - after).abs().max().item():.4e}"
    )


def test_patched_model_no_encoder_is_picklable():
    """R40 corollary: pickle round-trip must work for the no-encoder
    patch flow too, since the same closure-based hook factory was used
    for the LoRA adapter regardless of encoder presence."""
    import pickle

    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched = patch(model, cm, rank=4, top_k_directions=4, seed=0)

    blob = pickle.dumps(patched)
    restored = pickle.loads(blob)
    assert hasattr(restored, "sofar_adapters")
    assert not hasattr(restored, "sofar_encoder")


def test_intercept_kwarg_path_used_by_real_hook():
    """End-to-end: register a SOFAR-style hook on a stub block and call it
    via kwargs to prove the kwargs branch actually fires under the real
    register_forward_pre_hook(with_kwargs=True) contract."""
    import torch.nn as nn

    class StubBlock(nn.Module):
        def forward(self, *, hidden_states):
            return hidden_states

    block = StubBlock()
    captured: list[torch.Tensor] = []

    def transform(h):
        captured.append(h)
        return h * 3.0

    def hook(_m, args, kwargs):
        return _intercept_hidden_states(args, kwargs, transform)

    block.register_forward_pre_hook(hook, with_kwargs=True)
    h = torch.ones(1, 2, 4)
    out = block(hidden_states=h)
    # Transform was called once and the block's output reflects it.
    assert len(captured) == 1
    assert torch.allclose(captured[0], torch.ones(1, 2, 4))
    assert torch.allclose(out, torch.full((1, 2, 4), 3.0))


def test_encoder_params_included_in_train_adapter():
    """train_adapter must add encoder params to the optimizer when the
    model was patched with use_frequency_encoder=True - otherwise the
    encoder is dead weight and the wiring is cosmetic only."""
    from sofar.training import (
        CalibrationExample,
        TrainingConfig,
        train_adapter,
    )
    from transformers import GPT2Tokenizer

    model = _fresh_tiny_gpt2()
    cm = map_channels(model, top_k=8)
    patched = patch(
        model, cm, rank=4, top_k_directions=4,
        seed=0, use_frequency_encoder=True,
    )

    # Snapshot the encoder weights before training.
    pre = {
        k: v.detach().clone()
        for k, v in patched.sofar_encoder.state_dict().items()
    }

    tok = GPT2Tokenizer.from_pretrained("gpt2")
    # Use the existing GPT-2 vocab so encode actually works on the prompt
    # text. Tiny GPT-2 has vocab_size=64, so we stay within token id range
    # by truncating after encode.
    corpus = [
        CalibrationExample(prompt="Hi there", target=" ok", category="x"),
        CalibrationExample(prompt="Hello world", target=" yes", category="x"),
    ]
    cfg = TrainingConfig(epochs=1, learning_rate=1e-2, log_every=0, max_length=16)
    # Tiny GPT-2 vocab is too small for the real GPT-2 tokenizer's IDs to
    # be safe; clip ids inside the tokenizer wrapper.

    class _TinyTok:
        def __init__(self, tok, max_id):
            self._tok = tok
            self._max = max_id
            self.pad_token = tok.pad_token
            self.eos_token = tok.eos_token

        def encode(self, *a, **k):
            ids = self._tok.encode(*a, **k)
            if isinstance(ids, list):
                return [i % self._max for i in ids]
            # tensor case
            return ids % self._max

    train_adapter(patched, _TinyTok(tok, 64), corpus, config=cfg)
    post = patched.sofar_encoder.state_dict()
    # At least one encoder param must have moved during training; if every
    # param is identical to pre-training, the optimizer never received
    # encoder params and the wiring is broken.
    moved = any(not torch.allclose(pre[k], post[k]) for k in pre)
    assert moved, "encoder parameters did not change during train_adapter"
