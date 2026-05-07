# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""Cross-stack risk regression tests (R60).

The R59 cert flagged five customer-stack risks the unit suite couldn't
reach without real multi-GPU / Llama / quantization environments:

1. DDP / FSDP wrapping
2. SentencePiece tokenizer drift
3. Long-context (32k+) latency cliff
4. Quantized weight extraction (bitsandbytes / GPTQ / AWQ)
5. Thread-unsafe eval cache on free-threaded Python

This file pins the contract for each fix using the tightest stub /
synthetic environment that exercises the real code path.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from sofar.attention import BeamMode, BeamSteeringAdapter, patch, unpatch
from sofar.mapper import (
    ChannelMap,
    LayerChannels,
    _detect_architecture,
    _extract_dense_weight,
    _iter_transformer_blocks,
    _unwrap_distributed,
    map_channels,
)


# ---------------------------------------------------------------------------
# Risk 1: DDP / FSDP wrapping
# ---------------------------------------------------------------------------


class _FakeDDP(nn.Module):
    """Minimal DistributedDataParallel-shaped wrapper that exposes the
    underlying transformer via ``.module`` and proxies ``forward`` to it.

    Mirrors the parts of ``torch.nn.parallel.DistributedDataParallel``
    that SOFAR's hooks and attribute writes interact with: ``.module``
    holds the inner model; ``forward`` delegates. Real DDP also
    gradient-syncs across ranks but that's orthogonal to the patching
    contract we're locking in here.
    """

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def test_unwrap_distributed_handles_ddp_wrapper():
    """``_unwrap_distributed`` returns the inner module when given a
    DDP-shaped wrapper."""
    inner = nn.Linear(8, 8)
    wrapped = _FakeDDP(inner)
    assert _unwrap_distributed(wrapped) is inner
    # Idempotent on a non-wrapped module.
    assert _unwrap_distributed(inner) is inner


def test_unwrap_distributed_handles_nested_wrappers():
    """DDP-of-FSDP (or any double wrap) unwraps fully."""
    inner = nn.Linear(4, 4)
    wrapped = _FakeDDP(_FakeDDP(inner))
    assert _unwrap_distributed(wrapped) is inner


def test_detect_architecture_through_ddp_wrapper(fake_gpt2):
    """``_detect_architecture`` looks past the wrapper to the real model."""
    wrapped = _FakeDDP(fake_gpt2)
    # Pre-fix this would have returned 'generic' because the WRAPPER
    # class name ("_FakeDDP") doesn't contain a SOFAR family.
    assert _detect_architecture(wrapped) == "gpt2"


def test_iter_transformer_blocks_through_ddp_wrapper(fake_gpt2):
    """Block iteration finds ``model.transformer.h`` even when called
    on the wrapper, not the inner module."""
    wrapped = _FakeDDP(fake_gpt2)
    blocks = _iter_transformer_blocks(wrapped, "gpt2")
    assert len(blocks) > 0


def test_map_channels_through_ddp_wrapper(fake_gpt2):
    """End-to-end: SVD a DDP-wrapped fake_gpt2."""
    wrapped = _FakeDDP(fake_gpt2)
    cm = map_channels(wrapped, top_k=4)
    assert cm.architecture == "gpt2"
    # Match the FakeGPT2Model default of 3 layers.
    assert cm.num_layers == len(fake_gpt2.transformer.h)


def test_patch_through_ddp_wrapper(fake_gpt2):
    """``patch`` registers adapters on the INNER module (not the
    wrapper) so DDP's forward delegation hits them. We don't call
    forward here because the FakeGPT2Model fixture is a structural
    stub without a runnable forward path; the real forward
    integration through DDP is exercised in test_integration.py
    against the real GPT-2 model class."""
    wrapped = _FakeDDP(fake_gpt2)
    cm = map_channels(wrapped, top_k=4)
    returned = patch(wrapped, cm, rank=2, top_k_directions=2, seed=0)

    # patch() returns the original argument so caller-side references
    # to the DDP wrapper keep working.
    assert returned is wrapped

    # Adapters live on the INNER module, not the wrapper.
    assert hasattr(fake_gpt2, "sofar_adapters")
    assert not hasattr(wrapped, "sofar_adapters")
    # And the hook count matches num_layers (one per attention block).
    assert len(fake_gpt2.sofar_hook_handles) == cm.num_layers


def test_unpatch_through_ddp_wrapper(fake_gpt2):
    """``unpatch`` cleans up the inner module even when called on the
    wrapper."""
    wrapped = _FakeDDP(fake_gpt2)
    cm = map_channels(wrapped, top_k=4)
    patch(wrapped, cm, rank=2, top_k_directions=2, seed=0)
    assert hasattr(fake_gpt2, "sofar_adapters")
    unpatch(wrapped)
    assert not hasattr(fake_gpt2, "sofar_adapters")


# ---------------------------------------------------------------------------
# Risk 2: SentencePiece tokenizer drift
# ---------------------------------------------------------------------------


class _SentencePieceLikeTokenizer:
    """Stub that emulates SentencePiece's leading-▁ word-boundary marker.

    Real Llama / Mistral tokenizers prepend U+2581 (▁) to mark word
    starts, so ``encode("hello world")`` returns tokens whose decoded
    form has those markers, and ``decode`` strips them back. The
    structural property SOFAR relies on - that the EXPECTED ANSWER
    (a 6-digit number) appears as a word-boundary-matchable substring
    in the decoded output - holds because digits are alphanumeric and
    ``\\b`` recognises the digit-to-non-digit transition regardless of
    surrounding ▁ markers.
    """

    eos_token_id = 2
    pad_token = None
    eos_token = "</s>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Inject ▁ at every word boundary, then map char->id deterministically.
        marked = "▁" + text.replace(" ", "▁")
        return [ord(c) % 200 for c in marked]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr((int(i) % 90) + 32) for i in ids).replace("▁", " ")


def test_sentencepiece_token_space_needle_placement_works():
    """The token-space needle builder produces a valid prompt when
    given a SentencePiece-style tokenizer with leading-▁ markers."""
    from sofar.benchmarks.needle import _build_haystack_tokens
    import random as _rng

    tok = _SentencePieceLikeTokenizer()
    ids, expected = _build_haystack_tokens(
        tokens_target=512, needle_at=50,
        rng=_rng.Random(0), tokenizer=tok,
    )
    assert ids.shape == (1, 512)
    assert expected.isdigit() and len(expected) == 6


def test_sentencepiece_word_boundary_match_works_on_decoded_digits():
    """The ``\\b{number}\\b`` regex used by needle/multihop scoring
    correctly identifies a 6-digit number embedded in
    SentencePiece-decoded text (▁ stripped, digits flanked by spaces)."""
    import re

    expected = "123456"
    # Decoded SentencePiece outputs typically have spaces flanking words.
    decoded_outputs = [
        " 123456 end",
        "the magic number is 123456",
        "▁123456",  # raw with marker
        "  123456  ",  # leading/trailing spaces
    ]
    for out in decoded_outputs:
        assert re.search(rf"\b{re.escape(expected)}\b", out), (
            f"word-boundary regex failed on SP-decoded variant: {out!r}"
        )

    # Negative cases: substring leak (regex must NOT match).
    assert not re.search(r"\b123456\b", " 1234567 ")
    assert not re.search(r"\b123456\b", "1234567")


# ---------------------------------------------------------------------------
# Risk 3: Long-context (32k+) latency cliff
# ---------------------------------------------------------------------------


def test_envelope_caches_across_eval_forwards():
    """The eval-time envelope cache memoises by ``(seq_len, mode)``
    so 32k-token autoregressive decode doesn't recompute the
    arange + exp + sum chain on every step."""
    dirs = np.eye(4, 16, dtype=np.float32)
    adapter = BeamSteeringAdapter(
        d_model=16, channel_directions=dirs,
        rank=2, num_layers=2, layer_idx=0,
    )
    adapter.eval()

    # First call populates the cache for (seq_len=4, mode).
    env1 = adapter._envelope_cached(4, BeamMode.FOCUS, torch.device("cpu"))
    assert env1.shape == (4,)
    assert len(adapter._envelope_cache) == 1

    # Second call same key returns cached tensor (same id).
    env2 = adapter._envelope_cached(4, BeamMode.FOCUS, torch.device("cpu"))
    assert env2 is env1

    # Different seq_len OR different mode adds a fresh cache entry.
    adapter._envelope_cached(8, BeamMode.FOCUS, torch.device("cpu"))
    adapter._envelope_cached(4, BeamMode.SWEEP, torch.device("cpu"))
    assert len(adapter._envelope_cache) == 3


def test_envelope_cache_invalidates_on_train_toggle():
    """Switching back to train mode clears the envelope cache so a
    subsequent ``log_beam_width`` update is reflected."""
    dirs = np.eye(4, 16, dtype=np.float32)
    adapter = BeamSteeringAdapter(
        d_model=16, channel_directions=dirs,
        rank=2, num_layers=2, layer_idx=0,
    )
    adapter.eval()
    adapter._envelope_cached(8, BeamMode.FOCUS, torch.device("cpu"))
    assert len(adapter._envelope_cache) == 1
    adapter.train()
    assert adapter._envelope_cache == {}


def test_envelope_uncached_in_training_mode():
    """Training mode bypasses the cache so gradient flow into
    ``log_beam_width`` is preserved - cached tensors are detached."""
    dirs = np.eye(4, 16, dtype=np.float32)
    adapter = BeamSteeringAdapter(
        d_model=16, channel_directions=dirs,
        rank=2, num_layers=2, layer_idx=0,
    )
    adapter.train()
    env = adapter._envelope_cached(8, BeamMode.FOCUS, torch.device("cpu"))
    # In train mode, _envelope_cached should NOT populate the cache
    # (because writes during training would race with backward).
    assert adapter._envelope_cache == {}
    assert env.shape == (8,)


def test_long_context_forward_does_not_crash():
    """Run the adapter at a long sequence (T=4096) and confirm no
    OOM, no NaN, finite output. Lower than real-world 32k to keep
    CI fast but exercises the same O(T·d) scaling path."""
    d = 32
    dirs = np.eye(4, d, dtype=np.float32)
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=4, num_layers=4, layer_idx=2,
    )
    with torch.no_grad():
        adapter.beam_gate.fill_(0.1)
    adapter.eval()
    hidden = torch.randn(1, 4096, d)
    delta = adapter(hidden)
    assert delta.shape == hidden.shape
    assert torch.isfinite(delta).all()


# ---------------------------------------------------------------------------
# Risk 4: Quantized weight extraction
# ---------------------------------------------------------------------------


class _FakeBnb4bitParams(torch.Tensor):
    """Tensor subclass mimicking bitsandbytes ``Params4bit`` — class
    name match triggers SOFAR's 4-bit dequantization path."""
    pass


_FakeBnb4bitParams.__name__ = "Params4bit"


class _FakeBnb4bitLinear(nn.Module):
    """Mimics bitsandbytes Linear4bit: ``.weight`` is a Params4bit-shaped
    tensor with no fp casting; SOFAR must call our ``.dequantize()``
    fallback to extract the real weight."""

    def __init__(self, dense: torch.Tensor):
        super().__init__()
        # Store the dense version internally so ``dequantize()`` can
        # return it; the public ``.weight`` is the "packed" view.
        self._dense = dense
        self.weight = nn.Parameter(dense.detach().clone(), requires_grad=False)

    def dequantize(self) -> torch.Tensor:
        return self._dense.float()


class _FakeGPTQLinear(nn.Module):
    """Mimics auto-gptq QuantLinear: weight lives in ``qweight`` and
    ``recover_weight`` reconstructs the dense version."""

    def __init__(self, dense: torch.Tensor):
        super().__init__()
        self.qweight = nn.Parameter(dense.detach().clone(), requires_grad=False)
        self.weight = None  # GPTQ layers often have no .weight
        self._dense = dense

    def recover_weight(self) -> torch.Tensor:
        return self._dense.float()


def test_extract_dense_weight_handles_standard_linear():
    """Standard nn.Linear: weight extracted via the existing fp path."""
    layer = nn.Linear(4, 8)
    w = _extract_dense_weight(layer)
    assert w.dtype == np.float32
    assert w.shape == (8, 4)


def test_extract_dense_weight_routes_through_dequantize_method():
    """When the layer has a ``.dequantize()`` method (bnb 0.43+, AWQ,
    recent GPTQ), use it before falling through to ``.weight.float()``."""
    dense = torch.randn(8, 4)
    layer = _FakeBnb4bitLinear(dense)
    w = _extract_dense_weight(layer)
    np.testing.assert_allclose(w, dense.numpy(), atol=1e-6)


def test_extract_dense_weight_handles_gptq_recover_weight():
    """When ``.weight`` is None / missing, fall back to
    ``.recover_weight()`` for GPTQ-style packed layers."""
    dense = torch.randn(8, 4)
    layer = _FakeGPTQLinear(dense)
    w = _extract_dense_weight(layer)
    np.testing.assert_allclose(w, dense.numpy(), atol=1e-6)


def test_extract_dense_weight_raises_on_unrecoverable_quantized_layer():
    """If a layer has no ``.weight``, no ``.dequantize()``, and no
    ``.recover_weight()``, raise a fix-it error pointing at the
    customer's remediation paths."""
    class OpaqueQuantLayer(nn.Module):
        weight = None  # explicitly no weight attribute

    with pytest.raises(RuntimeError, match="cannot extract dense weight"):
        _extract_dense_weight(OpaqueQuantLayer())


def test_extract_dense_weight_falls_through_when_dequantize_raises():
    """Cover the ``except Exception`` branch: when a layer's
    ``.dequantize()`` exists but raises (e.g. bnb hasn't initialized
    a quant_state), fall through to the standard ``.weight.float()``
    path so we still extract something usable."""
    dense = torch.randn(8, 4)

    class FlakyDequantize(nn.Module):
        def __init__(self, dense_tensor):
            super().__init__()
            self.weight = nn.Parameter(dense_tensor.detach().clone(), requires_grad=False)

        def dequantize(self):
            raise RuntimeError("synthetic: dequantize failed")

    layer = FlakyDequantize(dense)
    w = _extract_dense_weight(layer)  # must NOT raise
    np.testing.assert_allclose(w, dense.numpy(), atol=1e-6)


def test_extract_dense_weight_dequantize_returns_non_float_falls_through():
    """If ``.dequantize()`` returns a non-floating tensor (some quirky
    quantization wrapper), fall through to ``.weight.float()``."""
    dense = torch.randn(8, 4)

    class IntDequantize(nn.Module):
        def __init__(self, dense_tensor):
            super().__init__()
            self.weight = nn.Parameter(dense_tensor.detach().clone(), requires_grad=False)

        def dequantize(self):
            return torch.zeros(2, dtype=torch.int64)  # non-float

    w = _extract_dense_weight(IntDequantize(dense))
    np.testing.assert_allclose(w, dense.numpy(), atol=1e-6)


def test_extract_dense_weight_params4bit_dequantizes_with_mocked_bnb(monkeypatch):
    """Cover the bnb-installed success path: when the weight tensor's
    class is ``Params4bit`` (matching real bitsandbytes layout) AND
    ``bitsandbytes.functional.dequantize_4bit`` is available AND the
    weight has a ``quant_state``, the path returns the dequantized
    weight without raising.

    Real bitsandbytes ``Linear4bit`` stores the weight as a
    ``Params4bit`` Tensor subclass directly (NOT wrapped in
    ``nn.Parameter``), so we mirror that exact layout here."""
    import sys
    import types

    dense = torch.randn(8, 4)

    class FakeParams4bit(torch.Tensor):
        pass

    FakeParams4bit.__name__ = "Params4bit"

    class Bnb4bitWithState(nn.Module):
        def __init__(self, packed):
            super().__init__()
            # bnb assigns Params4bit as a plain attribute (not nn.Parameter)
            # so the type is preserved at access time. We do the same.
            object.__setattr__(self, "weight", packed)

    packed = FakeParams4bit(dense.detach().clone())
    packed.quant_state = "fake-quant-state"  # truthy sentinel

    # Inject a fake bitsandbytes.functional module.
    fake_bnbf = types.SimpleNamespace(
        dequantize_4bit=lambda data, qs: data.float(),
    )
    fake_bnb = types.ModuleType("bitsandbytes")
    fake_bnb.functional = fake_bnbf
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake_bnb)
    monkeypatch.setitem(sys.modules, "bitsandbytes.functional", fake_bnbf)

    layer = Bnb4bitWithState(packed)
    assert type(layer.weight).__name__ == "Params4bit"  # sanity
    w = _extract_dense_weight(layer)
    np.testing.assert_allclose(w, dense.numpy(), atol=1e-6)


def test_extract_dense_weight_params4bit_without_bnb_raises(monkeypatch):
    """Cover the ImportError branch (lines 367-368 of mapper.py): when
    the weight is genuine ``Params4bit`` AND ``import bitsandbytes`` is
    not available, fall through to the explicit RuntimeError that
    points at install/un-quantize remediation."""
    import sys

    dense = torch.randn(8, 4)

    class FakeParams4bit(torch.Tensor):
        pass

    FakeParams4bit.__name__ = "Params4bit"

    class Bnb4bitNoLib(nn.Module):
        def __init__(self, packed):
            super().__init__()
            # Use plain attribute assignment (not nn.Parameter wrapping)
            # so the Params4bit type is preserved at attribute access.
            object.__setattr__(self, "weight", packed)

    packed = FakeParams4bit(dense.detach().clone())

    # Force ``import bitsandbytes`` to raise so we hit the ImportError
    # branch deterministically (some CI runners have bnb installed).
    sys.modules.pop("bitsandbytes", None)
    sys.modules.pop("bitsandbytes.functional", None)
    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __import__

    def blocking_import(name, *args, **kwargs):
        if name.startswith("bitsandbytes"):
            raise ImportError(f"synthetic: {name} not available")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", blocking_import)

    layer = Bnb4bitNoLib(packed)
    with pytest.raises(RuntimeError, match="bitsandbytes.functional"):
        _extract_dense_weight(layer)


# ---------------------------------------------------------------------------
# DDP unwrap cycle guard (defense-in-depth)
# ---------------------------------------------------------------------------


def test_unwrap_distributed_cycle_guard():
    """If a wrapper somehow has itself as ``.module`` (legal Python,
    illegal semantically), the cycle guard breaks the loop instead
    of recursing forever."""
    cyclic = nn.Module()
    cyclic.module = cyclic  # self-reference
    # Must terminate; returns the module itself (after one iteration
    # cycle detection breaks out).
    result = _unwrap_distributed(cyclic)
    assert result is cyclic


# ---------------------------------------------------------------------------
# Risk 5: Thread-unsafe eval cache on free-threaded Python
# ---------------------------------------------------------------------------


def test_eval_cache_eagerly_populated_on_eval_call():
    """Pre-R60 the cache was populated lazily on first forward (race
    risk on free-threaded Python). Now ``.eval()`` populates it
    eagerly in the calling thread."""
    dirs = np.eye(4, 16, dtype=np.float32)
    adapter = BeamSteeringAdapter(
        d_model=16, channel_directions=dirs,
        rank=2, num_layers=2, layer_idx=0,
    )
    assert adapter._eval_combined_cache is None
    adapter.eval()
    # Cache must be populated by .eval() itself, not deferred to forward.
    assert adapter._eval_combined_cache is not None
    assert adapter._eval_combined_cache.shape == (16,)


def test_concurrent_eval_forwards_produce_identical_output():
    """Run many threads doing forward calls on the same eval-mode
    adapter. Output must be deterministic across threads (no torn
    cache writes, no race-induced NaN)."""
    d = 16
    dirs = np.eye(4, d, dtype=np.float32)
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=2, num_layers=2, layer_idx=0,
    )
    with torch.no_grad():
        adapter.beam_gate.fill_(0.1)
    adapter.eval()

    hidden = torch.randn(1, 8, d)
    # Reference output computed sequentially.
    with torch.no_grad():
        ref = adapter(hidden).clone()

    # Hammer the adapter from N threads.
    n_threads = 8
    n_iters = 20
    results: list[torch.Tensor] = [None] * (n_threads * n_iters)  # type: ignore[list-item]

    def worker(thread_idx: int):
        for i in range(n_iters):
            with torch.no_grad():
                out = adapter(hidden)
            results[thread_idx * n_iters + i] = out

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for r in results:
        assert r is not None
        assert torch.equal(r, ref), (
            "concurrent forward returned different output than sequential ref; "
            "cache write race detected"
        )


def test_concurrent_envelope_cache_writes_are_safe():
    """Multiple threads computing envelopes for the same (seq_len, mode)
    must converge to the same cached tensor without exceptions."""
    d = 16
    dirs = np.eye(4, d, dtype=np.float32)
    adapter = BeamSteeringAdapter(
        d_model=d, channel_directions=dirs,
        rank=2, num_layers=2, layer_idx=0,
    )
    adapter.eval()

    n_threads = 16
    errors: list[Exception] = []

    def worker():
        try:
            for _ in range(50):
                adapter._envelope_cached(32, BeamMode.FOCUS, torch.device("cpu"))
                adapter._envelope_cached(64, BeamMode.SWEEP, torch.device("cpu"))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"thread workers raised: {errors[:3]}"
    # Cache key set is bounded (we only used 2 distinct keys), regardless
    # of the order threads raced to populate.
    assert len(adapter._envelope_cache) == 2
