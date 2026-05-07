# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""Dedicated unit tests for the benchmark suite builders.

Integration tests (tests/test_integration.py) already exercise the
benchmark runners end-to-end. This file targets the deterministic,
non-model parts of each suite: prompt construction, key coercion,
metric corner cases, and API uniformity.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from sofar.benchmarks import (
    BenchmarkResults,
    SuiteResult,
    compute_fidelity_score,
    run_benchmark,
)
from sofar.benchmarks.needle import (
    NEEDLE_TEMPLATE,
    QUESTION_TEMPLATE,
    _build_haystack,
    _build_haystack_tokens,
    _generate_magic_number,
)
from sofar.benchmarks.multihop import (
    _build_chain,
    _build_prompt,
    _build_prompt_tokens as multihop_build_tokens,
)
from sofar.benchmarks.fidelity import (
    _build_prompt as fidelity_prompt,
    _build_prompt_tokens as fidelity_build_tokens,
)


class _StubTokenizer:
    """Deterministic char-level tokenizer for exercising token-space builders.

    Maps each character to ``ord(c) % 256`` so tests can pre-compute the
    expected token sequence without depending on a real HF tokenizer
    download.
    """

    eos_token_id = 0
    eos_token = "</s>"
    pad_token = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % 256 for c in text]

    def __call__(self, *a, **k):
        # Not used by the token-space builders, but defined to mirror HF API.
        raise NotImplementedError


# ------------------------------------------------------------------
# needle suite
# ------------------------------------------------------------------


def test_needle_magic_number_is_six_digits():
    rng = random.Random(0)
    number = _generate_magic_number(rng)
    assert len(number) == 6
    assert number.isdigit()


def test_needle_haystack_contains_needle_and_question():
    rng = random.Random(1)
    prompt, expected = _build_haystack(tokens_target=256, needle_at=50, rng=rng)
    assert f"the magic number is {expected}" in prompt
    assert "Question" in prompt
    assert "magic number" in prompt.lower()


def test_needle_haystack_positions_vary():
    rng = random.Random(2)
    pos_early, _ = _build_haystack(512, needle_at=5, rng=rng)
    pos_late, _ = _build_haystack(512, needle_at=95, rng=rng)
    # needle position index differs -> prefix length differs by > 100 chars
    early_idx = pos_early.find("magic number is")
    late_idx = pos_late.find("magic number is")
    assert late_idx > early_idx + 100


# ------------------------------------------------------------------
# multihop suite
# ------------------------------------------------------------------


def test_multihop_chain_has_three_linked_facts():
    rng = random.Random(3)
    chain, answers = _build_chain(rng)
    assert len(chain) == 3
    # There should be at least two distinct answerable questions
    assert len(answers) >= 2
    # Each sentence ends with a period
    for sentence in chain:
        assert sentence.rstrip().endswith(".")


def test_multihop_prompt_contains_chain_and_question():
    rng = random.Random(4)
    prompt, expected = _build_prompt(512, rng)
    assert "Question:" in prompt
    assert "Answer:" in prompt
    assert isinstance(expected, str)
    assert expected in prompt  # expected answer appears inside the chain


# ------------------------------------------------------------------
# fidelity suite
# ------------------------------------------------------------------


def test_fidelity_prompts_have_equal_length_classes():
    """Marker and non-marker prompts should be roughly the same length so
    that divergence between them reflects content, not token budget."""
    with_marker = fidelity_prompt(512, with_marker=True)
    without_marker = fidelity_prompt(512, with_marker=False)
    # Allow small delta; the marker/filler heads are matched-length by design.
    assert abs(len(with_marker) - len(without_marker)) < 50


def test_fidelity_score_bounded_to_unit_interval():
    rng = np.random.default_rng(0)
    h1 = rng.standard_normal((8, 32)).astype(np.float32)
    h2 = rng.standard_normal((8, 32)).astype(np.float32)
    score = compute_fidelity_score(h1, h2)
    assert 0.0 <= score <= 1.0


def test_fidelity_zero_vector_returns_zero():
    z = np.zeros((4, 16), dtype=np.float32)
    assert compute_fidelity_score(z, z) == 0.0


def test_fidelity_identical_nonzero_vectors_are_zero_fidelity():
    rng = np.random.default_rng(1)
    h = rng.standard_normal((4, 16)).astype(np.float32)
    # Identical inputs -> cosine = 1 -> fidelity = 1 - (1+1)/2 = 0
    assert compute_fidelity_score(h, h) == pytest.approx(0.0, abs=1e-6)


def test_fidelity_opposite_vectors_are_full_fidelity():
    rng = np.random.default_rng(2)
    h = rng.standard_normal((4, 16)).astype(np.float32)
    # Flip sign on EVERY position so per-position cosine is -1 across the
    # whole trajectory regardless of weight distribution.
    h_neg = -h.copy()
    assert compute_fidelity_score(h, h_neg) == pytest.approx(1.0, abs=1e-5)


def test_fidelity_only_last_position_flipped_is_partial():
    """v0.2.0 weights late positions heavier than early ones; flipping only
    the very last hidden produces a substantial but not full fidelity score
    because earlier positions still match."""
    rng = np.random.default_rng(3)
    h = rng.standard_normal((8, 16)).astype(np.float32)
    h_partial = h.copy()
    h_partial[-1] = -h_partial[-1]
    score = compute_fidelity_score(h, h_partial)
    # Last position carries the largest single weight (~37% with tau=2)
    # and flips cosine from +1 to -1 there, so fidelity should be in (0.1, 0.5).
    assert 0.05 < score < 0.6, f"got {score}"


# ------------------------------------------------------------------
# SuiteResult / BenchmarkResults plumbing
# ------------------------------------------------------------------


def test_suite_result_post_init_coerces_string_keys():
    s = SuiteResult(
        suite="needle", model_name="x", patched=False,
        per_length={"128": 0.4, "256": 0.5},  # JSON-style string keys
    )
    assert all(isinstance(k, int) for k in s.per_length.keys())
    assert s.accuracy_at(128) == 0.4


def test_benchmark_results_accuracy_at_missing_length_returns_zero():
    r = BenchmarkResults(model_name="x", patched=False, context_lengths=[128])
    r.suites["needle"] = SuiteResult(
        suite="needle", model_name="x", patched=False, per_length={128: 0.7},
    )
    assert r.accuracy_at(128, "needle") == 0.7
    assert r.accuracy_at(999, "needle") == 0.0
    assert r.accuracy_at(128, "nonexistent_suite") == 0.0


def test_benchmark_results_save_load_roundtrip(tmp_path: Path):
    r = BenchmarkResults(model_name="x", patched=True, context_lengths=[64, 128])
    r.suites["needle"] = SuiteResult(
        suite="needle", model_name="x", patched=True,
        per_length={64: 0.3, 128: 0.5},
    )
    out = tmp_path / "res.json"
    r.save(out)
    loaded = BenchmarkResults.load(out)
    assert loaded.model_name == "x"
    assert loaded.patched is True
    assert loaded.context_lengths == [64, 128]
    assert loaded.accuracy_at(64, "needle") == 0.3
    assert loaded.accuracy_at(128, "needle") == 0.5


def test_run_benchmark_rejects_invalid_context_lengths():
    class DummyModel:
        config = type("c", (), {"_name_or_path": "dummy"})

    with pytest.raises(ValueError, match="context_lengths must all be positive"):
        run_benchmark(DummyModel(), suite="needle", context_lengths=[128, -1])


def test_run_benchmark_rejects_non_positive_samples():
    class DummyModel:
        config = type("c", (), {"_name_or_path": "dummy"})

    with pytest.raises(ValueError, match="samples must be positive"):
        run_benchmark(DummyModel(), suite="needle", samples=0)


def test_run_benchmark_rejects_unknown_suite():
    class DummyModel:
        config = type("c", (), {"_name_or_path": "dummy"})

    with pytest.raises(ValueError, match="unknown suite"):
        run_benchmark(DummyModel(), suite="nonexistent", context_lengths=[64])


def test_resolve_tokenizer_rejects_empty_name_or_path():
    """R37: a model built from a ``Config`` (not loaded from HF) has
    ``_name_or_path=''`` by default. Pre-R37 the empty string was
    passed straight to ``AutoTokenizer.from_pretrained`` which raised
    an opaque ``HFValidationError: Repo id must use alphanumeric
    chars...``. Now it raises a SOFAR-shaped ValueError pointing at
    the actual fix (pass tokenizer= explicitly)."""
    from sofar.benchmarks.needle import _resolve_tokenizer

    class ModelEmptyName:
        config = type("c", (), {"_name_or_path": ""})

    class ModelNoneName:
        config = type("c", (), {"_name_or_path": None})

    class ModelNoConfig:
        config = None

    for stub, label in (
        (ModelEmptyName(), "empty string"),
        (ModelNoneName(), "None"),
        (ModelNoConfig(), "no config"),
    ):
        with pytest.raises(ValueError, match="resolve tokenizer"):
            _resolve_tokenizer(stub, tokenizer=None)


def test_benchmark_results_save_creates_parent_directories(tmp_path):
    """R42 consistency: BenchmarkResults.save creates parents like
    ChannelMap.save and save_adapter_checkpoint do, so a first-time
    bench run with no ``results/`` directory does not crash."""
    deep = tmp_path / "x" / "y" / "z" / "out.json"
    r = BenchmarkResults(model_name="m", patched=False, context_lengths=[64])
    r.save(deep)
    assert deep.exists()
    loaded = BenchmarkResults.load(deep)
    assert loaded.model_name == "m"


def test_resolve_tokenizer_accepts_explicit_tokenizer():
    """When a tokenizer IS passed explicitly, _resolve_tokenizer must
    return it untouched even if the model has no resolvable
    _name_or_path - so users can always work around the empty-name
    rejection by supplying their own tokenizer."""
    from sofar.benchmarks.needle import _resolve_tokenizer

    class ModelEmptyName:
        config = type("c", (), {"_name_or_path": ""})

    sentinel = object()
    assert _resolve_tokenizer(ModelEmptyName(), tokenizer=sentinel) is sentinel


# ------------------------------------------------------------------
# Token-space builders (R9 — closes coverage gap on R8 fixes)
# ------------------------------------------------------------------


def test_build_haystack_tokens_returns_tensor_of_target_length():
    rng = random.Random(0)
    ids, expected = _build_haystack_tokens(
        tokens_target=512, needle_at=50, rng=rng, tokenizer=_StubTokenizer(),
    )
    assert isinstance(ids, torch.Tensor)
    assert ids.dtype == torch.long
    assert ids.shape[0] == 1
    assert ids.shape[1] == 512  # exactly the requested budget
    assert isinstance(expected, str) and expected.isdigit() and len(expected) == 6


def test_build_haystack_tokens_contains_needle_in_token_space():
    rng = random.Random(1)
    tok = _StubTokenizer()
    ids, expected = _build_haystack_tokens(
        tokens_target=400, needle_at=50, rng=rng, tokenizer=tok,
    )
    needle_text = NEEDLE_TEMPLATE.format(number=expected)
    needle_tok = tok.encode(needle_text)
    # Linear search for the needle subsequence in ids[0].
    flat = ids[0].tolist()
    found = any(
        flat[i : i + len(needle_tok)] == needle_tok
        for i in range(len(flat) - len(needle_tok) + 1)
    )
    assert found, "needle token sequence not present in built haystack"


def test_build_haystack_tokens_position_drifts_with_needle_at():
    """Higher needle_at must put the needle deeper into the prompt."""
    tok = _StubTokenizer()
    rng = random.Random(2)
    ids_early, num_early = _build_haystack_tokens(
        tokens_target=400, needle_at=10, rng=rng, tokenizer=tok,
    )
    rng = random.Random(2)  # reset so number is the same
    ids_late, num_late = _build_haystack_tokens(
        tokens_target=400, needle_at=80, rng=rng, tokenizer=tok,
    )
    assert num_early == num_late
    needle_tok = tok.encode(NEEDLE_TEMPLATE.format(number=num_early))

    def find_idx(flat: list[int]) -> int:
        for i in range(len(flat) - len(needle_tok) + 1):
            if flat[i : i + len(needle_tok)] == needle_tok:
                return i
        return -1

    idx_early = find_idx(ids_early[0].tolist())
    idx_late = find_idx(ids_late[0].tolist())
    assert idx_early >= 0 and idx_late >= 0
    assert idx_late > idx_early, (
        f"needle_at=80 should land later than needle_at=10; got {idx_early} vs {idx_late}"
    )


def test_build_haystack_tokens_raises_on_too_small_budget():
    """R9 L9-4: silent no-needle on absurd budgets is replaced with a loud error."""
    tok = _StubTokenizer()
    needle_len = len(tok.encode(NEEDLE_TEMPLATE.format(number="000000")))
    question_len = len(tok.encode(QUESTION_TEMPLATE))
    too_small = needle_len + question_len - 1
    with pytest.raises(ValueError, match="too small for needle suite"):
        _build_haystack_tokens(
            tokens_target=too_small, needle_at=50,
            rng=random.Random(0), tokenizer=tok,
        )


def test_multihop_build_tokens_contains_chain_and_question():
    rng = random.Random(3)
    tok = _StubTokenizer()
    ids, expected = multihop_build_tokens(512, rng, tok)
    assert isinstance(ids, torch.Tensor) and ids.dtype == torch.long
    assert ids.shape[0] == 1
    # Token count must not exceed the budget.
    assert ids.shape[1] <= 512
    # The expected answer's tokens must appear inside the prompt.
    expected_tok = tok.encode(expected)
    flat = ids[0].tolist()
    assert any(
        flat[i : i + len(expected_tok)] == expected_tok
        for i in range(len(flat) - len(expected_tok) + 1)
    ), "expected answer not found in token-space prompt"


def test_fidelity_build_tokens_marker_pair_is_token_aligned():
    """Marker / no-marker prompts must have identical TOKEN length so per-position
    alignment in compute_fidelity_score lines up the same logical positions."""
    tok = _StubTokenizer()
    with_ids = fidelity_build_tokens(256, with_marker=True, tokenizer=tok)
    without_ids = fidelity_build_tokens(256, with_marker=False, tokenizer=tok)
    assert with_ids.shape == without_ids.shape
    assert with_ids.shape[1] <= 256


def test_fidelity_build_tokens_does_not_exceed_budget():
    tok = _StubTokenizer()
    for n in (32, 128, 512, 2048):
        ids = fidelity_build_tokens(n, with_marker=True, tokenizer=tok)
        assert ids.shape[1] <= n, f"overflow at tokens_target={n}: got {ids.shape[1]}"
