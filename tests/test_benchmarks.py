# CONFIDENTIAL - PATENT PENDING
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

from sofar.benchmarks import (
    BenchmarkResults,
    SuiteResult,
    compute_fidelity_score,
    run_benchmark,
)
from sofar.benchmarks.needle import _build_haystack, _generate_magic_number
from sofar.benchmarks.multihop import _build_chain, _build_prompt
from sofar.benchmarks.fidelity import _build_prompt as fidelity_prompt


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
