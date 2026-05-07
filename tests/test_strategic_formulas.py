# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""Monotonicity and boundary tests for the strategic-TODO formulas.

R8 audit finding HIGH-2: the strategic-TODO formula constants
(score_channel weights, beam-mode thresholds, fidelity tau) had no
empirical validation. These tests don't validate the constants against
any benchmark, but they DO lock in the structural properties every
formula must hold (bounded outputs, sane behaviour at edge inputs,
formula registry round-trips). If a future contributor swaps the
default profile or adds a new formula, this suite forces the change to
honour the contract that downstream consumers depend on.
"""

from __future__ import annotations

import numpy as np
import pytest

from sofar.benchmarks.fidelity import compute_fidelity_score
from sofar.mapper import (
    ChannelMap,
    LayerChannels,
    available_scoring_formulas,
    score_channel,
)


# ---------------------------------------------------------------------------
# score_channel — formula registry + bounded output + monotonicity
# ---------------------------------------------------------------------------


def _fake_svd(d_model: int = 16, k: int = 8, seed: int = 0):
    """Synthesize a deterministic (U, S, Vt) trio for score_channel input."""
    rng = np.random.default_rng(seed)
    sv = np.linspace(10.0, 0.1, k).astype(np.float32)  # strictly decreasing
    left = rng.standard_normal((d_model, k)).astype(np.float32)
    right = rng.standard_normal((k, d_model * 4)).astype(np.float32)
    return sv, left, right


@pytest.mark.parametrize("formula", [
    "default/v0", "variance-only", "alignment-only",
    "entropy-only", "uniform",
])
def test_score_channel_bounded_to_unit_interval(formula: str):
    sv, left, right = _fake_svd()
    scores = score_channel(
        singular_values=sv, left_singular=left, right_singular=right,
        layer_idx=0, prev_left=None, formula=formula,
    )
    assert scores.shape == sv.shape
    assert (scores >= 0.0).all()
    assert (scores <= 1.0 + 1e-6).all()


def test_score_channel_variance_only_is_monotonic_in_sv():
    """For the variance-only profile, scores must be strictly decreasing
    in the singular value order (largest sv -> highest score)."""
    sv, left, right = _fake_svd()
    scores = score_channel(
        singular_values=sv, left_singular=left, right_singular=right,
        layer_idx=0, prev_left=None, formula="variance-only",
    )
    # sv is strictly decreasing; variance-only must preserve that ordering.
    assert np.all(np.diff(scores) <= 1e-6), (
        f"variance-only scores not monotonic: {scores}"
    )


def test_score_channel_unknown_formula_raises():
    sv, left, right = _fake_svd()
    with pytest.raises(ValueError, match="unknown scoring formula"):
        score_channel(
            singular_values=sv, left_singular=left, right_singular=right,
            layer_idx=0, prev_left=None, formula="not-a-real-formula",
        )


def test_score_channel_alignment_only_layer_zero_is_neutral():
    """At layer 0 there is no prev_left, so alignment-only must return the
    neutral 0.5 fallback (which after max-norm becomes 1.0). The key
    structural property: every direction gets the SAME score, so ranking
    is determined entirely by tie-breaking, not signal."""
    sv, left, right = _fake_svd()
    scores = score_channel(
        singular_values=sv, left_singular=left, right_singular=right,
        layer_idx=0, prev_left=None, formula="alignment-only",
    )
    # All elements equal (modulo float noise) before the downstream
    # max-normalisation outside this function.
    assert np.allclose(scores, scores[0])


def test_score_channel_uniform_is_average_of_terms():
    """The uniform profile (1/3, 1/3, 1/3) must lie in the convex hull of
    the three single-term profiles for the SAME inputs."""
    sv, left, right = _fake_svd()
    prev = np.random.default_rng(7).standard_normal((16, 8)).astype(np.float32)
    s_var = score_channel(
        singular_values=sv, left_singular=left, right_singular=right,
        layer_idx=1, prev_left=prev, formula="variance-only",
    )
    s_ent = score_channel(
        singular_values=sv, left_singular=left, right_singular=right,
        layer_idx=1, prev_left=prev, formula="entropy-only",
    )
    s_align = score_channel(
        singular_values=sv, left_singular=left, right_singular=right,
        layer_idx=1, prev_left=prev, formula="alignment-only",
    )
    s_uniform = score_channel(
        singular_values=sv, left_singular=left, right_singular=right,
        layer_idx=1, prev_left=prev, formula="uniform",
    )
    # Each per-direction value of s_uniform must lie within [min, max]
    # of the three single-term outputs (clip to [0,1] does not break this).
    lo = np.minimum(np.minimum(s_var, s_ent), s_align)
    hi = np.maximum(np.maximum(s_var, s_ent), s_align)
    assert ((s_uniform >= lo - 1e-6) & (s_uniform <= hi + 1e-6)).all()


def test_available_scoring_formulas_round_trips():
    """Every name reported by available_scoring_formulas() must be a valid
    argument to score_channel."""
    sv, left, right = _fake_svd()
    for name in available_scoring_formulas():
        # Must not raise.
        score_channel(
            singular_values=sv, left_singular=left, right_singular=right,
            layer_idx=0, prev_left=None, formula=name,
        )


def test_channel_map_scoring_formula_persists_through_save_load(tmp_path):
    """The formula name must survive ChannelMap.save / load round-trips so
    a ChannelMap is self-describing about which weights produced it."""
    cm = ChannelMap(
        model_name="dummy", architecture="gpt2",
        num_layers=1, d_model=8,
        layers=[LayerChannels(
            layer_idx=0,
            directions=np.eye(2, 8, dtype=np.float32),
            scores=np.array([0.9, 0.5], dtype=np.float32),
            singular_values=np.array([3.0, 1.5], dtype=np.float32),
        )],
        scoring_formula="alignment-only",
    )
    p = tmp_path / "cm.json"
    cm.save(p)
    loaded = ChannelMap.load(p)
    assert loaded.scoring_formula == "alignment-only"


# ---------------------------------------------------------------------------
# compute_fidelity_score — boundary structure
# ---------------------------------------------------------------------------


def test_fidelity_score_d_model_mismatch_raises():
    h_a = np.zeros((4, 16), dtype=np.float32)
    h_b = np.zeros((4, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="d_model"):
        compute_fidelity_score(h_a, h_b)


def test_fidelity_score_seq_one_returns_in_unit_interval():
    """Edge case: seq_len = 1 (autoregressive single-token call). The
    weighted-cosine math should not divide by zero."""
    rng = np.random.default_rng(0)
    h_a = rng.standard_normal((1, 16)).astype(np.float32)
    h_b = rng.standard_normal((1, 16)).astype(np.float32)
    score = compute_fidelity_score(h_a, h_b)
    assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Degenerate-input sanitisation (R10 L10-4)
# ---------------------------------------------------------------------------


def test_score_channel_handles_inf_singular_values():
    """A degenerate model (e.g. exploded weights) can yield inf singular
    values; the scoring pipeline must NOT propagate inf/NaN out where it
    will silently corrupt the patched model's logits."""
    from sofar.mapper import _normalise_and_sort

    # Direct probe of the normalisation/sort step that sees the raw scores.
    directions = np.eye(4, 8, dtype=np.float32)
    scores_inf = np.array([np.inf, 1.0, 0.5, 0.1], dtype=np.float32)
    sv = np.array([10.0, 5.0, 2.0, 1.0], dtype=np.float32)
    _, out_scores, _ = _normalise_and_sort(directions, scores_inf, sv)
    assert np.isfinite(out_scores).all(), (
        f"non-finite scores leaked through normaliser: {out_scores}"
    )
    assert (out_scores >= 0.0).all() and (out_scores <= 1.0).all()


def test_score_channel_handles_nan_singular_values():
    from sofar.mapper import _normalise_and_sort

    directions = np.eye(4, 8, dtype=np.float32)
    scores_nan = np.array([np.nan, 1.0, 0.5, 0.1], dtype=np.float32)
    sv = np.array([10.0, 5.0, 2.0, 1.0], dtype=np.float32)
    _, out_scores, _ = _normalise_and_sort(directions, scores_nan, sv)
    assert np.isfinite(out_scores).all()
    # The NaN entry should have been replaced with 0.0 (no-signal direction).
    assert 0.0 in out_scores


def test_normalise_and_sort_sanitises_inf_directions():
    """R14 R14-2: an inf row in directions used to produce a NaN unit
    vector via inf/inf, which then poisoned the BeamSteeringAdapter's
    channel_directions buffer and produced NaN logits at inference
    time. Now non-finite values are replaced with zeros BEFORE the
    norm computation."""
    from sofar.mapper import _normalise_and_sort

    directions = np.eye(4, 8, dtype=np.float32)
    directions[0, 0] = np.inf
    directions[1, 3] = np.nan
    scores = np.array([0.9, 0.5, 0.3, 0.1], dtype=np.float32)
    sv = np.array([5.0, 3.0, 2.0, 1.0], dtype=np.float32)
    out_dirs, _, _ = _normalise_and_sort(directions, scores, sv)
    assert np.isfinite(out_dirs).all(), (
        f"non-finite leaked through direction normaliser: {out_dirs}"
    )


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf, np.nan])
def test_score_channel_direct_call_sanitises_degenerate_sv(bad_value):
    """R11: score_channel is a public export. Direct callers must never
    receive NaN/inf even when the singular-value vector is degenerate;
    the sanitisation must live INSIDE score_channel, not just inside
    the map_channels pipeline."""
    sv, left, right = _fake_svd()
    sv = sv.copy()
    sv[0] = bad_value
    out = score_channel(
        singular_values=sv, left_singular=left, right_singular=right,
        layer_idx=0, prev_left=None, formula="default/v0",
    )
    assert np.isfinite(out).all(), (
        f"score_channel leaked non-finite for sv[0]={bad_value}: {out}"
    )
    assert (out >= 0.0).all() and (out <= 1.0).all()


def test_channel_map_load_rejects_malformed_types(tmp_path):
    """R11: a corrupt ChannelMap JSON with the wrong field types (e.g.
    ``num_layers="two"``) must fail loudly at load time rather than
    seeping the str into a place that expects int and producing a
    cryptic TypeError later."""
    import json

    p = tmp_path / "bad.json"
    p.write_text(json.dumps({
        "model_name": None,
        "architecture": 1,
        "num_layers": "two",  # wrong: should be int
        "d_model": "big",     # wrong: should be int
        "layers": [],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="malformed fields"):
        ChannelMap.load(p)


def test_channel_map_load_rejects_missing_required_keys(tmp_path):
    """R11: missing 'layers' key shouldn't silently produce a ChannelMap
    with zero layers (the iterator over ``raw["layers"]`` raises KeyError
    today, which is fine - lock that behaviour in)."""
    import json

    p = tmp_path / "missing.json"
    p.write_text(json.dumps({
        "model_name": "x",
        "architecture": "gpt2",
        "num_layers": 0,
        "d_model": 8,
    }), encoding="utf-8")
    with pytest.raises((KeyError, ValueError)):
        ChannelMap.load(p)
