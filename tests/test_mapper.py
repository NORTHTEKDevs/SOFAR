# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""Unit tests for sofar.mapper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sofar.mapper import (
    ChannelMap,
    LayerChannels,
    _detect_architecture,
    map_channels,
    score_channel,
)


def test_detect_architecture_gpt2(fake_gpt2):
    assert _detect_architecture(fake_gpt2) == "gpt2"


def test_map_channels_end_to_end(fake_gpt2):
    cm = map_channels(fake_gpt2, model_name="fake/gpt2-mini")

    assert cm.architecture == "gpt2"
    assert cm.num_layers == 3
    assert cm.d_model == 32
    assert cm.model_name == "fake/gpt2-mini"
    assert len(cm.layers) == 3

    for layer in cm.layers:
        # directions should be unit-norm rows
        norms = np.linalg.norm(layer.directions, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-4)
        # scores must be sorted descending and in [0, 1]
        assert (np.diff(layer.scores) <= 1e-6).all()
        assert layer.scores.max() <= 1.0 + 1e-6
        assert layer.scores.min() >= -1e-6
        # directions are (k, d_model) with d_model == 32
        assert layer.directions.shape[1] == 32


def test_map_channels_top_k(fake_gpt2):
    cm = map_channels(fake_gpt2, top_k=4)
    for layer in cm.layers:
        assert len(layer.scores) == 4
        assert layer.directions.shape[0] == 4


def test_channel_map_save_load_roundtrip(fake_gpt2, tmp_path: Path):
    cm = map_channels(fake_gpt2)
    out = tmp_path / "channels.json"
    cm.save(out)
    loaded = ChannelMap.load(out)

    assert loaded.architecture == cm.architecture
    assert loaded.num_layers == cm.num_layers
    assert loaded.d_model == cm.d_model
    for a, b in zip(cm.layers, loaded.layers):
        np.testing.assert_allclose(a.directions, b.directions, atol=1e-5)
        np.testing.assert_allclose(a.scores, b.scores, atol=1e-5)
        np.testing.assert_allclose(a.singular_values, b.singular_values, atol=1e-4)


def test_score_channel_default_shape():
    rng = np.random.default_rng(0)
    k = 16
    d_model = 32
    sv = np.abs(rng.standard_normal(k)).astype(np.float32)
    sv.sort()
    sv = sv[::-1]
    left = rng.standard_normal((d_model, k)).astype(np.float32)
    right = rng.standard_normal((k, 2 * d_model)).astype(np.float32)
    scores = score_channel(
        singular_values=sv, left_singular=left, right_singular=right,
        layer_idx=0, prev_left=None,
    )
    assert scores.shape == (k,)
    # v0.2.0 composite: clamped to [0, 1], non-negative.
    assert scores.min() >= 0.0
    assert scores.max() <= 1.0 + 1e-6


def test_score_channel_rewards_cross_layer_alignment():
    """Directions that align with the previous layer's top-k should score
    higher than directions that don't, holding singular values equal."""
    rng = np.random.default_rng(0)
    k = 8
    d_model = 16
    sv = np.ones(k, dtype=np.float32)  # identical sv -> only alignment matters
    left = rng.standard_normal((d_model, k)).astype(np.float32)
    right = rng.standard_normal((k, 2 * d_model)).astype(np.float32)

    # prev_left where the FIRST direction matches left[:,0] exactly,
    # other prev directions are random.
    prev_left = rng.standard_normal((d_model, k)).astype(np.float32)
    prev_left[:, 0] = left[:, 0]

    scores = score_channel(
        singular_values=sv, left_singular=left, right_singular=right,
        layer_idx=1, prev_left=prev_left,
    )
    # Direction 0 should score higher than direction k-1 (random alignment).
    assert scores[0] > scores[-1]


def test_layer_channels_top_k_does_not_mutate():
    layer = LayerChannels(
        layer_idx=0,
        directions=np.eye(5, dtype=np.float32),
        scores=np.array([0.9, 0.8, 0.5, 0.2, 0.1], dtype=np.float32),
        singular_values=np.array([5, 4, 3, 2, 1], dtype=np.float32),
    )
    top2 = layer.top_k(2)
    assert top2.directions.shape == (2, 5)
    assert top2.scores.tolist() == [pytest.approx(0.9), pytest.approx(0.8)]
    # original unchanged
    assert layer.directions.shape == (5, 5)


def test_layer_channels_equality_works_with_numpy_arrays():
    """R49: pre-R49 the default ``@dataclass __eq__`` compared numpy
    arrays element-wise, returning a bool array, then tried to combine
    the per-field results into a scalar - raising
    ``ValueError: truth value of an array with more than one element
    is ambiguous``. Custom ``__eq__`` using ``np.array_equal`` is
    scalar-safe."""
    a = LayerChannels(
        layer_idx=0,
        directions=np.eye(2, 8, dtype=np.float32),
        scores=np.array([0.9, 0.5], dtype=np.float32),
        singular_values=np.array([3.0, 1.5], dtype=np.float32),
    )
    b = LayerChannels(
        layer_idx=0,
        directions=np.eye(2, 8, dtype=np.float32),
        scores=np.array([0.9, 0.5], dtype=np.float32),
        singular_values=np.array([3.0, 1.5], dtype=np.float32),
    )
    c = LayerChannels(
        layer_idx=1,  # different layer_idx
        directions=np.eye(2, 8, dtype=np.float32),
        scores=np.array([0.9, 0.5], dtype=np.float32),
        singular_values=np.array([3.0, 1.5], dtype=np.float32),
    )
    assert a == b  # must NOT raise; must be True
    assert a != c
    assert (a == "not-a-LayerChannels") is False


def test_channel_map_equality_works_through_layers():
    """R49: ChannelMap equality must work despite holding a list of
    LayerChannels (each containing numpy arrays)."""
    layers_a = [
        LayerChannels(
            layer_idx=0,
            directions=np.eye(2, 8, dtype=np.float32),
            scores=np.array([0.9, 0.5], dtype=np.float32),
            singular_values=np.array([3.0, 1.5], dtype=np.float32),
        ),
    ]
    layers_b = [
        LayerChannels(
            layer_idx=0,
            directions=np.eye(2, 8, dtype=np.float32),
            scores=np.array([0.9, 0.5], dtype=np.float32),
            singular_values=np.array([3.0, 1.5], dtype=np.float32),
        ),
    ]
    cm_a = ChannelMap(
        model_name="x", architecture="gpt2", num_layers=1, d_model=8,
        layers=layers_a, created_at="t",
    )
    cm_b = ChannelMap(
        model_name="x", architecture="gpt2", num_layers=1, d_model=8,
        layers=layers_b, created_at="t",
    )
    cm_diff = ChannelMap(
        model_name="y", architecture="gpt2", num_layers=1, d_model=8,
        layers=layers_a, created_at="t",
    )
    assert cm_a == cm_b
    assert cm_a != cm_diff


def test_channel_map_save_creates_parent_directories(tmp_path: Path):
    """R42: ``ChannelMap.save`` used to fail with ``FileNotFoundError``
    when the parent directory did not yet exist (a fresh deploy with
    no ``results/`` would hit this on the first ``sofar map`` call).
    Match the parent-creation convention of save_adapter_checkpoint."""
    deep = tmp_path / "a" / "b" / "c" / "channels.json"
    cm = ChannelMap(model_name="x", architecture="gpt2", num_layers=0, d_model=8)
    cm.save(deep)  # must not raise
    assert deep.exists()
    loaded = ChannelMap.load(deep)
    assert loaded.architecture == "gpt2"


def test_layer_channels_top_k_rejects_negative():
    """R29: ``top_k(-1)`` used to silently drop the last direction via
    Python's ``directions[:-1]`` slice semantics, losing data when a
    caller typoed a flag like ``--top-k=-1``. Now negative ``k``
    raises a clear ValueError."""
    layer = LayerChannels(
        layer_idx=0,
        directions=np.eye(5, dtype=np.float32),
        scores=np.array([0.9, 0.8, 0.5, 0.2, 0.1], dtype=np.float32),
        singular_values=np.array([5, 4, 3, 2, 1], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="non-negative"):
        layer.top_k(-1)
    with pytest.raises(ValueError, match="non-negative"):
        layer.top_k(-99)
    # k=0 is still allowed (empty result), k>=available clamps.
    assert layer.top_k(0).directions.shape == (0, 5)
    assert layer.top_k(99).directions.shape == (5, 5)
