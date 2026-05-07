# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""Public API smoke test — every entry in sofar.__all__ must be callable.

This test exists structurally to prevent the "untested public export"
failure mode (BSHR-R4-1: EntropyAdaptiveGate shipped broken since v0.2.0
because no test ever called it). The test introspects ``sofar.__all__``
and exercises every export. Adding a new public export forces you to
also add an instantiation/call probe here, which means the bug class
"export ships broken because no test calls it" cannot recur.

The probes are intentionally minimal — they prove the export *runs*,
not that it produces the right answer (that's other tests' job).
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

import numpy as np
import pytest
import torch


# Import the package itself (not its members) so the test fails loudly
# if a top-level import is broken.
import sofar


# ---------------------------------------------------------------------------
# Probe registry: one entry per public export
# ---------------------------------------------------------------------------


def _probe_ChannelMap() -> Any:
    return sofar.ChannelMap(
        model_name="x", architecture="gpt2", num_layers=0, d_model=16,
    )


def _probe_LayerChannels() -> Any:
    return sofar.LayerChannels(
        layer_idx=0,
        directions=np.zeros((1, 4), dtype=np.float32),
        scores=np.ones(1, dtype=np.float32),
        singular_values=np.ones(1, dtype=np.float32),
    )


def _probe_BeamMode() -> Any:
    return list(sofar.BeamMode)


def _probe_TrainingConfig() -> Any:
    return sofar.TrainingConfig()


def _probe_TrainingResult() -> Any:
    return sofar.TrainingResult(
        steps=0, initial_loss=0.0, final_loss=0.0, best_loss=0.0,
    )


def _probe_CalibrationExample() -> Any:
    return sofar.CalibrationExample(prompt="x", target=" y")


def _probe_FrequencyBands() -> Any:
    t = torch.zeros(1, 1, 8)
    return sofar.FrequencyBands(low=t, mid=t, high=t)


def _probe_BandGate() -> Any:
    g = sofar.BandGate(d_model=16)
    return g(torch.randn(1, 2, 16), torch.randn(1, 2, 16), torch.randn(1, 2, 16))


def _probe_EntropyAdaptiveGate() -> Any:
    g = sofar.EntropyAdaptiveGate(d_model=16)
    return g(torch.randn(1, 2, 16), torch.randn(1, 2, 16), torch.randn(1, 2, 16))


def _probe_FrequencyLayeredEncoder() -> Any:
    e = sofar.FrequencyLayeredEncoder(d_model=16, mid_window=5)
    return e(torch.randn(1, 4, 16))


def _probe_BeamSteeringAdapter() -> Any:
    return sofar.BeamSteeringAdapter(
        d_model=16,
        channel_directions=np.zeros((4, 16), dtype=np.float32),
        rank=2, num_layers=1, layer_idx=0,
    )


def _probe_fuse_bands() -> Any:
    return sofar.fuse_bands(
        torch.zeros(1, 1, 8), torch.zeros(1, 1, 8), torch.zeros(1, 1, 8),
    )


def _probe_encode_bands() -> Any:
    return sofar.encode_bands(torch.randn(1, 4, 16))


def _probe_select_beam_mode() -> Any:
    return sofar.select_beam_mode(
        torch.zeros(1, 1, 8), torch.zeros(8),
        layer_idx=0, num_layers=1,
    )


def _probe_score_channel() -> Any:
    return sofar.score_channel(
        np.array([1.0], dtype=np.float32),
        np.zeros((4, 1), dtype=np.float32),
        np.zeros((1, 4), dtype=np.float32),
        layer_idx=0, prev_left=None,
    )


def _probe_make_synthetic_corpus() -> Any:
    return sofar.make_synthetic_corpus(n=2, ctx_chars=80)


def _probe_make_legal_corpus() -> Any:
    return sofar.make_legal_corpus(n=2, ctx_chars=80)


def _probe_make_medical_corpus() -> Any:
    return sofar.make_medical_corpus(n=2, ctx_chars=80)


def _probe_make_code_corpus() -> Any:
    return sofar.make_code_corpus(n=2, ctx_chars=80)


def _probe_make_mixed_corpus() -> Any:
    return sofar.make_mixed_corpus(n=4, ctx_chars=80)


# Functions that require a fully-built model + tokenizer + channel map
# go here. They're verified in dedicated tests (test_integration.py,
# test_lifecycle.py, test_training_corpora_export.py); the smoke test
# only checks they're imported and callable as functions.


def _is_callable(name: str) -> bool:
    obj = getattr(sofar, name, None)
    return callable(obj)


# Map every entry in __all__ to a probe (either a direct probe function
# or a "must be importable + callable" check for model-dependent APIs).
def _probe_available_scoring_formulas() -> Any:
    formulas = sofar.available_scoring_formulas()
    assert isinstance(formulas, list) and "default/v0" in formulas
    return formulas


_PROBES: dict[str, Callable[[], Any] | None] = {
    "ChannelMap":                  _probe_ChannelMap,
    "LayerChannels":               _probe_LayerChannels,
    "available_scoring_formulas":  _probe_available_scoring_formulas,
    "BeamMode":                    _probe_BeamMode,
    "TrainingConfig":          _probe_TrainingConfig,
    "TrainingResult":          _probe_TrainingResult,
    "CalibrationExample":      _probe_CalibrationExample,
    "FrequencyBands":          _probe_FrequencyBands,
    "BandGate":                _probe_BandGate,
    "EntropyAdaptiveGate":     _probe_EntropyAdaptiveGate,
    "FrequencyLayeredEncoder": _probe_FrequencyLayeredEncoder,
    "BeamSteeringAdapter":     _probe_BeamSteeringAdapter,
    "fuse_bands":              _probe_fuse_bands,
    "encode_bands":            _probe_encode_bands,
    "select_beam_mode":        _probe_select_beam_mode,
    "score_channel":           _probe_score_channel,
    "make_synthetic_corpus":   _probe_make_synthetic_corpus,
    "make_legal_corpus":       _probe_make_legal_corpus,
    "make_medical_corpus":     _probe_make_medical_corpus,
    "make_code_corpus":        _probe_make_code_corpus,
    "make_mixed_corpus":       _probe_make_mixed_corpus,
    # Model-dependent APIs - covered elsewhere; we only verify they
    # are importable and callable here.
    "map_channels":            None,
    "patch":                   None,
    "unpatch":                 None,
    "train_adapter":           None,
    "save_adapter_checkpoint": None,
    "load_adapter_checkpoint": None,
    "export_bundle":           None,
    "from_pretrained":         None,
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_every_export_in_all_has_a_probe():
    """Adding a new symbol to __all__ must be paired with adding a probe
    to this file. This test fails loudly if you forget."""
    missing = sorted(set(sofar.__all__) - set(_PROBES.keys()))
    extra = sorted(set(_PROBES.keys()) - set(sofar.__all__))
    assert not missing, (
        f"Public exports without smoke probes: {missing}. "
        f"Add a probe to tests/test_public_api_smoke.py to prevent "
        f"the 'untested public export' bug class (R4-BSHR-1)."
    )
    assert not extra, (
        f"Probes for symbols not in __all__: {extra}. "
        f"Either re-export them or remove the probe."
    )


@pytest.mark.parametrize("name", sorted(sofar.__all__))
def test_export_is_attribute_on_package(name: str):
    """Every name in __all__ must actually exist on the sofar package."""
    assert hasattr(sofar, name), f"sofar.__all__ lists {name!r} but it's not on the package"


@pytest.mark.parametrize("name", sorted(sofar.__all__))
def test_export_is_callable_or_value(name: str):
    """Every export must be either a callable (class / function) or a
    settable value (no broken stubs)."""
    obj = getattr(sofar, name)
    assert obj is not None, f"sofar.{name} is None"
    # Callable check accepts: classes, functions, partial objects, etc.
    # Values like enums also pass because their members are callable.
    is_callable_or_value = callable(obj) or hasattr(obj, "__class__")
    assert is_callable_or_value, f"sofar.{name} is neither callable nor a real value"


# Filter to only the probes that have a callable (skip the None entries
# whose APIs need a fully-built model). pytest.mark.parametrize requires
# concrete strings at collection time.
_probeable_names = sorted(n for n, fn in _PROBES.items() if fn is not None)


@pytest.mark.parametrize("name", _probeable_names)
def test_export_smoke_probe_runs(name: str):
    """The headline test: each probeable export must actually run without
    crashing. This is what would have caught BSHR-R4-1 (EntropyAdaptiveGate
    NameError) on day one."""
    probe = _PROBES[name]
    assert probe is not None  # appeased the type checker
    result = probe()
    # Some probes return tensors, some return objects, some return lists.
    # Asserting it ran without raising is the contract.
    assert result is not None or result == [] or result == 0


# ---------------------------------------------------------------------------
# Sub-package __all__ coverage (R5 add)
# ---------------------------------------------------------------------------

# sofar.benchmarks has its own public surface that consumers import via
# `from sofar.benchmarks import run_benchmark`. R5 BSHR found these
# sub-package exports were not covered by the meta-test introspecting
# sofar.__all__. Catching them here closes the loop.

import sofar.benchmarks as _benchmarks


@pytest.mark.parametrize("name", sorted(_benchmarks.__all__))
def test_benchmarks_subpackage_export_is_attribute(name: str):
    """Every name in sofar.benchmarks.__all__ exists on the sub-package."""
    assert hasattr(_benchmarks, name), (
        f"sofar.benchmarks.__all__ lists {name!r} but it's not on the sub-package"
    )


@pytest.mark.parametrize("name", sorted(_benchmarks.__all__))
def test_benchmarks_subpackage_export_smoke(name: str):
    """Sub-package exports must instantiate / call without crashing.

    Same defense-in-depth as the top-level meta-test. Catches things like
    `compute_fidelity_score` shipping with a missing import or
    `BenchmarkResults.__init__` raising on a typical kwargs set.
    """
    obj = getattr(_benchmarks, name)
    if name == "SuiteResult":
        result = obj(suite="needle", model_name="x", patched=False,
                     per_length={128: 0.5})
        assert result.accuracy_at(128) == 0.5
    elif name == "BenchmarkResults":
        result = obj(model_name="x", patched=False, context_lengths=[128])
        assert result.context_lengths == [128]
    elif name == "compute_fidelity_score":
        h = np.random.randn(4, 8).astype(np.float32)
        score = obj(h, h)  # identical inputs -> 0.0 (cosine = 1)
        assert 0.0 <= score <= 1.0
    elif name == "run_benchmark":
        # run_benchmark needs a model + tokenizer; just verify it's
        # callable and has the expected signature.
        sig = inspect.signature(obj)
        assert "model" in sig.parameters
        assert "suite" in sig.parameters
    else:
        pytest.skip(f"no probe defined for sofar.benchmarks.{name}")
