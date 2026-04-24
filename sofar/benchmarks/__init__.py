# CONFIDENTIAL - PATENT PENDING
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
# Copyright (c) 2026 Kristian Baer / NORTHTEKDevs / Northtek.io
"""SOFAR benchmark suite: long-context coherence evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sofar.benchmarks.needle import run_needle
from sofar.benchmarks.multihop import run_multihop
from sofar.benchmarks.fidelity import run_fidelity, compute_fidelity_score


@dataclass
class SuiteResult:
    """Results from a single benchmark suite."""

    suite: str
    model_name: str
    patched: bool
    per_length: dict[int, float] = field(default_factory=dict)
    notes: str = ""

    def accuracy_at(self, context_length: int) -> float:
        """Return the suite's metric at ``context_length``. 0.0 if absent."""
        return float(self.per_length.get(context_length, 0.0))


@dataclass
class BenchmarkResults:
    """Aggregate results across suites for one model configuration."""

    model_name: str
    patched: bool
    context_lengths: list[int]
    suites: dict[str, SuiteResult] = field(default_factory=dict)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def accuracy_at(self, context_length: int, suite: str = "needle") -> float:
        """Convenience accessor for the primary metric."""
        if suite not in self.suites:
            return 0.0
        return self.suites[suite].accuracy_at(context_length)

    def to_json(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "patched": self.patched,
            "context_lengths": self.context_lengths,
            "created_at": self.created_at,
            "suites": {name: asdict(s) for name, s in self.suites.items()},
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_json(), indent=2), encoding="utf-8"
        )


_SUITE_DISPATCH = {
    "needle": run_needle,
    "multihop": run_multihop,
    "fidelity": run_fidelity,
}


def run_benchmark(
    model: Any,
    *,
    suite: str | list[str] = "needle",
    context_lengths: list[int] | None = None,
    tokenizer: Any | None = None,
    patched: bool | None = None,
    model_name: str | None = None,
    seed: int = 0,
) -> BenchmarkResults:
    """Run one or more benchmark suites against ``model``.

    Args:
        model: A HuggingFace causal-LM (possibly SOFAR-patched).
        suite: Suite name or list of names. Options: needle, multihop, fidelity.
        context_lengths: Token budgets to evaluate. Defaults to [4096, 16384].
        tokenizer: HuggingFace tokenizer. If None, uses the model's default.
        patched: Whether ``model`` has SOFAR adapters. Auto-detected if None.
        model_name: Optional label override.
        seed: RNG seed for deterministic data generation.

    Returns:
        :class:`BenchmarkResults` with per-suite, per-length metrics.
    """
    lengths = context_lengths or [4096, 16384]
    suites = [suite] if isinstance(suite, str) else list(suite)
    if patched is None:
        patched = hasattr(model, "sofar_adapters")
    name = (
        model_name
        or getattr(getattr(model, "config", None), "_name_or_path", None)
        or "unknown"
    )

    results = BenchmarkResults(
        model_name=name, patched=bool(patched), context_lengths=lengths
    )
    for name in suites:
        fn = _SUITE_DISPATCH.get(name)
        if fn is None:
            raise ValueError(
                f"unknown suite '{name}'; expected one of "
                f"{list(_SUITE_DISPATCH)}"
            )
        results.suites[name] = fn(
            model=model,
            tokenizer=tokenizer,
            context_lengths=lengths,
            patched=bool(patched),
            model_name=results.model_name,
            seed=seed,
        )
    return results


__all__ = [
    "SuiteResult",
    "BenchmarkResults",
    "run_benchmark",
    "compute_fidelity_score",
]
