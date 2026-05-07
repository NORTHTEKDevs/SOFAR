# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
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

    def __post_init__(self) -> None:
        # Normalise keys to int so lookups succeed after a JSON round-trip
        # (JSON only stores string keys). Silently tolerates already-int
        # keys for in-process construction.
        if self.per_length:
            self.per_length = {int(k): float(v) for k, v in self.per_length.items()}

    def accuracy_at(self, context_length: int) -> float:
        """Return the suite's metric at ``context_length``. 0.0 if absent."""
        return float(self.per_length.get(int(context_length), 0.0))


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
        """Write the JSON serialisation of these results to ``path``.

        Creates parent directories as needed so first-time benchmark
        runs do not fail when ``results/`` does not yet exist; matches
        the parent-creation convention of ChannelMap.save and
        save_adapter_checkpoint (R42 consistency fix).
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_json(), indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "BenchmarkResults":
        """Reload a :class:`BenchmarkResults` previously saved with :meth:`save`.

        Coerces JSON string keys on ``per_length`` back to int so
        :meth:`accuracy_at` and downstream consumers see the same key type
        the in-memory object originally used.
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        suites: dict[str, SuiteResult] = {}
        for name, data in (raw.get("suites") or {}).items():
            # SuiteResult.__post_init__ coerces per_length keys/values; pass
            # raw dict and let it handle the JSON-string-key conversion.
            suites[name] = SuiteResult(
                suite=data["suite"],
                model_name=data["model_name"],
                patched=bool(data.get("patched", False)),
                per_length=data.get("per_length", {}),
                notes=data.get("notes", ""),
            )
        return cls(
            model_name=raw["model_name"],
            patched=bool(raw.get("patched", False)),
            context_lengths=[int(x) for x in raw.get("context_lengths", [])],
            suites=suites,
            created_at=raw.get("created_at", ""),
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
    samples: int | None = None,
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
        samples: Number of samples per (context_length x needle_position).
            Defaults vary by suite (needle / multihop: 16). For publishable
            results use at least 32; the default is tuned for fast iteration,
            not statistical significance.

    Returns:
        :class:`BenchmarkResults` with per-suite, per-length metrics.
    """
    if any(L <= 0 for L in (context_lengths or [])):
        raise ValueError("context_lengths must all be positive")
    if samples is not None and samples <= 0:
        raise ValueError(f"samples must be positive when set, got {samples}")

    lengths = context_lengths or [4096, 16384]
    suites = [suite] if isinstance(suite, str) else list(suite)
    if patched is None:
        patched = hasattr(model, "sofar_adapters")
    resolved_name = (
        model_name
        or getattr(getattr(model, "config", None), "_name_or_path", None)
        or "unknown"
    )

    results = BenchmarkResults(
        model_name=resolved_name, patched=bool(patched), context_lengths=lengths
    )
    for name in suites:
        fn = _SUITE_DISPATCH.get(name)
        if fn is None:
            raise ValueError(
                f"unknown suite '{name}'; expected one of "
                f"{list(_SUITE_DISPATCH)}"
            )
        kwargs = dict(
            model=model,
            tokenizer=tokenizer,
            context_lengths=lengths,
            patched=bool(patched),
            model_name=results.model_name,
            seed=seed,
        )
        if samples is not None:
            kwargs["samples"] = samples
        results.suites[name] = fn(**kwargs)
    return results


__all__ = [
    "SuiteResult",
    "BenchmarkResults",
    "run_benchmark",
    "compute_fidelity_score",
]
