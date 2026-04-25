# CONFIDENTIAL - PATENT PENDING
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
# Copyright (c) 2026 Kristian Baer / NORTHTEKDevs / Northtek.io
"""
Signal Fidelity Benchmark
=========================

Measures how well information encoded early in the context window survives
to the model's late-context hidden states. Unlike retrieval-based tasks,
this probes the internal representation directly - we inject a known marker
at position 0 and compare the model's final-layer hidden states at the end
of context against a baseline run where the marker is absent.

The core metric is :func:`compute_fidelity_score` - a strategic research
decision left for the user.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from sofar.benchmarks import SuiteResult


_MARKER_SENTENCE = (
    "Important marker: the conversation topic is azure horizons. "
    "This marker determines the correct answer below. "
)

_FILLER = (
    "Transformers route information uniformly across the context window. "
    "Whales route their calls along the SOFAR waveguide to minimise loss. "
)

_PROBE = "\n\nThe conversation topic established earlier is"


# ---------------------------------------------------------------------------
# Fidelity score (STRATEGIC TODO)
# ---------------------------------------------------------------------------


def compute_fidelity_score(
    hidden_with_marker: np.ndarray,
    hidden_without_marker: np.ndarray,
    *,
    marker_embedding: np.ndarray | None = None,
) -> float:
    """Quantify how much of the early-context marker survives late in the model.

    .. warning::
        **STRATEGIC-TODO (research decision):** This is the headline metric
        SOFAR will be published against. The default implementation is a
        cosine-distance between marker/no-marker end-of-context hiddens,
        which is only an adequate first-pass. Replace with a principled
        fidelity formulation.

    Args:
        hidden_with_marker: ``(seq_len, d_model)`` last-layer hidden states
            from the run that included the marker.
        hidden_without_marker: ``(seq_len, d_model)`` from the control run
            where the marker was replaced by filler of equal length.
        marker_embedding: Optional ``(d_model,)`` embedding of the marker
            token(s). If provided, the metric should reward preservation of
            marker information specifically (not just any difference).

    Returns:
        Scalar in ``[0, 1]``. Higher = more of the early-context signal
        survives to the late hidden states.

    Research note - options:

    - **Cosine distance** between marker and no-marker end hiddens: cheap,
      measures *any* representational divergence but can be gamed (noise
      also diverges).
    - **Mutual-information lower bound** (InfoNCE between marker / no-marker
      hiddens at each position): principled, expensive, requires a
      contrastive head.
    - **Retrieval-weighted cosine** (multiply cosine by the decoder's
      probability of the correct probe answer): combines geometric and
      behavioural signal, which publishes well.
    - **Linear probe accuracy** (train a tiny classifier on the hiddens to
      recover marker identity): gold standard but adds training cost.
    - **Spectral leakage** (compare singular-value spectra of the two
      trajectories): novel and ties the benchmark back to the mapper's
      mathematics - elegant if it works.

    Any choice must return a single scalar in ``[0, 1]`` so the suite can
    aggregate across context lengths.
    """
    # ----- default placeholder: cosine similarity of end hiddens -----
    with_end = np.asarray(hidden_with_marker[-1], dtype=np.float32)
    without_end = np.asarray(hidden_without_marker[-1], dtype=np.float32)
    with_norm = float(np.linalg.norm(with_end))
    without_norm = float(np.linalg.norm(without_end))
    # If either hidden is a near-zero vector the cosine is ill-defined;
    # report 0.0 (no detectable marker signal) rather than a bogus 0.5.
    if with_norm < 1e-6 or without_norm < 1e-6:
        return 0.0
    w = with_end / with_norm
    wo = without_end / without_norm
    cos = float(np.clip(float(np.dot(w, wo)), -1.0, 1.0))
    # Reward preservation of difference: lower cosine = more of the marker
    # is expressed -> higher fidelity (naive inverse mapping).
    return float(1.0 - (cos + 1) / 2)


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def _build_prompt(
    tokens_target: int, with_marker: bool
) -> str:
    """Build a prompt of approx ``tokens_target`` tokens, w/ or w/o marker."""
    chars_target = max(tokens_target, 32) * 4
    head = _MARKER_SENTENCE if with_marker else _FILLER[: len(_MARKER_SENTENCE)]
    filler_needed = max(0, chars_target - len(head) - len(_PROBE))
    reps = filler_needed // len(_FILLER) + 1
    body = (_FILLER * reps)[:filler_needed]
    return head + body + _PROBE


@torch.no_grad()
def _hidden_states_for(
    model: Any, tokenizer: Any, prompt: str, context_length: int
) -> np.ndarray:
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=context_length
    )
    inputs = {k: v.to(next(model.parameters()).device) for k, v in inputs.items()}
    out = model(**inputs, output_hidden_states=True, return_dict=True)
    last_hidden = out.hidden_states[-1]  # (1, T, d_model)
    return last_hidden[0].float().cpu().numpy()


def run_fidelity(
    *,
    model: Any,
    tokenizer: Any | None,
    context_lengths: list[int],
    patched: bool,
    model_name: str,
    seed: int,
    samples: int | None = None,  # accepted for API uniformity; fidelity is deterministic
) -> "SuiteResult":
    del samples
    from sofar.benchmarks import SuiteResult
    from sofar.benchmarks.needle import _resolve_tokenizer

    del seed  # deterministic prompts
    tok = _resolve_tokenizer(model, tokenizer)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    model.eval()

    per_length: dict[int, float] = {}
    for length in context_lengths:
        with_prompt = _build_prompt(length, with_marker=True)
        without_prompt = _build_prompt(length, with_marker=False)
        h_with = _hidden_states_for(model, tok, with_prompt, length)
        h_wo = _hidden_states_for(model, tok, without_prompt, length)
        per_length[length] = compute_fidelity_score(h_with, h_wo)

    return SuiteResult(
        suite="fidelity",
        model_name=model_name,
        patched=patched,
        per_length=per_length,
        notes="End-of-context divergence between marker and no-marker runs.",
    )
