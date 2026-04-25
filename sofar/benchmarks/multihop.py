# CONFIDENTIAL - PATENT PENDING
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
# Copyright (c) 2026 Kristian Baer / NORTHTEKDevs / Northtek.io
"""
Multi-Hop Reasoning Benchmark
=============================

Builds chains of dependent facts (``A is friend of B``, ``B works at C``,
``C is located in D``) scattered across a long context and asks a question
requiring 2-3 hops. Measures how well the model can stitch distant facts
together when the chain spans a long context.
"""

from __future__ import annotations

import random
import string
from typing import Any, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sofar.benchmarks import SuiteResult


_FIRST_NAMES = [
    "Aria", "Blake", "Cara", "Dash", "Ember", "Finn", "Gale", "Huxley",
    "Indra", "Jove", "Kira", "Lux", "Mira", "Nyx", "Onyx", "Pyre",
]
_COMPANIES = [
    "Quartzline", "Helicite", "Altasound", "Meridian", "Polaris",
    "Blackscale", "Orbcast", "Deepkin", "Frostworks", "Saltedge",
]
_CITIES = [
    "Juneau", "Valparaíso", "Nuuk", "Reykjavík", "Hobart",
    "Osaka", "Dakar", "Bergen", "Cusco", "Darwin",
]


def _sample_name(rng: random.Random) -> str:
    suffix = "".join(rng.choices(string.ascii_uppercase, k=2))
    return f"{rng.choice(_FIRST_NAMES)}-{suffix}"


def _build_chain(rng: random.Random) -> tuple[list[str], dict[str, str]]:
    """Return (sentences, expected_answer_map) for one fact chain."""
    a, b = _sample_name(rng), _sample_name(rng)
    company = rng.choice(_COMPANIES)
    city = rng.choice(_CITIES)
    chain = [
        f"{a} works closely with {b} on several cross-border projects.",
        f"{b} is employed by {company}, a firm well regarded in its sector.",
        f"{company}'s only office is located in {city}.",
    ]
    answers = {
        f"Which city does {a}'s collaborator work in?": city,
        f"What company employs {b}?": company,
    }
    return chain, answers


def _build_prompt(
    tokens_target: int, rng: random.Random
) -> tuple[str, str]:
    """Return (prompt, expected_answer)."""
    chain, answer_map = _build_chain(rng)
    question, expected = rng.choice(list(answer_map.items()))

    filler_unit = (
        "This paragraph is filler text designed to push the useful facts "
        "far apart in the context window so the model must route signal "
        "across long distances. It does not contain any useful information. "
    )
    sentences = chain.copy()
    # Interleave each chain sentence with filler units
    target_chars = max(tokens_target, 64) * 4
    total_chars = sum(len(s) for s in sentences)
    remaining = max(0, target_chars - total_chars - len(question))
    filler_between = remaining // (len(sentences) + 1)

    parts: list[str] = []
    for s in sentences:
        parts.append((filler_unit * (filler_between // len(filler_unit) + 1))[:filler_between])
        parts.append(s + " ")
    parts.append((filler_unit * (filler_between // len(filler_unit) + 1))[:filler_between])
    parts.append(f"\n\nQuestion: {question}\nAnswer:")
    return "".join(parts), expected


@torch.no_grad()
def _score_one(
    model: Any,
    tokenizer: Any,
    context_length: int,
    rng: random.Random,
    *,
    samples: int = 16,
) -> float:
    hits = 0
    for _ in range(samples):
        prompt, expected = _build_prompt(context_length, rng)
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=context_length,
        )
        inputs = {
            k: v.to(next(model.parameters()).device) for k, v in inputs.items()
        }
        generated = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
                if tokenizer.eos_token_id is not None else 0,
        )
        new_tokens = generated[0, inputs["input_ids"].shape[1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
        if expected.lower() in answer.lower():
            hits += 1
    return hits / samples


def run_multihop(
    *,
    model: Any,
    tokenizer: Any | None,
    context_lengths: list[int],
    patched: bool,
    model_name: str,
    seed: int,
    samples: int = 16,
) -> "SuiteResult":
    from sofar.benchmarks import SuiteResult
    from sofar.benchmarks.needle import _resolve_tokenizer

    rng = random.Random(seed + 1)
    tok = _resolve_tokenizer(model, tokenizer)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    model.eval()

    per_length: dict[int, float] = {}
    for length in context_lengths:
        per_length[length] = _score_one(model, tok, length, rng, samples=samples)

    return SuiteResult(
        suite="multihop",
        model_name=model_name,
        patched=patched,
        per_length=per_length,
        notes="2-3 hop factual chains interleaved with filler.",
    )
