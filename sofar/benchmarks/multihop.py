# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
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
import re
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


_FILLER_UNIT = (
    "This paragraph is filler text designed to push the useful facts "
    "far apart in the context window so the model must route signal "
    "across long distances. It does not contain any useful information. "
)


def _build_prompt(
    tokens_target: int, rng: random.Random
) -> tuple[str, str]:
    """Return (prompt, expected_answer).

    LEGACY char-space builder kept for backward compatibility with
    ``tests/test_benchmarks.py``. The benchmark runner uses
    :func:`_build_prompt_tokens` so chain-fact spacing is exact in
    token-space across tokenizers.
    """
    chain, answer_map = _build_chain(rng)
    question, expected = rng.choice(list(answer_map.items()))

    sentences = chain.copy()
    # Interleave each chain sentence with filler units
    target_chars = max(tokens_target, 64) * 4
    total_chars = sum(len(s) for s in sentences)
    remaining = max(0, target_chars - total_chars - len(question))
    filler_between = remaining // (len(sentences) + 1)

    parts: list[str] = []
    for s in sentences:
        parts.append((_FILLER_UNIT * (filler_between // len(_FILLER_UNIT) + 1))[:filler_between])
        parts.append(s + " ")
    parts.append((_FILLER_UNIT * (filler_between // len(_FILLER_UNIT) + 1))[:filler_between])
    parts.append(f"\n\nQuestion: {question}\nAnswer:")
    return "".join(parts), expected


def _tile_tokens(seed_tokens: list[int], n_tokens: int) -> list[int]:
    if n_tokens <= 0 or not seed_tokens:
        return []
    reps = n_tokens // len(seed_tokens) + 1
    return (seed_tokens * reps)[:n_tokens]


def _build_prompt_tokens(
    tokens_target: int,
    rng: random.Random,
    tokenizer: Any,
) -> tuple[torch.Tensor, str]:
    """Build a multihop prompt directly in TOKEN space.

    Distributes filler tokens evenly between chain sentences so the
    spacing of facts is exact across tokenizers, instead of drifting
    with the rough chars/token heuristic.
    """
    chain, answer_map = _build_chain(rng)
    question, expected = rng.choice(list(answer_map.items()))

    chain_tok: list[list[int]] = [
        list(tokenizer.encode(s + " ", add_special_tokens=False))
        for s in chain
    ]
    question_tok = list(tokenizer.encode(
        f"\n\nQuestion: {question}\nAnswer:", add_special_tokens=False,
    ))
    filler_tok = list(tokenizer.encode(_FILLER_UNIT, add_special_tokens=False))
    if not filler_tok:
        filler_tok = [tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0]

    fixed = sum(len(t) for t in chain_tok) + len(question_tok)
    remaining = max(0, tokens_target - fixed)
    n_gaps = len(chain_tok) + 1
    per_gap = remaining // n_gaps if n_gaps > 0 else 0

    ids: list[int] = []
    for s_tok in chain_tok:
        ids.extend(_tile_tokens(filler_tok, per_gap))
        ids.extend(s_tok)
    ids.extend(_tile_tokens(filler_tok, per_gap))
    ids.extend(question_tok)

    if len(ids) > tokens_target:
        # Trim from the LEFT so the question (and the last chain sentence
        # that anchors it) stay intact.
        ids = ids[len(ids) - tokens_target:]
    return torch.tensor([ids], dtype=torch.long), expected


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
    device = next(model.parameters()).device
    pad_id = (
        tokenizer.eos_token_id
        if tokenizer.eos_token_id is not None
        else 0
    )
    for _ in range(samples):
        input_ids, expected = _build_prompt_tokens(
            context_length, rng, tokenizer,
        )
        input_ids = input_ids.to(device)
        attention_mask = torch.ones_like(input_ids)
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=pad_id,
        )
        new_tokens = generated[0, input_ids.shape[1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
        # Word-boundary match: "Polaris" must NOT score on "polariscope"
        # and "Mira" must NOT score on "Mira-AB". Substring leak otherwise
        # inflates multihop accuracy on short city/company names.
        if re.search(rf"\b{re.escape(expected)}\b", answer, re.IGNORECASE):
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
