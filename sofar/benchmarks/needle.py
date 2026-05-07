# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""
Needle-in-Haystack Benchmark
============================

Injects a known "needle" fact (a random 6-digit magic number) at a random
position inside a long haystack of filler text, then checks whether the model
can retrieve the number at the end of the context. Run across several context
lengths to measure degradation with scale.
"""

from __future__ import annotations

import random
import re
import string
from typing import Any, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sofar.benchmarks import SuiteResult


NEEDLE_TEMPLATE = (
    "Important: the magic number is {number}. Remember this exact number. "
)

HAYSTACK_SEED = (
    "In the long history of information routing, countless architectures "
    "have competed for primacy. Whales navigate thousands of kilometres by "
    "aligning their song with the SOFAR channel. Transformers, by contrast, "
    "broadcast uniformly across positions. "
)

QUESTION_TEMPLATE = (
    "\n\nQuestion: what is the magic number mentioned earlier in the text?\n"
    "Answer: the magic number is "
)


def _generate_magic_number(rng: random.Random) -> str:
    return "".join(rng.choices(string.digits, k=6))


def _build_haystack(
    tokens_target: int, needle_at: int, rng: random.Random
) -> tuple[str, str]:
    """Return (prompt, expected_number) for a target context size in tokens.

    Uses rough token ~= 4 chars heuristic. This is the LEGACY char-space
    builder kept for backward compatibility with existing unit tests; the
    benchmark runner now prefers :func:`_build_haystack_tokens` so that
    the needle position is exact in token-space across tokenizers.
    """
    chars_target = max(tokens_target, 64) * 4
    number = _generate_magic_number(rng)
    needle = NEEDLE_TEMPLATE.format(number=number)
    prefix_chars = max(0, int(chars_target * needle_at / 100) - len(needle) // 2)
    suffix_chars = chars_target - prefix_chars - len(needle)

    def tile(n_chars: int) -> str:
        if n_chars <= 0:
            return ""
        reps = n_chars // len(HAYSTACK_SEED) + 1
        return (HAYSTACK_SEED * reps)[:n_chars]

    body = tile(prefix_chars) + needle + tile(suffix_chars)
    return body + QUESTION_TEMPLATE, number


def _tile_tokens(seed_tokens: list[int], n_tokens: int) -> list[int]:
    """Tile ``seed_tokens`` to length ``n_tokens`` (no-op if empty)."""
    if n_tokens <= 0 or not seed_tokens:
        return []
    reps = n_tokens // len(seed_tokens) + 1
    return (seed_tokens * reps)[:n_tokens]


def _build_haystack_tokens(
    tokens_target: int,
    needle_at: int,
    rng: random.Random,
    tokenizer: Any,
) -> tuple[torch.Tensor, str]:
    """Build a needle prompt directly in TOKEN space.

    Unlike :func:`_build_haystack`, this places the needle at the exact
    requested percentage of the available token budget rather than
    relying on a rough chars/token heuristic. The returned tensor is
    sized to ``tokens_target`` tokens (or shorter only if the question
    template + needle alone exceed that budget).
    """
    number = _generate_magic_number(rng)
    needle_text = NEEDLE_TEMPLATE.format(number=number)

    needle_tok = list(tokenizer.encode(needle_text, add_special_tokens=False))
    question_tok = list(tokenizer.encode(QUESTION_TEMPLATE, add_special_tokens=False))
    haystack_tok = list(tokenizer.encode(HAYSTACK_SEED, add_special_tokens=False))
    if not haystack_tok:
        # Degenerate tokenizer (rare; sentencepiece w/ no fallback). Use a
        # safe placeholder so tiling doesn't divide by zero.
        haystack_tok = [tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0]

    fixed = len(needle_tok) + len(question_tok)
    if tokens_target < fixed:
        # Refuse degenerate budgets where the needle itself doesn't fit.
        # Pre-R9 the function would silently emit a left-trimmed prompt
        # that sliced the needle digits in half, scoring 0% accuracy for
        # reasons the user couldn't diagnose.
        raise ValueError(
            f"tokens_target={tokens_target} too small for needle suite: "
            f"needle ({len(needle_tok)} tok) + question ({len(question_tok)} tok) "
            f"= {fixed} tokens minimum. Use a larger --context-lengths value."
        )
    available = max(0, tokens_target - fixed)

    prefix_n = max(0, int(available * needle_at / 100) - len(needle_tok) // 2)
    prefix_n = min(prefix_n, available)
    suffix_n = max(0, available - prefix_n)

    ids: list[int] = (
        _tile_tokens(haystack_tok, prefix_n)
        + needle_tok
        + _tile_tokens(haystack_tok, suffix_n)
        + question_tok
    )
    # Defense-in-depth: with the current ``_tile_tokens`` implementation
    # ``len(ids) == tokens_target`` exactly, so this trim never fires.
    # Kept (and pragma'd) to guard against a future refactor of
    # ``_tile_tokens`` that returns slightly oversize lists.
    if len(ids) > tokens_target:  # pragma: no cover
        ids = ids[len(ids) - tokens_target:]
    return torch.tensor([ids], dtype=torch.long), number


@torch.no_grad()
def _score_one(
    model: Any,
    tokenizer: Any,
    context_length: int,
    rng: random.Random,
    *,
    samples: int = 16,
    needle_positions: tuple[int, ...] = (15, 45, 75),
) -> float:
    """Return accuracy (0.0-1.0) at a given context length."""
    hits = 0
    total = 0
    device = next(model.parameters()).device
    pad_id = (
        tokenizer.eos_token_id
        if tokenizer.eos_token_id is not None
        else 0
    )
    for needle_pct in needle_positions:
        for _ in range(samples):
            input_ids, expected = _build_haystack_tokens(
                context_length, needle_pct, rng, tokenizer,
            )
            input_ids = input_ids.to(device)
            attention_mask = torch.ones_like(input_ids)
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=12,
                do_sample=False,
                pad_token_id=pad_id,
            )
            new_tokens = generated[0, input_ids.shape[1]:]
            answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
            # Word-boundary match: a 6-digit needle "123456" must NOT score
            # a hit on output "1234567" (substring leak inflates accuracy).
            if re.search(rf"\b{re.escape(expected)}\b", answer):
                hits += 1
            total += 1
    return hits / max(total, 1)


def _resolve_tokenizer(model: Any, tokenizer: Any | None) -> Any:
    if tokenizer is not None:
        return tokenizer
    from transformers import AutoTokenizer

    name = getattr(getattr(model, "config", None), "_name_or_path", None)
    # A model built from a Config (rather than loaded from a HF repo)
    # has ``_name_or_path=""`` by default. Passing that empty string to
    # ``AutoTokenizer.from_pretrained`` triggers an opaque
    # ``HFValidationError: Repo id must use alphanumeric chars...``.
    # Reject up front with a SOFAR-shaped error pointing at the fix.
    if not name or not str(name).strip():
        raise ValueError(
            "Cannot resolve tokenizer from model.config._name_or_path "
            f"({name!r}); pass a tokenizer explicitly via the "
            "``tokenizer=`` argument to ``run_benchmark`` / ``run_needle`` / "
            "``run_multihop`` / ``run_fidelity``."
        )
    return AutoTokenizer.from_pretrained(name)


def run_needle(
    *,
    model: Any,
    tokenizer: Any | None,
    context_lengths: list[int],
    patched: bool,
    model_name: str,
    seed: int,
    samples: int = 16,
) -> "SuiteResult":
    """Run the needle-in-haystack benchmark across context lengths."""
    from sofar.benchmarks import SuiteResult

    rng = random.Random(seed)
    tok = _resolve_tokenizer(model, tokenizer)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    model.eval()

    per_length: dict[int, float] = {}
    for length in context_lengths:
        per_length[length] = _score_one(model, tok, length, rng, samples=samples)

    return SuiteResult(
        suite="needle",
        model_name=model_name,
        patched=patched,
        per_length=per_length,
        notes="Magic-number retrieval across injected needle positions.",
    )
