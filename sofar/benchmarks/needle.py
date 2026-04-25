# CONFIDENTIAL - PATENT PENDING
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
# Copyright (c) 2026 Kristian Baer / NORTHTEKDevs / Northtek.io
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

    Uses rough token ~= 4 chars heuristic; callers can retokenize exactly.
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
    for needle_pct in needle_positions:
        for _ in range(samples):
            prompt, expected = _build_haystack(context_length, needle_pct, rng)
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True,
                max_length=context_length,
            )
            inputs = {k: v.to(next(model.parameters()).device) for k, v in inputs.items()}
            generated = model.generate(
                **inputs,
                max_new_tokens=12,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
                    if tokenizer.eos_token_id is not None else 0,
            )
            new_tokens = generated[0, inputs["input_ids"].shape[1]:]
            answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
            if expected in answer:
                hits += 1
            total += 1
    return hits / max(total, 1)


def _resolve_tokenizer(model: Any, tokenizer: Any | None) -> Any:
    if tokenizer is not None:
        return tokenizer
    from transformers import AutoTokenizer

    name = getattr(getattr(model, "config", None), "_name_or_path", None)
    if name is None:
        raise ValueError(
            "Cannot resolve tokenizer; pass one explicitly via the tokenizer arg."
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
