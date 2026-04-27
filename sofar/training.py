# CONFIDENTIAL - PATENT PENDING
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
# Copyright (c) 2026 Kristian Baer / Northtek / NORTHTEKDevs
"""
Training pipeline for the SOFAR beam-steering adapter.

Trains ONLY the adapter parameters (LoRA + beam_gate + log_beam_width)
against a calibration corpus of long-context tasks. The host model stays
frozen throughout. Designed for fine-tuning a freshly patched model so
the identity-at-init adapter learns to actually steer.

Public API
----------

- :class:`CalibrationExample` - one (prompt, target) record
- :func:`make_synthetic_corpus` - generate template-based long-context tasks
- :func:`train_adapter` - in-place LoRA training loop
- :func:`save_adapter_checkpoint` / :func:`load_adapter_checkpoint`
"""

from __future__ import annotations

import math
import random
import string
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Calibration corpus
# ---------------------------------------------------------------------------


@dataclass
class CalibrationExample:
    """One training record.

    Attributes:
        prompt:   The full long-context input.
        target:   The expected completion (the part the model must produce).
        category: Coarse task tag, used for stratified eval logging.
    """

    prompt: str
    target: str
    category: str = "generic"


_FILLER_PARAGRAPHS = [
    "In information theory, the channel capacity defines the upper bound on the "
    "rate at which information can be transmitted reliably across a noisy medium.",
    "Whales communicate across vast distances by exploiting the SOFAR channel, "
    "a horizontal layer of the ocean where sound speed is at a minimum and waves "
    "travel with very little attenuation.",
    "Transformer residual streams act as a shared communication bus: every layer "
    "reads from and writes to the same vector space, with attention heads "
    "selectively routing signals between positions.",
    "Spectral methods such as singular value decomposition factor a matrix into "
    "left singular vectors, singular values, and right singular vectors; together "
    "they describe the matrix's principal directions.",
    "Long-range coherence in language models is fragile. As context length grows, "
    "the model's ability to attend to specific facts from earlier positions degrades "
    "in characteristic ways that are not yet fully understood.",
]


def _filler(rng: random.Random, target_chars: int) -> str:
    out: list[str] = []
    while sum(len(p) for p in out) < target_chars:
        out.append(rng.choice(_FILLER_PARAGRAPHS))
    text = " ".join(out)
    return text[:target_chars]


def _magic_number_example(rng: random.Random, ctx_chars: int) -> CalibrationExample:
    number = "".join(rng.choices(string.digits, k=4))
    head = f"Remember this number: {number}. It will be needed later. "
    body = _filler(rng, max(0, ctx_chars - len(head) - 40))
    prompt = head + body + "\n\nWhat was the number to remember? Answer:"
    return CalibrationExample(prompt=prompt, target=f" {number}", category="magic")


def _color_tracking_example(
    rng: random.Random, ctx_chars: int
) -> CalibrationExample:
    objects = ["box", "ball", "kite", "lamp", "shell"]
    colors = ["red", "blue", "green", "yellow", "purple"]
    obj = rng.choice(objects)
    color = rng.choice(colors)
    head = f"Note that the {obj} is {color}. Keep this in mind. "
    body = _filler(rng, max(0, ctx_chars - len(head) - 40))
    prompt = head + body + f"\n\nWhat color was the {obj}? Answer:"
    return CalibrationExample(prompt=prompt, target=f" {color}", category="color")


def _name_location_example(
    rng: random.Random, ctx_chars: int
) -> CalibrationExample:
    names = ["Alex", "Jamie", "Sam", "Kira", "Drew", "Morgan"]
    cities = ["Tokyo", "Paris", "Cairo", "Lima", "Oslo", "Hanoi"]
    name = rng.choice(names)
    city = rng.choice(cities)
    head = f"My friend {name} lives in {city}. We talk every week. "
    body = _filler(rng, max(0, ctx_chars - len(head) - 40))
    prompt = head + body + f"\n\nWhich city does {name} live in? Answer:"
    return CalibrationExample(prompt=prompt, target=f" {city}", category="location")


_TASK_BUILDERS: list[Callable[[random.Random, int], CalibrationExample]] = [
    _magic_number_example,
    _color_tracking_example,
    _name_location_example,
]


def make_synthetic_corpus(
    n: int = 64,
    ctx_chars: int = 600,
    seed: int = 0,
) -> list[CalibrationExample]:
    """Generate ``n`` synthetic long-context calibration examples.

    Args:
        n: Number of examples.
        ctx_chars: Approximate prompt length in characters (~150-200 tokens
            for English text under GPT-2's tokenizer at 600 chars).
        seed: RNG seed for reproducibility.

    Returns:
        List of :class:`CalibrationExample`. Mix of magic-number / color /
        name-location tasks distributed roughly uniformly.
    """
    rng = random.Random(seed)
    out: list[CalibrationExample] = []
    for _ in range(n):
        builder = rng.choice(_TASK_BUILDERS)
        out.append(builder(rng, ctx_chars))
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


@dataclass
class TrainingConfig:
    """Hyperparameters for adapter training."""

    epochs: int = 3
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    batch_size: int = 1
    max_length: int = 512
    grad_clip: float = 1.0
    log_every: int = 25
    seed: int = 0


@dataclass
class TrainingResult:
    """Summary returned by :func:`train_adapter`."""

    steps: int
    initial_loss: float
    final_loss: float
    best_loss: float
    losses: list[float] = field(default_factory=list)
    seconds_elapsed: float = 0.0

    @property
    def loss_delta(self) -> float:
        return self.initial_loss - self.final_loss

    def to_json(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "best_loss": self.best_loss,
            "loss_delta": self.loss_delta,
            "seconds_elapsed": self.seconds_elapsed,
            "losses": self.losses,
        }


def _encode_example(
    tokenizer: Any, example: CalibrationExample, max_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(input_ids, labels)`` for one example.

    The labels mask out everything except the target so the loss only
    measures next-token prediction on the answer tokens.
    """
    prompt_ids = tokenizer.encode(
        example.prompt, add_special_tokens=False, return_tensors="pt"
    )[0]
    target_ids = tokenizer.encode(
        example.target, add_special_tokens=False, return_tensors="pt"
    )[0]

    full = torch.cat([prompt_ids, target_ids], dim=0)
    if full.shape[0] > max_length:
        # Truncate from the LEFT of the prompt so the target stays intact.
        full = full[-max_length:]
        prompt_len = max(0, max_length - target_ids.shape[0])
    else:
        prompt_len = prompt_ids.shape[0]

    labels = full.clone()
    labels[:prompt_len] = -100  # ignore-index for cross-entropy
    return full.unsqueeze(0), labels.unsqueeze(0)


def train_adapter(
    patched_model: nn.Module,
    tokenizer: Any,
    corpus: list[CalibrationExample],
    *,
    config: TrainingConfig | None = None,
    progress: Callable[[int, float], None] | None = None,
) -> TrainingResult:
    """Train the SOFAR adapter on ``corpus`` in-place.

    The host model is expected to already be patched (call
    :func:`sofar.patch` first with ``freeze_base=True``). Only the adapter
    parameters are optimised.

    Args:
        patched_model: A :func:`sofar.patch`-ed HuggingFace causal LM.
        tokenizer: Matching HuggingFace tokenizer.
        corpus: List of :class:`CalibrationExample`.
        config: :class:`TrainingConfig` (defaults if None).
        progress: Optional callable ``(step, loss)`` invoked once per step.

    Returns:
        :class:`TrainingResult` with per-step loss trace.
    """
    if not hasattr(patched_model, "sofar_adapters"):
        raise RuntimeError(
            "patched_model has no sofar_adapters - call sofar.patch() first."
        )
    if not corpus:
        raise ValueError(
            "calibration corpus is empty; pass at least one CalibrationExample"
        )
    cfg = config or TrainingConfig()
    torch.manual_seed(cfg.seed)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    adapter_params = list(patched_model.sofar_adapters.parameters())
    if not adapter_params:
        raise RuntimeError("no trainable adapter parameters found")

    optim = torch.optim.AdamW(
        adapter_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    # Force adapter modules into train mode; keep base model in eval.
    patched_model.eval()
    patched_model.sofar_adapters.train()

    losses: list[float] = []
    initial_loss = math.nan
    best_loss = math.inf
    rng = random.Random(cfg.seed)
    start = time.time()

    step = 0
    for epoch in range(cfg.epochs):
        order = list(range(len(corpus)))
        rng.shuffle(order)
        for idx in order:
            example = corpus[idx]
            input_ids, labels = _encode_example(
                tokenizer, example, cfg.max_length
            )
            device = next(patched_model.parameters()).device
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            out = patched_model(input_ids=input_ids, labels=labels)
            loss = out.loss
            loss_val = float(loss.detach().cpu().item())
            # Abort early on NaN/Inf loss - continuing would corrupt every
            # subsequent step's gradients without surfacing the failure.
            if not math.isfinite(loss_val):
                raise RuntimeError(
                    f"non-finite training loss at step {step} "
                    f"(value={loss_val}); aborting before adapter weights "
                    f"are corrupted. Common causes: malformed corpus, "
                    f"tokenizer mismatch, fp16 underflow, learning rate "
                    f"too high."
                )
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter_params, cfg.grad_clip)
            optim.step()

            losses.append(loss_val)
            if math.isnan(initial_loss):
                initial_loss = loss_val
            best_loss = min(best_loss, loss_val)

            if progress is not None:
                progress(step, loss_val)
            elif cfg.log_every > 0 and step % cfg.log_every == 0:
                print(
                    f"[sofar.train] step {step:4d} epoch {epoch+1}/{cfg.epochs} "
                    f"loss={loss_val:.4f}"
                )
            step += 1

    elapsed = time.time() - start
    final_loss = losses[-1] if losses else math.nan
    return TrainingResult(
        steps=step,
        initial_loss=initial_loss,
        final_loss=final_loss,
        best_loss=best_loss if best_loss != math.inf else math.nan,
        losses=losses,
        seconds_elapsed=elapsed,
    )


# ---------------------------------------------------------------------------
# Checkpoint persistence
# ---------------------------------------------------------------------------


def save_adapter_checkpoint(patched_model: nn.Module, path: str | Path) -> None:
    """Persist the SOFAR adapter state_dict to ``path`` (`.pt`)."""
    if not hasattr(patched_model, "sofar_adapters"):
        raise RuntimeError("model has no sofar_adapters - nothing to save")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(patched_model.sofar_adapters.state_dict(), target)


def load_adapter_checkpoint(patched_model: nn.Module, path: str | Path) -> None:
    """Load adapter state_dict from ``path`` into a freshly patched model."""
    if not hasattr(patched_model, "sofar_adapters"):
        raise RuntimeError(
            "model has no sofar_adapters - call sofar.patch() before loading"
        )
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    patched_model.sofar_adapters.load_state_dict(state)
