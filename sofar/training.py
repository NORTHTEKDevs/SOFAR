# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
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

import torch
from torch import nn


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
    if not example.target:
        # An empty target produces an all-masked label sequence; the
        # forward pass then computes loss over zero prediction tokens
        # and silently performs a no-op training step. Reject up front
        # so a malformed corpus surfaces as a corpus error, not as
        # mysterious "training did nothing" symptoms.
        raise ValueError(
            f"CalibrationExample has empty target (category="
            f"{example.category!r}); each training example must have a "
            "non-empty target string for cross-entropy to have any "
            "tokens to score."
        )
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
    # When patch(use_frequency_encoder=True) was used, the encoder is a
    # second SOFAR module that should train alongside the LoRA adapter.
    if hasattr(patched_model, "sofar_encoder"):
        adapter_params += list(patched_model.sofar_encoder.parameters())
    if not adapter_params:
        raise RuntimeError("no trainable adapter parameters found")

    optim = torch.optim.AdamW(
        adapter_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    # Force adapter modules into train mode; keep base model in eval.
    patched_model.eval()
    patched_model.sofar_adapters.train()
    if hasattr(patched_model, "sofar_encoder"):
        patched_model.sofar_encoder.train()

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
            if loss is None:
                # Some HuggingFace model variants (or models wrapped by
                # third-party tooling) skip the loss computation when
                # they do not recognise ``labels``. Pre-R28 the next
                # line surfaced this as a cryptic ``AttributeError:
                # 'NoneType' object has no attribute 'detach'`` from
                # inside the training loop, which gave the user no
                # path to remediation.
                raise RuntimeError(
                    f"model forward at step {step} returned loss=None; "
                    "the host model is not computing a labels-driven "
                    "loss. Common causes: model class doesn't accept "
                    "labels, custom forward override, or a wrapper "
                    "that strips the loss. Use a standard "
                    "AutoModelForCausalLM, or pre-compute loss yourself "
                    "and call optim.step manually."
                )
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
    """Persist the SOFAR adapter (and encoder, if present) state to ``path``.

    File format is a flat dict with namespaced keys so the legacy
    "raw adapter state_dict" callers (pre-encoder support) still load
    cleanly via the legacy fallback in :func:`load_adapter_checkpoint`.
    """
    if (
        not hasattr(patched_model, "sofar_adapters")
        or patched_model.sofar_adapters is None
    ):
        # Catch BOTH the unpatched case (no attribute) AND the
        # post-mutation case where a caller manually set the attribute
        # to None or otherwise cleared it. Pre-R26 the latter raised a
        # cryptic ``AttributeError: 'NoneType' object has no attribute
        # 'state_dict'`` from inside the helper.
        raise RuntimeError("model has no sofar_adapters - nothing to save")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "sofar_checkpoint_version": 2,
        "adapters": patched_model.sofar_adapters.state_dict(),
    }
    if hasattr(patched_model, "sofar_encoder"):
        payload["encoder"] = patched_model.sofar_encoder.state_dict()
    torch.save(payload, target)


def load_adapter_checkpoint(patched_model: nn.Module, path: str | Path) -> None:
    """Load adapter (and encoder, if bundled) state into a freshly patched model.

    Accepts both the v2 namespaced payload (written by current
    :func:`save_adapter_checkpoint`) and the legacy v1 raw state_dict
    layout from pre-encoder builds, so old checkpoints continue to load.
    """
    if not hasattr(patched_model, "sofar_adapters"):
        raise RuntimeError(
            "model has no sofar_adapters - call sofar.patch() before loading"
        )
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "adapters" in state and "sofar_checkpoint_version" in state:
        _load_adapter_state_compat(
            patched_model.sofar_adapters, state["adapters"],
        )
        encoder_state = state.get("encoder")
        model_has_encoder = hasattr(patched_model, "sofar_encoder")
        if encoder_state is not None and model_has_encoder:
            patched_model.sofar_encoder.load_state_dict(encoder_state)
        elif encoder_state is not None and not model_has_encoder:
            raise RuntimeError(
                "checkpoint contains encoder state but model was patched "
                "without use_frequency_encoder=True; re-patch with the "
                "encoder enabled or load a non-encoder checkpoint"
            )
        elif encoder_state is None and model_has_encoder:
            # Symmetric to the previous branch: a no-encoder checkpoint
            # carries adapter weights trained against RAW hidden states.
            # Loading those into an encoder-patched model would couple
            # them with random encoder outputs, producing logits that
            # match neither the trained nor the untrained model. Refuse
            # rather than silently produce a half-broken hybrid.
            raise RuntimeError(
                "checkpoint has no encoder state but model was patched "
                "with use_frequency_encoder=True; the adapter weights "
                "were trained against raw hidden states and will not "
                "compose correctly with a fresh-init encoder. Re-patch "
                "without encoder, or load a checkpoint that includes "
                "encoder state."
            )
    else:
        # Legacy v1: raw nn.ModuleList state_dict.
        # The same warning applies: a v1 (pre-encoder) checkpoint into
        # an encoder-patched model is a configuration mistake.
        if hasattr(patched_model, "sofar_encoder"):
            raise RuntimeError(
                "legacy v1 (no-encoder) checkpoint cannot be loaded "
                "into a model patched with use_frequency_encoder=True; "
                "re-patch without encoder."
            )
        _load_adapter_state_compat(patched_model.sofar_adapters, state)


def _load_adapter_state_compat(
    adapters: nn.Module, ckpt_state: dict[str, torch.Tensor]
) -> None:
    """Load ``ckpt_state`` into ``adapters``, injecting init defaults for
    keys present in the live module but missing from the checkpoint.

    This is the v0.4.2 backward-compatibility shim: pre-v0.4.2 adapters
    did not have a ``direction_mix`` parameter (the misleading
    ``top_k_directions`` parameter was effectively top-1). Now that the
    adapter consumes all k directions via a learnable mixture, old
    checkpoints lack the new key. We populate the missing key from the
    live module's freshly-initialised value (one-hot on direction[0]),
    which makes the loaded adapter behave bit-identically to the
    pre-v0.4.2 implementation.
    """
    live_state = adapters.state_dict()
    merged = dict(ckpt_state)
    for k, v in live_state.items():
        if k not in merged:
            merged[k] = v
    # ``strict=True`` then catches any UNKNOWN keys (e.g. corruption
    # introduced by a malicious or mistaken third-party tool).
    adapters.load_state_dict(merged, strict=True)
