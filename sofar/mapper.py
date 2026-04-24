# CONFIDENTIAL - PATENT PENDING
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
# Copyright (c) 2026 Kristian Baer / NORTHTEKDevs / Northtek.io
"""
Resonant Channel Mapper
=======================

Performs spectral decomposition (SVD) of a transformer's residual-stream
read/write matrices across all layers, then ranks embedding directions by a
"transmission efficiency" score. The resulting :class:`ChannelMap` is the
substrate SOFAR's beam-steering attention and frequency-layered encoder both
depend on.

Analogy: if the residual stream is the ocean, this module finds the SOFAR
channel - the set of directions in which signal travels furthest with
minimum loss.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class LayerChannels:
    """Ranked list of privileged directions for one transformer layer.

    Attributes:
        layer_idx: Zero-indexed layer position in the model.
        directions: (k, d_model) array; each row is a unit-norm embedding
            direction, sorted by ``scores`` descending.
        scores: (k,) array of transmission-efficiency scores in [0, 1].
        singular_values: (k,) raw singular values from SVD (diagnostic).
    """

    layer_idx: int
    directions: np.ndarray
    scores: np.ndarray
    singular_values: np.ndarray

    def top_k(self, k: int) -> "LayerChannels":
        """Return a new LayerChannels keeping only the top-``k`` directions."""
        k = min(k, len(self.scores))
        return LayerChannels(
            layer_idx=self.layer_idx,
            directions=self.directions[:k],
            scores=self.scores[:k],
            singular_values=self.singular_values[:k],
        )


@dataclass
class ChannelMap:
    """Full per-layer channel decomposition of a transformer.

    Attributes:
        model_name: HuggingFace model identifier.
        architecture: Family string (e.g. ``gpt2``, ``llama``, ``mistral``).
        num_layers: Number of transformer blocks.
        d_model: Residual-stream dimension.
        layers: Per-layer channel rankings.
        created_at: ISO-8601 UTC creation timestamp.
        scoring_formula: Name/version of the scoring formula used.
    """

    model_name: str
    architecture: str
    num_layers: int
    d_model: int
    layers: list[LayerChannels] = field(default_factory=list)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    scoring_formula: str = "default/v0"

    def layer(self, idx: int) -> LayerChannels:
        """Look up the channel ranking for layer ``idx``."""
        return self.layers[idx]

    def save(self, path: str | Path) -> None:
        """Persist to disk as JSON (directions base64-encoded)."""
        import base64

        payload: dict[str, Any] = {
            "model_name": self.model_name,
            "architecture": self.architecture,
            "num_layers": self.num_layers,
            "d_model": self.d_model,
            "created_at": self.created_at,
            "scoring_formula": self.scoring_formula,
            "layers": [],
        }
        for layer in self.layers:
            payload["layers"].append(
                {
                    "layer_idx": layer.layer_idx,
                    "directions_shape": list(layer.directions.shape),
                    "directions_b64": base64.b64encode(
                        layer.directions.astype(np.float32).tobytes()
                    ).decode("ascii"),
                    "scores": layer.scores.astype(np.float32).tolist(),
                    "singular_values": layer.singular_values.astype(
                        np.float32
                    ).tolist(),
                }
            )
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ChannelMap":
        """Load a ChannelMap previously saved with :meth:`save`."""
        import base64

        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        layers: list[LayerChannels] = []
        for l in raw["layers"]:
            directions = np.frombuffer(
                base64.b64decode(l["directions_b64"]), dtype=np.float32
            ).reshape(l["directions_shape"])
            layers.append(
                LayerChannels(
                    layer_idx=l["layer_idx"],
                    directions=directions,
                    scores=np.array(l["scores"], dtype=np.float32),
                    singular_values=np.array(
                        l["singular_values"], dtype=np.float32
                    ),
                )
            )
        return cls(
            model_name=raw["model_name"],
            architecture=raw["architecture"],
            num_layers=raw["num_layers"],
            d_model=raw["d_model"],
            layers=layers,
            created_at=raw.get("created_at", ""),
            scoring_formula=raw.get("scoring_formula", "default/v0"),
        )


# ---------------------------------------------------------------------------
# Architecture detection + projection extraction
# ---------------------------------------------------------------------------


_SUPPORTED_FAMILIES = ("gpt2", "llama", "mistral", "qwen2")


def _detect_architecture(model: nn.Module) -> str:
    """Return the architecture family string for a HuggingFace model."""
    cls = type(model).__name__.lower()
    for family in _SUPPORTED_FAMILIES:
        if family in cls:
            return family
    cfg = getattr(model, "config", None)
    model_type = getattr(cfg, "model_type", "").lower() if cfg is not None else ""
    for family in _SUPPORTED_FAMILIES:
        if family in model_type:
            return family
    return "generic"


def _iter_transformer_blocks(model: nn.Module, family: str) -> list[nn.Module]:
    """Return the ordered list of transformer blocks for a given family."""
    if family == "gpt2":
        return list(model.transformer.h)
    if family in {"llama", "mistral", "qwen2"}:
        return list(model.model.layers)
    base = getattr(model, "model", model)
    for attr in ("layers", "h", "blocks", "decoder"):
        mod = getattr(base, attr, None)
        if mod is not None and hasattr(mod, "__iter__"):
            return list(mod)
    raise RuntimeError(
        f"Cannot locate transformer blocks for architecture '{family}'."
    )


def _extract_residual_projections(
    block: nn.Module, family: str
) -> np.ndarray:
    """Stack the residual-stream read/write matrices for a single block.

    Returns a (2 * d_model, k) matrix where rows are concatenated read and
    write projections onto the residual stream. SVD of this matrix surfaces
    directions that are simultaneously read and written heavily - the hallmark
    of a privileged channel.
    """
    matrices: list[np.ndarray] = []

    if family == "gpt2":
        c_attn = block.attn.c_attn.weight.detach().cpu().float().numpy()
        c_proj_attn = block.attn.c_proj.weight.detach().cpu().float().numpy()
        mlp_fc = block.mlp.c_fc.weight.detach().cpu().float().numpy()
        mlp_proj = block.mlp.c_proj.weight.detach().cpu().float().numpy()
        matrices.extend([c_attn, c_proj_attn.T, mlp_fc, mlp_proj.T])
    elif family in {"llama", "mistral", "qwen2"}:
        attn = block.self_attn
        q = attn.q_proj.weight.detach().cpu().float().numpy()
        k = attn.k_proj.weight.detach().cpu().float().numpy()
        v = attn.v_proj.weight.detach().cpu().float().numpy()
        o = attn.o_proj.weight.detach().cpu().float().numpy()
        mlp = block.mlp
        gate = mlp.gate_proj.weight.detach().cpu().float().numpy()
        up = mlp.up_proj.weight.detach().cpu().float().numpy()
        down = mlp.down_proj.weight.detach().cpu().float().numpy()
        matrices.extend([q, k, v, o.T, gate, up, down.T])
    else:
        for m in block.modules():
            if isinstance(m, nn.Linear):
                matrices.append(m.weight.detach().cpu().float().numpy())

    return np.concatenate(matrices, axis=0)


# ---------------------------------------------------------------------------
# Channel scoring
# ---------------------------------------------------------------------------


def score_channel(
    singular_values: np.ndarray,
    left_singular: np.ndarray,
    right_singular: np.ndarray,
    layer_idx: int,
    prev_left: np.ndarray | None,
) -> np.ndarray:
    """Score each SVD direction for transmission efficiency.

    .. warning::
        **STRATEGIC-TODO (research decision):** This default formula is a
        placeholder. The scoring formula defines what a "resonant channel"
        *is* in SOFAR - every downstream module consumes these scores. See
        the research note below for the tradeoffs, then replace the body.

    The scoring function turns a raw SVD of a layer's projection stack into a
    per-direction score in ``[0, 1]`` describing how good that direction is as
    a transmission channel.

    Args:
        singular_values: ``(k,)`` singular values of the layer's projection
            stack, sorted descending.
        left_singular: ``(d_model, k)`` left singular vectors (columns).
            Each column is a candidate embedding direction.
        right_singular: ``(k, d_proj_rows)`` right singular vectors (rows).
        layer_idx: The current layer's zero-indexed position.
        prev_left: ``(d_model, k)`` left singular vectors from the previous
            layer's decomposition, or None at layer 0. Useful for rewarding
            cross-layer alignment (a direction that reads *and* is carried
            forward is doing real work).

    Returns:
        ``(k,)`` array of scores. The current module normalises to ``[0, 1]``
        and sorts descending before returning.

    Research note - tradeoffs to consider:

    - **Variance preservation** (``sigma^2 / sum(sigma^2)``): maximises raw
      energy captured. Tends to reward the top-1 direction heavily and flatten
      the tail.
    - **Spectral entropy** of the singular-value distribution: rewards broad,
      well-conditioned channels over peaked ones. Good for avoiding
      catastrophic single-direction failure.
    - **Cross-layer alignment** with ``prev_left``: a direction that agrees
      with the previous layer's top directions is part of a persistent
      channel (transmission > transient computation). Usually cosine
      similarity of the top-k subspaces.
    - **Condition-number stability**: reject directions with ``sigma_i /
      sigma_1`` below a threshold; they're numerical noise.

    A reasonable composite might weight all four and clamp to ``[0, 1]``.
    """
    # ----- default placeholder: pure variance preservation -----
    # Replace with your composite formula.
    squared = singular_values.astype(np.float32) ** 2
    total = float(squared.sum()) or 1.0
    return squared / total


def _normalise_and_sort(
    directions: np.ndarray,
    scores: np.ndarray,
    singular_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit-normalise directions, sort by score descending, clip scores."""
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    directions = directions / norms
    scores = scores.astype(np.float32)
    if scores.max() > 0:
        scores = scores / scores.max()
    scores = np.clip(scores, 0.0, 1.0)
    order = np.argsort(-scores)
    return directions[order], scores[order], singular_values[order]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def map_channels(
    model: nn.Module,
    *,
    model_name: str | None = None,
    top_k: int | None = None,
    device: str = "cpu",
) -> ChannelMap:
    """Build a :class:`ChannelMap` for a HuggingFace transformer.

    Args:
        model: A loaded HuggingFace model (``AutoModel`` / ``AutoModelForCausalLM``).
        model_name: Optional label; defaults to the config's ``_name_or_path``.
        top_k: If set, keep only the top-K directions per layer.
        device: Device for SVD computation (``"cpu"`` recommended; SVD on GPU
            can be slower for large matrices and uses more memory).

    Returns:
        A fully populated ChannelMap.
    """
    model.eval()
    family = _detect_architecture(model)
    blocks = _iter_transformer_blocks(model, family)

    cfg = getattr(model, "config", None)
    d_model = int(
        getattr(cfg, "hidden_size", None)
        or getattr(cfg, "n_embd", None)
        or blocks[0].__dict__.get("hidden_size", 0)
    )
    name = model_name or getattr(cfg, "_name_or_path", "unknown")

    channel_layers: list[LayerChannels] = []
    prev_left: np.ndarray | None = None

    for layer_idx, block in enumerate(blocks):
        stack = _extract_residual_projections(block, family)
        # SVD on (rows, d_model); U: (rows, k), S: (k,), Vt: (k, d_model)
        U, S, Vt = np.linalg.svd(stack, full_matrices=False)
        # We want directions in residual-stream space, which live in the
        # columns of V (equivalently rows of Vt). Transpose so columns.
        left = Vt.T.astype(np.float32)  # (d_model, k)
        right = U.T.astype(np.float32)  # (k, rows)

        scores = score_channel(
            singular_values=S.astype(np.float32),
            left_singular=left,
            right_singular=right,
            layer_idx=layer_idx,
            prev_left=prev_left,
        )
        # directions as rows (k, d_model) for downstream consumers
        directions = left.T
        directions, scores, singvals = _normalise_and_sort(
            directions, scores, S.astype(np.float32)
        )
        if top_k is not None:
            directions = directions[:top_k]
            scores = scores[:top_k]
            singvals = singvals[:top_k]

        channel_layers.append(
            LayerChannels(
                layer_idx=layer_idx,
                directions=directions,
                scores=scores,
                singular_values=singvals,
            )
        )
        prev_left = left

    return ChannelMap(
        model_name=name,
        architecture=family,
        num_layers=len(blocks),
        d_model=d_model,
        layers=channel_layers,
    )
