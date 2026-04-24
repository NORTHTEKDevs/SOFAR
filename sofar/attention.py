# CONFIDENTIAL - PATENT PENDING
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
# Copyright (c) 2026 Kristian Baer / NORTHTEKDevs / Northtek.io
"""
Beam-Steering Attention
=======================

A LoRA-style adapter that wraps standard multi-head attention and replaces its
uniform broadcast pattern with a directional **beam** whose geometry is pinned
to the top ChannelMap directions. Three operational modes:

- ``FOCUS``:  concentrate attention energy on a narrow region (point-lookup).
- ``SWEEP``:  scan the beam across the context window (search / scan).
- ``TRACK``:  follow a moving cluster of high-salience tokens (continuity).

Implementation strategy (prototype): the adapter projects hidden states
through a low-rank LoRA into the channel-direction subspace, modulates that
projection by a mode-dependent **position envelope**, and writes the result
back into the residual stream via a ``forward_pre_hook`` on each attention
block. This biases queries, keys, and values simultaneously along the channel
axis, equivalent in expectation to directional Q/K rotation but far simpler to
integrate into an arbitrary HuggingFace model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from sofar.mapper import ChannelMap


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


class BeamMode(str, Enum):
    """Beam operational mode."""

    FOCUS = "focus"
    SWEEP = "sweep"
    TRACK = "track"


# ---------------------------------------------------------------------------
# Mode selector (STRATEGIC TODO)
# ---------------------------------------------------------------------------


def select_beam_mode(
    hidden_states: torch.Tensor,
    channel_direction: torch.Tensor,
    layer_idx: int,
    num_layers: int,
    prev_attention_entropy: float | None = None,
) -> BeamMode:
    """Pick the beam mode for the current layer given runtime signals.

    .. warning::
        **STRATEGIC-TODO (research decision):** The mode selector is what turns
        SOFAR from "another static sparsity mask" into a dynamic routing
        layer. The default below picks FOCUS for late layers, SWEEP for
        middle layers, and TRACK for very deep layers - a cheap positional
        heuristic. Replace with a principled policy.

    Args:
        hidden_states: ``(B, T, d_model)`` current-layer input activations.
        channel_direction: ``(d_model,)`` the top ChannelMap direction for
            this layer - rows of ``channel_map.layer(idx).directions``.
        layer_idx: Zero-indexed layer position.
        num_layers: Total number of transformer blocks.
        prev_attention_entropy: Optional scalar entropy of the previous
            layer's attention distribution, if recorded.

    Returns:
        A :class:`BeamMode`.

    Research note - tradeoffs to consider:

    - **Entropy-driven** (``prev_attention_entropy`` high -> SWEEP, low ->
      FOCUS, moderate -> TRACK): attention's own uncertainty signals whether
      it needs a wide search or a narrow lookup. Closed-form, no extra params.
    - **Alignment-driven** (project hidden state onto ``channel_direction``;
      high alignment -> TRACK, low -> SWEEP): uses the channel geometry
      directly. Matches the acoustic metaphor.
    - **Query-content gate** (tiny learned MLP on the pooled hidden state ->
      softmax over 3 modes): most expressive, most parameters.
    - **Stage schedule** (early layers SWEEP for discovery, middle TRACK for
      integration, late FOCUS for decoding): no-op at runtime, cheap, but
      cannot adapt to content.
    - **Mixed** (entropy + alignment composite): usually the strongest.

    Remember: mode-switching *per head* gives finer control than per-layer.
    The current function is per-layer for simplicity; extend the return type
    to ``list[BeamMode]`` of length ``n_heads`` when you are ready.
    """
    # ----- default placeholder: depth-based schedule -----
    fraction = (layer_idx + 1) / max(num_layers, 1)
    if fraction < 0.4:
        return BeamMode.SWEEP
    if fraction < 0.75:
        return BeamMode.TRACK
    return BeamMode.FOCUS


# ---------------------------------------------------------------------------
# Beam-steering adapter
# ---------------------------------------------------------------------------


@dataclass
class BeamState:
    """Per-layer runtime state used by the adapter."""

    last_entropy: float | None = None
    call_count: int = 0


class BeamSteeringAdapter(nn.Module):
    """LoRA-style adapter producing a beam-modulated residual delta.

    Parameters:
        d_model: Residual-stream dimension.
        channel_directions: ``(k, d_model)`` top-k ChannelMap directions for
            the host layer. Stored as a non-trainable buffer.
        rank: LoRA rank. Defaults to 8.
        num_layers: Total layers in the host model (used by the selector).
        layer_idx: This adapter's layer position.

    The adapter produces ``(B, T, d_model)`` residual deltas. ``B_*`` matrices
    are zero-initialised so the adapter is a no-op at start of training.
    """

    def __init__(
        self,
        *,
        d_model: int,
        channel_directions: np.ndarray | torch.Tensor,
        rank: int = 8,
        num_layers: int,
        layer_idx: int,
    ):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.num_layers = num_layers
        self.layer_idx = layer_idx

        # LoRA down/up pair on the residual stream
        self.lora_down = nn.Linear(d_model, rank, bias=False)
        self.lora_up = nn.Linear(rank, d_model, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

        # Learnable beam geometry
        self.log_beam_width = nn.Parameter(torch.tensor(math.log(8.0)))
        self.beam_strength = nn.Parameter(torch.tensor(0.0))  # sigmoid gate

        # Channel directions (not trainable; they come from the offline SVD)
        if isinstance(channel_directions, np.ndarray):
            channel_directions = torch.from_numpy(channel_directions)
        self.register_buffer(
            "channel_directions", channel_directions.float()
        )

        self.state = BeamState()

    # ---- beam envelope helpers ----------------------------------------

    def _envelope(
        self, seq_len: int, mode: BeamMode, device: torch.device
    ) -> torch.Tensor:
        """Return a ``(T,)`` non-negative envelope for the active mode."""
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        width = torch.exp(self.log_beam_width).clamp(min=1.0)
        if mode == BeamMode.FOCUS:
            center = seq_len - 1  # lookup end of sequence
            env = torch.exp(-((positions - center) ** 2) / (2 * width * width))
        elif mode == BeamMode.SWEEP:
            env = 0.5 + 0.5 * torch.sin(
                2 * math.pi * positions / max(seq_len, 1)
            )
        else:  # TRACK
            # soft ramp with mild plateau; tracks a moving cluster centred
            # at 2/3 of the sequence, widens with width parameter
            center = 2 * seq_len / 3
            env = torch.sigmoid(-(positions - center) / width)
        # normalise so the envelope sums to sqrt(T) (energy-preserving)
        env = env / (env.sum() + 1e-6) * math.sqrt(max(seq_len, 1))
        return env

    def _channel_projection(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project ``hidden`` onto the top channel direction.

        Returns ``(B, T)`` scalar alignments.
        """
        top = self.channel_directions[0]  # (d_model,)
        return hidden @ top  # (B, T)

    # ---- forward ------------------------------------------------------

    def forward(
        self, hidden_states: torch.Tensor, mode: BeamMode | None = None
    ) -> torch.Tensor:
        """Produce a residual delta for this layer.

        Args:
            hidden_states: ``(B, T, d_model)`` incoming activations.
            mode: Optional explicit mode; if None, uses :func:`select_beam_mode`.

        Returns:
            ``(B, T, d_model)`` delta. Callers add this to ``hidden_states``.
        """
        if hidden_states.ndim != 3:
            raise ValueError(
                f"expected (B, T, d_model), got {tuple(hidden_states.shape)}"
            )
        _, seq_len, _ = hidden_states.shape

        if mode is None:
            mode = select_beam_mode(
                hidden_states=hidden_states,
                channel_direction=self.channel_directions[0],
                layer_idx=self.layer_idx,
                num_layers=self.num_layers,
                prev_attention_entropy=self.state.last_entropy,
            )

        # LoRA contribution: low-rank delta
        delta = self.lora_up(self.lora_down(hidden_states))

        # Beam modulation: envelope weights each position, then we pull
        # the delta toward the channel direction proportional to alignment.
        env = self._envelope(seq_len, mode, hidden_states.device)
        alignment = self._channel_projection(hidden_states)  # (B, T)
        modulation = (alignment * env.unsqueeze(0)).unsqueeze(-1)  # (B, T, 1)
        gate = torch.sigmoid(self.beam_strength)
        top = self.channel_directions[0]  # (d_model,)

        # Final delta: LoRA output + directional beam bias
        delta = delta + gate * modulation * top

        self.state.call_count += 1
        return delta


# ---------------------------------------------------------------------------
# Patch helper
# ---------------------------------------------------------------------------


def _find_attention_modules(model: nn.Module, family: str) -> list[nn.Module]:
    """Return the list of per-layer attention modules in forward order."""
    if family == "gpt2":
        return [block.attn for block in model.transformer.h]
    if family in {"llama", "mistral", "qwen2"}:
        return [block.self_attn for block in model.model.layers]
    # generic: first Linear-containing submodule named 'attn' / 'self_attn'
    attns: list[nn.Module] = []
    for _name, mod in model.named_modules():
        if mod.__class__.__name__.lower().endswith(("attention", "attn")):
            attns.append(mod)
    return attns


def patch(
    model: nn.Module,
    channel_map: ChannelMap,
    *,
    rank: int = 8,
    top_k_directions: int = 4,
) -> nn.Module:
    """Inject beam-steering adapters into every attention block.

    Registers a ``forward_pre_hook`` on each attention module that adds the
    adapter's beam-modulated delta to the incoming hidden states. The host
    model is returned mutated; the original ``forward`` methods are untouched
    so the model still runs end-to-end.

    Args:
        model: A HuggingFace model. Must have been used to build
            ``channel_map`` (architecture mismatch raises).
        channel_map: Output of :func:`sofar.map_channels`.
        rank: LoRA rank per adapter.
        top_k_directions: How many ChannelMap directions to carry per layer.

    Returns:
        The same model instance, now with :class:`BeamSteeringAdapter`
        modules registered under ``model.sofar_adapters`` and hooks attached.
    """
    from sofar.mapper import _detect_architecture

    family = _detect_architecture(model)
    if family != channel_map.architecture:
        raise ValueError(
            f"ChannelMap was built for '{channel_map.architecture}' but model "
            f"is '{family}' - regenerate the ChannelMap."
        )
    attns = _find_attention_modules(model, family)
    if len(attns) != channel_map.num_layers:
        raise ValueError(
            f"ChannelMap has {channel_map.num_layers} layers but model has "
            f"{len(attns)} attention blocks."
        )

    adapters = nn.ModuleList()
    hook_handles = []

    for layer_idx, attn in enumerate(attns):
        layer_channels = channel_map.layer(layer_idx).top_k(top_k_directions)
        adapter = BeamSteeringAdapter(
            d_model=channel_map.d_model,
            channel_directions=layer_channels.directions,
            rank=rank,
            num_layers=channel_map.num_layers,
            layer_idx=layer_idx,
        )
        adapters.append(adapter)

        def make_hook(a: BeamSteeringAdapter):
            def hook(_module: nn.Module, inputs: tuple):
                if not inputs:
                    return None
                hidden = inputs[0]
                if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
                    return None
                delta = a(hidden)
                new_hidden = hidden + delta
                return (new_hidden,) + tuple(inputs[1:])

            return hook

        handles = attn.register_forward_pre_hook(make_hook(adapter))
        hook_handles.append(handles)

    model.sofar_adapters = adapters
    model.sofar_hook_handles = hook_handles
    model.sofar_channel_map = channel_map
    return model
