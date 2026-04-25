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
from enum import Enum

import numpy as np
import torch
from torch import nn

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

    Returns:
        A :class:`BeamMode`.

    Research note - tradeoffs to consider:

    - **Entropy-driven** (measure attention entropy via a one-time probe;
      high -> SWEEP, low -> FOCUS, moderate -> TRACK): attention's own
      uncertainty signals whether it needs a wide search or a narrow lookup.
      Closed-form, no extra params.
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
    # ----- default v0.2.0: alignment + depth composite -----
    # Compute mean-pooled hidden direction and its absolute alignment with
    # this layer's top channel direction. High alignment = signal already
    # lives in the channel -> TRACK to follow it. Low alignment + early
    # layer = SWEEP across context to find what matches. Low alignment +
    # late layer = FOCUS, because exploring further is unlikely to pay off.
    if hidden_states.numel() == 0 or channel_direction.numel() == 0:
        # Fallback to depth schedule if either tensor is empty.
        fraction = (layer_idx + 1) / max(num_layers, 1)
        if fraction < 0.4:
            return BeamMode.SWEEP
        if fraction < 0.75:
            return BeamMode.TRACK
        return BeamMode.FOCUS

    with torch.no_grad():
        # Mean over batch and sequence to get a single d_model vector.
        mean_h = hidden_states.float().mean(dim=tuple(range(hidden_states.ndim - 1)))
        h_norm = mean_h / (mean_h.norm() + 1e-8)
        c = channel_direction.float()
        c_norm = c / (c.norm() + 1e-8)
        alignment = float(torch.abs(h_norm @ c_norm).item())

    fraction = (layer_idx + 1) / max(num_layers, 1)

    # Calibrated thresholds: alignment > 0.45 means hidden is meaningfully
    # in-channel. Depth threshold of 0.65 marks the transition from
    # exploratory layers (early/middle) to decoding layers (late).
    if alignment > 0.45:
        return BeamMode.TRACK
    if fraction < 0.65:
        return BeamMode.SWEEP
    return BeamMode.FOCUS


# ---------------------------------------------------------------------------
# Beam-steering adapter
# ---------------------------------------------------------------------------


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

        # Learnable beam geometry.
        # ``beam_gate`` is a plain scalar initialised to 0 so the beam term
        # vanishes at initialisation - together with zero-init on
        # ``lora_up``, this guarantees the adapter is a numerical identity
        # at ``forward`` time, matching the LoRA convention and preventing
        # an untrained adapter from degrading baseline evaluations.
        self.log_beam_width = nn.Parameter(torch.tensor(math.log(8.0)))
        self.beam_gate = nn.Parameter(torch.zeros(1))

        # Channel directions (not trainable; they come from the offline SVD).
        # ``.copy()`` guards against non-writable numpy views (e.g. arrays
        # decoded from base64 buffers by :meth:`ChannelMap.load`), which
        # otherwise trigger PyTorch's read-only-tensor warning.
        if isinstance(channel_directions, np.ndarray):
            channel_directions = torch.from_numpy(np.ascontiguousarray(channel_directions))
        self.register_buffer(
            "channel_directions", channel_directions.detach().float()
        )

    # ---- beam envelope helpers ----------------------------------------

    def _envelope(
        self, seq_len: int, mode: BeamMode, device: torch.device
    ) -> torch.Tensor:
        """Return a ``(T,)`` non-negative envelope for the active mode."""
        if seq_len <= 0:
            return torch.zeros(0, device=device, dtype=torch.float32)
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        # dtype of beam parameters depends on model precision; cast width to
        # float32 for stable envelope math, then downcast on output.
        width = torch.exp(self.log_beam_width.float()).clamp(min=1.0)
        if mode == BeamMode.FOCUS:
            center = float(seq_len - 1)  # lookup end of sequence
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
        # normalise so the envelope sums to sqrt(T) (energy-preserving).
        # guard against degenerate all-zero envelopes (shouldn't happen for
        # any of the three modes, but defends against future extensions)
        denom = env.sum().clamp(min=1e-6)
        env = env / denom * math.sqrt(max(seq_len, 1))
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
            )

        # LoRA contribution: low-rank delta. Zero at initialisation because
        # ``lora_up.weight`` is zero-initialised.
        delta = self.lora_up(self.lora_down(hidden_states))

        # Beam modulation: envelope weights each position, then we pull the
        # delta toward the channel direction proportional to alignment.
        # ``beam_gate`` is zero at init so this term vanishes; training can
        # move it freely positive or negative.
        env = self._envelope(seq_len, mode, hidden_states.device)
        alignment = self._channel_projection(hidden_states)  # (B, T)
        modulation = (alignment * env.unsqueeze(0)).unsqueeze(-1)  # (B, T, 1)
        top = self.channel_directions[0]  # (d_model,)

        # Final delta: LoRA output + gated directional beam bias. Cast
        # back to the host's dtype so ``hidden + delta`` stays precision-
        # consistent when the host model is in bf16 or fp16.
        delta = delta + self.beam_gate * modulation * top
        return delta.to(hidden_states.dtype)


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


def unpatch(model: nn.Module) -> nn.Module:
    """Remove SOFAR adapters and hooks from a previously :func:`patch` -ed model.

    Idempotent: returns ``model`` unchanged if it was never patched. Calling
    this before :func:`patch` is safe and recommended when you want to swap
    ChannelMaps in-place without accumulating hook handles.
    """
    handles = getattr(model, "sofar_hook_handles", [])
    for h in handles:
        try:
            h.remove()
        except Exception:
            # handles may have been removed already; swallow defensively
            pass
    for attr in ("sofar_adapters", "sofar_hook_handles", "sofar_channel_map"):
        if hasattr(model, attr):
            delattr(model, attr)
    return model


def patch(
    model: nn.Module,
    channel_map: ChannelMap,
    *,
    rank: int = 8,
    top_k_directions: int = 4,
    seed: int | None = None,
    freeze_base: bool = True,
) -> nn.Module:
    """Inject beam-steering adapters into every attention block.

    Registers a ``forward_pre_hook`` on each attention module that adds the
    adapter's beam-modulated delta to the incoming hidden states. The host
    model is returned mutated; the original ``forward`` methods are untouched
    so the model still runs end-to-end.

    Calling :func:`patch` twice on the same model is safe: any previously
    attached SOFAR hooks and adapters are removed first via :func:`unpatch`.

    Args:
        model: A HuggingFace model. Must have been used to build
            ``channel_map`` (architecture mismatch raises).
        channel_map: Output of :func:`sofar.map_channels`.
        rank: LoRA rank per adapter. Must be positive.
        top_k_directions: How many ChannelMap directions to carry per layer.
            Must be positive.
        seed: If set, torch's RNG is temporarily seeded during adapter
            construction so LoRA weights are deterministic across runs.
            The caller's RNG state is restored on return.
        freeze_base: When ``True`` (default, LoRA convention), the host
            model's parameters are set to ``requires_grad=False`` and only
            the adapter parameters remain trainable. Set to ``False`` if
            you intend to fine-tune base weights alongside the adapter.

    Returns:
        The same model instance, now with :class:`BeamSteeringAdapter`
        modules registered under ``model.sofar_adapters`` and hooks attached.
    """
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    if top_k_directions <= 0:
        raise ValueError(f"top_k_directions must be positive, got {top_k_directions}")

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

    # Idempotent: clear any previously attached adapters and hooks.
    unpatch(model)

    # Optionally seed torch's RNG locally so LoRA init is reproducible,
    # then restore the caller's RNG state on exit. Wrapped in try/finally
    # so that any exception thrown while building adapters does NOT leak
    # the caller's RNG state - even if a future refactor adds raise-points
    # after the seed mutation.
    saved_rng = torch.random.get_rng_state() if seed is not None else None
    if seed is not None:
        torch.manual_seed(int(seed))

    adapters = nn.ModuleList()
    hook_handles: list = []

    try:
        # Move adapters onto the host model's device + dtype so the delta
        # is addable to ``hidden_states`` without a cross-device transfer.
        try:
            host_param = next(model.parameters())
            host_device, host_dtype = host_param.device, host_param.dtype
        except StopIteration:
            host_device, host_dtype = torch.device("cpu"), torch.float32

        for layer_idx, attn in enumerate(attns):
            layer_channels = channel_map.layer(layer_idx).top_k(top_k_directions)
            adapter = BeamSteeringAdapter(
                d_model=channel_map.d_model,
                channel_directions=layer_channels.directions,
                rank=rank,
                num_layers=channel_map.num_layers,
                layer_idx=layer_idx,
            ).to(device=host_device, dtype=host_dtype)
            adapters.append(adapter)

            def make_hook(a: BeamSteeringAdapter):
                def hook(_module: nn.Module, args: tuple, kwargs: dict):
                    # Find hidden_states either positionally or by kwarg name.
                    new_args = args
                    if (
                        args
                        and isinstance(args[0], torch.Tensor)
                        and args[0].ndim == 3
                    ):
                        hidden = args[0]
                        delta = a(hidden)
                        new_args = (hidden + delta,) + tuple(args[1:])
                        return (new_args, kwargs)
                    for key in ("hidden_states", "x", "input"):
                        val = kwargs.get(key)
                        if isinstance(val, torch.Tensor) and val.ndim == 3:
                            delta = a(val)
                            new_kwargs = dict(kwargs)
                            new_kwargs[key] = val + delta
                            return (new_args, new_kwargs)
                    return None  # no (B,T,d) tensor found; leave unmodified

                return hook

            handles = attn.register_forward_pre_hook(
                make_hook(adapter), with_kwargs=True
            )
            hook_handles.append(handles)

        model.sofar_adapters = adapters
        model.sofar_hook_handles = hook_handles
        model.sofar_channel_map = channel_map

        if freeze_base:
            # LoRA convention: only the adapter is trainable at init.
            for p in model.parameters():
                p.requires_grad_(False)
            for p in adapters.parameters():
                p.requires_grad_(True)
    finally:
        # Always restore the caller's RNG, even if adapter construction
        # raised partway through. Otherwise downstream randomness in the
        # caller would silently inherit our local seed.
        if saved_rng is not None:
            torch.random.set_rng_state(saved_rng)

    return model
