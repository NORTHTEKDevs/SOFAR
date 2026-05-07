# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""
Bundle export / import: distribute a trained SOFAR deployment as a single
directory.

Today, deploying a trained SOFAR adapter requires three artifacts:

- The HuggingFace base model (downloaded from the Hub by name)
- A ``channel_map.json`` produced by :func:`sofar.map_channels`
- A ``sofar_adapters.pt`` produced by :func:`sofar.train_adapter`

This module bundles them into a single directory with metadata so a
licensee can ship one folder to deployment and a customer can do
``sofar.from_pretrained(path)`` to get a ready-to-run SOFAR-patched model.

Note: this is **not** a "merge into base weights" - SOFAR's hook-based
design cannot fuse into base weights without architectural changes (see
LIMITATIONS in README). The bundle preserves the (model + map + adapter)
triple as the smallest reproducible unit.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

from sofar.attention import patch
from sofar.mapper import ChannelMap
from sofar.training import load_adapter_checkpoint, save_adapter_checkpoint


_BUNDLE_VERSION = 1
_MANIFEST_NAME = "sofar_bundle.json"


def _safe_bundle_path(bundle: Path, name: str, key: str) -> Path:
    """Resolve ``name`` relative to ``bundle`` and refuse path-traversal.

    Defends against malicious manifests with entries like ``../../etc/passwd``
    by requiring the resolved candidate stay inside the bundle directory.
    """
    candidate = (bundle / name).resolve()
    try:
        candidate.relative_to(bundle)
    except ValueError as exc:
        raise ValueError(
            f"manifest entry {key}={name!r} resolves outside the "
            f"bundle directory ({candidate}); refusing to load"
        ) from exc
    return candidate


def export_bundle(
    patched_model: nn.Module,
    out_dir: str | Path,
    *,
    base_model_name: str | None = None,
    notes: str | None = None,
) -> Path:
    """Write a self-contained SOFAR deployment bundle to ``out_dir``.

    The resulting directory contains:

    - ``model/``               HuggingFace ``save_pretrained`` output
    - ``channel_map.json``     SVD result used to patch
    - ``sofar_adapters.pt``    adapter state_dict
    - ``sofar_bundle.json``    manifest with version, timestamp, base model name

    Args:
        patched_model: A SOFAR-patched HuggingFace causal LM (call
            :func:`sofar.patch` first).
        out_dir: Destination directory; created if missing, overwritten if
            present.
        base_model_name: Optional override for the base-model identifier
            written into the manifest. Defaults to the patched model's
            ``config._name_or_path``.
        notes: Optional free-text notes (e.g. "trained on legal corpus,
            v0.4.0, 96 steps") embedded in the manifest.

    Returns:
        :class:`pathlib.Path` to the written directory.
    """
    if not hasattr(patched_model, "sofar_adapters"):
        raise RuntimeError(
            "model has no sofar_adapters - call sofar.patch() first."
        )
    if not hasattr(patched_model, "sofar_channel_map"):
        raise RuntimeError(
            "model has no sofar_channel_map - did you patch with the "
            "current API?"
        )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Save the underlying HuggingFace model. ``save_pretrained`` writes
    # config.json + model.safetensors (or pytorch_model.bin) to the dir.
    # We DETACH the SOFAR sub-modules before save so the base-model
    # safetensors does not duplicate the adapter / encoder state - that
    # state is written separately to ``sofar_adapters.pt``. Pre-R23 the
    # bundle stored every adapter weight twice (once in safetensors,
    # silently ignored on reload, plus once in sofar_adapters.pt),
    # which on a 70B host model would have nearly doubled export size.
    (out / "model").mkdir(exist_ok=True)
    detached: dict[str, nn.Module] = {}
    for attr in ("sofar_adapters", "sofar_encoder"):
        if hasattr(patched_model, attr):
            detached[attr] = getattr(patched_model, attr)
            delattr(patched_model, attr)
    try:
        patched_model.save_pretrained(out / "model")
    finally:
        # Re-attach so the model is usable post-export and the next
        # save_adapter_checkpoint call still finds sofar_adapters.
        for attr, val in detached.items():
            setattr(patched_model, attr, val)

    # Save the adapter state dict + channel map.
    save_adapter_checkpoint(patched_model, out / "sofar_adapters.pt")
    patched_model.sofar_channel_map.save(out / "channel_map.json")

    cfg = getattr(patched_model, "config", None)
    resolved_base = (
        base_model_name
        or getattr(cfg, "_name_or_path", None)
        or "unknown"
    )

    manifest: dict[str, Any] = {
        "sofar_bundle_version": _BUNDLE_VERSION,
        "sofar_version": _read_sofar_version(),
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "base_model": resolved_base,
        "architecture": patched_model.sofar_channel_map.architecture,
        "num_layers": patched_model.sofar_channel_map.num_layers,
        "d_model": patched_model.sofar_channel_map.d_model,
        "adapter_rank": _peek_adapter_rank(patched_model),
        "top_k_directions": _peek_adapter_topk(patched_model),
        # Whether this bundle was exported from a model patched with the
        # FrequencyLayeredEncoder hook. ``from_pretrained`` re-applies the
        # same wiring so the (encoder + adapter) pair stays coupled.
        "use_frequency_encoder": hasattr(patched_model, "sofar_encoder"),
        "encoder_mid_window": (
            int(patched_model.sofar_encoder.mid.window_size)
            if hasattr(patched_model, "sofar_encoder") else None
        ),
        "files": {
            "model_dir": "model",
            "channel_map": "channel_map.json",
            "adapter_state": "sofar_adapters.pt",
        },
        "notes": notes,
    }
    (out / _MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return out


def from_pretrained(
    bundle_dir: str | Path,
    *,
    rank: int | None = None,
    top_k_directions: int | None = None,
    seed: int = 42,
):
    """Load a SOFAR bundle as a ready-to-use ``(model, tokenizer)`` pair.

    Reverse of :func:`export_bundle`. Reads the manifest, loads the
    HuggingFace model from ``model/``, applies the ChannelMap via
    :func:`sofar.patch`, then loads the adapter state.

    Args:
        bundle_dir: Path to a directory previously written by
            :func:`export_bundle`.
        rank: LoRA rank override; if None, inferred from manifest.
        top_k_directions: Override top-K directions; if None, inferred.
        seed: Determinism seed (matters only on first patch before adapter
            state is loaded over the random init).

    Returns:
        ``(patched_model, tokenizer)`` tuple. Tokenizer is loaded from the
        bundled ``model/`` directory if available, otherwise from the
        manifest's ``base_model`` identifier.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bundle = Path(bundle_dir).resolve()
    if not bundle.is_dir():
        raise FileNotFoundError(
            f"bundle directory does not exist: {bundle}"
        )
    manifest_path = bundle / _MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"no SOFAR manifest at {manifest_path}; "
            "is this directory a SOFAR bundle?"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bundle_version = manifest.get("sofar_bundle_version")
    if bundle_version != _BUNDLE_VERSION:
        if (
            isinstance(bundle_version, int)
            and bundle_version > _BUNDLE_VERSION
        ):
            raise ValueError(
                f"bundle version {bundle_version} is newer than this "
                f"SOFAR install supports (max {_BUNDLE_VERSION}). "
                "Upgrade SOFAR (`pip install -U sofar`) or ask the bundle "
                "publisher for a v"
                f"{_BUNDLE_VERSION}-compatible export."
            )
        raise ValueError(
            f"unsupported bundle version {bundle_version}; "
            f"expected {_BUNDLE_VERSION}. Bundle may be corrupt or from "
            "a SOFAR fork."
        )

    # Resolve every file path relative to the bundle root via the
    # module-level helper, which refuses path-traversal entries.
    files = manifest.get("files") or {}
    model_dir = _safe_bundle_path(
        bundle, files.get("model_dir", "model"), "model_dir",
    )
    channel_map_path = _safe_bundle_path(
        bundle, files.get("channel_map", "channel_map.json"), "channel_map",
    )
    adapter_path = _safe_bundle_path(
        bundle, files.get("adapter_state", "sofar_adapters.pt"), "adapter_state",
    )

    model = AutoModelForCausalLM.from_pretrained(model_dir)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
    except (OSError, ValueError) as exc:
        # Fall back to base-model identifier if tokenizer wasn't bundled.
        # Refuse the fallback if the manifest never recorded a real base
        # (export_bundle writes "unknown" when config._name_or_path is
        # missing), since AutoTokenizer.from_pretrained("unknown") raises a
        # confusing HuggingFace error rather than a SOFAR-shaped one.
        base = manifest.get("base_model")
        if not base or base == "unknown":
            raise FileNotFoundError(
                f"bundle at {bundle} has no tokenizer in {model_dir} and "
                f"manifest base_model={base!r} is not a resolvable identifier"
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    channel_map = ChannelMap.load(channel_map_path)
    inferred_rank = rank or int(manifest.get("adapter_rank") or 8)
    inferred_topk = top_k_directions or int(manifest.get("top_k_directions") or 4)
    use_encoder = bool(manifest.get("use_frequency_encoder", False))
    encoder_mid_window = int(manifest.get("encoder_mid_window") or 128)
    patched = patch(
        model, channel_map, rank=inferred_rank,
        top_k_directions=inferred_topk, seed=seed, freeze_base=True,
        use_frequency_encoder=use_encoder,
        encoder_mid_window=encoder_mid_window,
    )
    load_adapter_checkpoint(patched, adapter_path)
    patched.eval()
    return patched, tokenizer


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _peek_adapter_rank(model: nn.Module) -> int | None:
    """Return the adapter LoRA rank if every adapter agrees, else None.

    SOFAR currently constrains all adapters to share a single rank
    (``patch(model, ..., rank=...)`` applies one value everywhere), so
    inspecting only adapter[0] would normally suffice. We iterate and
    verify so the manifest never lies after a future schema change that
    relaxes this constraint.
    """
    if not hasattr(model, "sofar_adapters") or len(model.sofar_adapters) == 0:
        return None
    ranks = {int(a.lora_down.weight.shape[0]) for a in model.sofar_adapters}
    if len(ranks) != 1:
        # Heterogeneous; refuse to fix one number into the manifest.
        return None
    return ranks.pop()


def _peek_adapter_topk(model: nn.Module) -> int:
    """Return the per-adapter ``top_k_directions``; 0 if absent or mixed.

    Same rationale as :func:`_peek_adapter_rank`: defensive against future
    adapter heterogeneity. Returns 0 (not None) so the manifest field
    always serializes as a JSON number.
    """
    if not hasattr(model, "sofar_adapters") or len(model.sofar_adapters) == 0:
        return 0
    topks = {int(a.channel_directions.shape[0]) for a in model.sofar_adapters}
    if len(topks) != 1:
        return 0
    return topks.pop()


def _read_sofar_version() -> str:
    try:
        import sofar
        return getattr(sofar, "__version__", "unknown")
    except Exception:
        return "unknown"
