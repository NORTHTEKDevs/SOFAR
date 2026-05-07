# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""
LangChain integration: drop a SOFAR-patched model into any LangChain
pipeline as a near-zero-overhead replacement for the unpatched model.

Because SOFAR is a forward-pre-hook on the underlying HuggingFace model,
it works transparently with anything that wraps a HuggingFace pipeline.
This file shows the canonical pattern.

Run::

    pip install langchain langchain-community
    python examples/langchain_integration.py
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_sofar_chain(
    model_name: str,
    channel_map_path: str | None = None,
    adapter_checkpoint: str | None = None,
    rank: int = 8,
    seed: int = 42,
):
    """Construct a LangChain LLM wrapping a SOFAR-patched HF model.

    Returns a tuple ``(llm, tokenizer)`` where ``llm`` is a
    ``langchain_community.llms.HuggingFacePipeline`` ready to plug into
    any LangChain agent, retrieval chain, or prompt template.

    Args:
        model_name: HuggingFace model identifier (e.g. ``"gpt2"``,
            ``"meta-llama/Meta-Llama-3-8B"``).
        channel_map_path: Path to a precomputed ChannelMap JSON. If None,
            we run :func:`sofar.map_channels` on the fly.
        adapter_checkpoint: Path to a trained ``sofar_adapters.pt``. If
            None, the adapter starts at identity (no effect on output).
        rank: LoRA rank for the adapter.
        seed: Determinism seed for adapter initialisation.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    from sofar import (
        ChannelMap, load_adapter_checkpoint, map_channels, patch,
    )

    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if channel_map_path and Path(channel_map_path).exists():
        channel_map = ChannelMap.load(channel_map_path)
    else:
        channel_map = map_channels(model, model_name=model_name, top_k=16)

    patched = patch(
        model, channel_map, rank=rank, top_k_directions=4,
        seed=seed, freeze_base=True,
    )
    if adapter_checkpoint:
        load_adapter_checkpoint(patched, adapter_checkpoint)

    # Wrap as a LangChain LLM. Lazy import so the rest of the file is
    # importable without langchain installed.
    try:
        from langchain_community.llms import HuggingFacePipeline
    except ImportError as exc:
        raise ImportError(
            "langchain integration requires `langchain` and "
            "`langchain-community`. Install with `pip install "
            "langchain langchain-community`."
        ) from exc

    hf_pipe = pipeline(
        "text-generation",
        model=patched,
        tokenizer=tokenizer,
        max_new_tokens=128,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    llm = HuggingFacePipeline(pipeline=hf_pipe)
    return llm, tokenizer


def demo() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--channel-map", default=None)
    parser.add_argument("--adapter", default=None)
    args = parser.parse_args()

    llm, _tok = build_sofar_chain(
        args.model, args.channel_map, args.adapter,
    )

    # Example: simple prompt
    prompt = (
        "Important: the meeting code is 9821. "
        "Several pleasantries follow that have nothing to do with the code. "
        "The weather has been agreeable. Coffee was excellent. "
        "Logistics for the offsite are still being finalised. "
        "Question: what was the meeting code? Answer:"
    )
    print("Prompt:", prompt)
    print("Output:", llm.invoke(prompt))
    return 0


if __name__ == "__main__":
    raise SystemExit(demo())
