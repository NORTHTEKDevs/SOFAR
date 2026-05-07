# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""
Generic integration patterns for SOFAR — no LangChain required.

A SOFAR-patched HuggingFace model is just a standard HF causal LM with
forward hooks attached. Anything that calls ``model.forward()`` or
``model.generate()`` works unchanged. This file shows three concrete
wrapper patterns you can drop into your own stack:

1. ``SofarLLM``      — a minimal callable wrapping ``model.generate()``
2. ``serve_fastapi`` — OpenAI-compatible chat completions HTTP API
3. ``stream_tokens`` — generator yielding tokens one at a time

Pick the one that matches your stack. Modify freely; this is a template,
not a frozen interface.

Run::

    pip install fastapi uvicorn         # for serve_fastapi only
    python examples/generic_wrapper.py demo
    python examples/generic_wrapper.py serve --port 8080
    python examples/generic_wrapper.py stream
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator


# ---------------------------------------------------------------------------
# Shared model loader
# ---------------------------------------------------------------------------


def load_sofar_model(
    model_name: str = "gpt2",
    channel_map_path: str | None = None,
    adapter_checkpoint: str | None = None,
    rank: int = 8,
    seed: int = 42,
):
    """Load a HuggingFace causal LM, patch with SOFAR, optionally load
    a trained adapter checkpoint. Returns ``(model, tokenizer)``.

    No SOFAR-specific magic happens after this point. The returned model
    is a vanilla HuggingFace ``PreTrainedModel`` that you can use anywhere
    a HuggingFace model is expected.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    if adapter_checkpoint and Path(adapter_checkpoint).exists():
        load_adapter_checkpoint(patched, adapter_checkpoint)
    patched.eval()
    return patched, tokenizer


# ---------------------------------------------------------------------------
# Pattern 1 — minimal callable LLM
# ---------------------------------------------------------------------------


class SofarLLM:
    """Smallest possible SOFAR wrapper: ``llm(prompt)`` returns a string.

    Use this when your stack just wants a function call. No async, no
    streaming, no tool calling — just text in, text out.
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        channel_map_path: str | None = None,
        adapter_checkpoint: str | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ):
        self.model, self.tokenizer = load_sofar_model(
            model_name, channel_map_path, adapter_checkpoint,
        )
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def __call__(self, prompt: str, **overrides: Any) -> str:
        import torch

        max_new = overrides.get("max_new_tokens", self.max_new_tokens)
        temp = overrides.get("temperature", self.temperature)
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        ids = ids.to(next(self.model.parameters()).device)
        with torch.no_grad():
            out = self.model.generate(
                ids,
                max_new_tokens=max_new,
                do_sample=temp > 0.0,
                temperature=max(temp, 1e-5),
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out[0, ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Pattern 2 — OpenAI-compatible HTTP API (FastAPI)
# ---------------------------------------------------------------------------


def serve_fastapi(
    *,
    host: str = "0.0.0.0",
    port: int = 8080,
    model_name: str = "gpt2",
    channel_map_path: str | None = None,
    adapter_checkpoint: str | None = None,
) -> None:
    """Run an OpenAI-compatible chat-completions API on top of SOFAR.

    Implements ``/v1/chat/completions`` with the minimum surface needed
    for OpenAI client libraries to talk to it. Add streaming, tool
    calling, etc. as your stack requires.
    """
    try:
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse
        import uvicorn
    except ImportError as exc:
        raise ImportError(
            "Generic wrapper FastAPI server requires fastapi + uvicorn. "
            "Install with `pip install fastapi uvicorn`."
        ) from exc

    llm = SofarLLM(
        model_name=model_name,
        channel_map_path=channel_map_path,
        adapter_checkpoint=adapter_checkpoint,
    )

    app = FastAPI(title="SOFAR OpenAI-compatible API", version="0.3.0")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "model": model_name}

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: dict):
        messages = payload.get("messages", [])
        # Flatten chat into a single prompt; production deployments should
        # use the model's official chat template instead.
        prompt_parts = []
        for msg in messages:
            role = msg.get("role", "user").upper()
            prompt_parts.append(f"{role}: {msg.get('content', '')}")
        prompt_parts.append("ASSISTANT:")
        prompt = "\n".join(prompt_parts)
        completion = llm(
            prompt,
            max_new_tokens=payload.get("max_tokens", 256),
            temperature=payload.get("temperature", 0.0),
        )
        now = int(time.time())
        return JSONResponse({
            "id": f"cmpl-sofar-{now}",
            "object": "chat.completion",
            "created": now,
            "model": f"sofar/{model_name}",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": completion},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": len(prompt) // 4,  # crude estimate
                "completion_tokens": len(completion) // 4,
                "total_tokens": (len(prompt) + len(completion)) // 4,
            },
        })

    print(f"[generic_wrapper] serving SOFAR/{model_name} on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


# ---------------------------------------------------------------------------
# Pattern 3 — token streaming generator
# ---------------------------------------------------------------------------


def stream_tokens(
    prompt: str,
    *,
    model_name: str = "gpt2",
    channel_map_path: str | None = None,
    adapter_checkpoint: str | None = None,
    max_new_tokens: int = 64,
) -> Iterator[str]:
    """Yield generated tokens one at a time as decoded strings.

    Useful for terminal UIs, websocket streaming, or any place you want
    progressive output rather than waiting for the whole completion.
    """
    import torch

    model, tokenizer = load_sofar_model(
        model_name, channel_map_path, adapter_checkpoint,
    )
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    ids = ids.to(next(model.parameters()).device)
    past = None
    for _ in range(max_new_tokens):
        with torch.no_grad():
            out = model(input_ids=ids if past is None else ids[:, -1:],
                        past_key_values=past, use_cache=True)
        logits = out.logits[0, -1]
        past = out.past_key_values
        next_id = int(torch.argmax(logits).item())
        if next_id == tokenizer.eos_token_id:
            break
        ids = torch.cat([ids, torch.tensor([[next_id]], device=ids.device)], dim=-1)
        yield tokenizer.decode([next_id], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run SofarLLM on a single prompt.")
    p_demo.add_argument("--model", default="gpt2")
    p_demo.add_argument("--prompt", default=(
        "Important: the meeting code is 9821. "
        "Various unrelated facts follow. "
        "Question: what was the meeting code? Answer:"
    ))

    p_serve = sub.add_parser("serve", help="Run OpenAI-compatible HTTP API.")
    p_serve.add_argument("--model", default="gpt2")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--channel-map", default=None)
    p_serve.add_argument("--adapter", default=None)

    p_stream = sub.add_parser("stream", help="Stream tokens from one prompt.")
    p_stream.add_argument("--model", default="gpt2")
    p_stream.add_argument("--prompt", default="Hello, my name is")

    args = parser.parse_args(argv)

    if args.cmd == "demo":
        llm = SofarLLM(model_name=args.model)
        out = llm(args.prompt)
        print(f"prompt:     {args.prompt}")
        print(f"completion: {out}")
        return 0
    if args.cmd == "serve":
        serve_fastapi(
            host=args.host, port=args.port,
            model_name=args.model,
            channel_map_path=args.channel_map,
            adapter_checkpoint=args.adapter,
        )
        return 0
    if args.cmd == "stream":
        sys.stdout.write(args.prompt)
        sys.stdout.flush()
        for tok in stream_tokens(args.prompt, model_name=args.model):
            sys.stdout.write(tok)
            sys.stdout.flush()
        sys.stdout.write("\n")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
