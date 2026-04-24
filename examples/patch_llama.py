# CONFIDENTIAL - PATENT PENDING
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
# Copyright (c) 2026 Kristian Baer / NORTHTEKDevs / Northtek.io
"""
Example: patch a Llama-3 model with SOFAR beam-steering attention
=================================================================

End-to-end demonstration of the three-stage SOFAR workflow:

1. Load a pretrained transformer.
2. Compute its ChannelMap via offline SVD.
3. Inject the beam-steering adapter and compare long-context behaviour.

Run with::

    python examples/patch_llama.py --model meta-llama/Meta-Llama-3-8B

GPT-2 works out of the box for smoke testing (``--model gpt2``) and does not
require a HuggingFace access token.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="gpt2",
        help="HuggingFace model name. Use 'gpt2' for a free smoke test."
    )
    parser.add_argument(
        "--channel-map", default=None,
        help="Path to pre-computed ChannelMap JSON (optional)."
    )
    parser.add_argument(
        "--context-lengths", default="512,1024",
        help="Comma-separated context lengths for benchmarking."
    )
    parser.add_argument(
        "--suite", default="needle",
        help="Benchmark suite(s), comma-separated."
    )
    parser.add_argument(
        "--rank", type=int, default=8,
        help="LoRA rank for the beam-steering adapter."
    )
    args = parser.parse_args(argv)

    # Import here so --help works without torch installed
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sofar import map_channels, patch
    from sofar.benchmarks import run_benchmark
    from sofar.mapper import ChannelMap

    context_lengths = [int(x) for x in args.context_lengths.split(",")]
    suites = [s.strip() for s in args.suite.split(",")]

    print(f"[1/4] Loading {args.model} ...")
    model = AutoModelForCausalLM.from_pretrained(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.channel_map and Path(args.channel_map).exists():
        print(f"[2/4] Loading ChannelMap from {args.channel_map}")
        channel_map = ChannelMap.load(args.channel_map)
    else:
        print("[2/4] Computing ChannelMap (SVD over all layers) ...")
        channel_map = map_channels(model, model_name=args.model, top_k=16)
        cm_out = f"{args.model.replace('/', '_')}_channels.json"
        channel_map.save(cm_out)
        print(f"     -> saved {cm_out}")

    print("[3/4] Benching baseline ...")
    baseline = run_benchmark(
        model, suite=suites, context_lengths=context_lengths,
        tokenizer=tokenizer, patched=False, model_name=args.model,
    )

    print("[4/4] Patching + benching SOFAR ...")
    patched = patch(model, channel_map, rank=args.rank, top_k_directions=8)
    sofar_results = run_benchmark(
        patched, suite=suites, context_lengths=context_lengths,
        tokenizer=tokenizer, patched=True, model_name=args.model,
    )

    # Print a quick comparison
    print("\n=== Comparison ===")
    for suite_name in suites:
        print(f"\n[{suite_name}]")
        b = baseline.suites.get(suite_name)
        s = sofar_results.suites.get(suite_name)
        if b is None or s is None:
            continue
        for length in context_lengths:
            bv = b.accuracy_at(length)
            sv = s.accuracy_at(length)
            delta = sv - bv
            print(
                f"  ctx={length:>6d}  baseline={bv:.3f}  sofar={sv:.3f}  "
                f"delta={delta:+.3f}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
