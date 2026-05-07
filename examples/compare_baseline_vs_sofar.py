# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""
Example: compare baseline vs SOFAR-patched on a single causal LM
================================================================

End-to-end demonstration of the three-stage SOFAR workflow as a quick
A/B comparison **without** the training step (so it runs in a minute on
CPU). For a comparison that *includes* training, see
``examples/run_demo.py``, which adds a third arm (SOFAR-trained).

What this script does:

1. Load a pretrained HuggingFace causal LM.
2. Compute its ChannelMap via offline SVD.
3. Patch with SOFAR (untrained, identity-at-init).
4. Run a small benchmark on both and print the comparison.

Because the adapter is identity at init, this script reports zero delta
on every metric - that is the point. It demonstrates the LoRA-convention
guarantee: a freshly patched model is numerically indistinguishable from
the baseline. The training delta lives in ``examples/run_demo.py``.

Usage::

    python examples/compare_baseline_vs_sofar.py                      # gpt2
    python examples/compare_baseline_vs_sofar.py --model gpt2-medium  # 355M
    python examples/compare_baseline_vs_sofar.py --model mistralai/Mistral-7B-v0.1
        # GPU recommended for any 7B+ model

For Llama-3 / gated models, ensure your HuggingFace credentials have
access first (``huggingface-cli login``), then pass the model identifier
on the ``--model`` flag.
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
