# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""
SOFAR end-to-end demo: map channels, train the adapter, benchmark
baseline vs untrained vs trained, write BENCHMARKS.md and a JSON
results bundle.

Defaults are tuned for a CPU-only laptop run on GPT-2-small (124M).
For larger-model sweeps, scale ``--corpus-size``, ``--ctx-chars``, and
``--bench-lengths`` and run on a GPU host.

    python examples/run_demo.py                     # default GPT-2 small
    python examples/run_demo.py --quick             # 4-minute smoke run
    python examples/run_demo.py --model distilgpt2  # smaller variant
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sofar import (
    ChannelMap,
    TrainingConfig,
    make_synthetic_corpus,
    map_channels,
    patch,
    save_adapter_checkpoint,
    train_adapter,
    unpatch,
)
from sofar.benchmarks import BenchmarkResults, run_benchmark


def _resolve_lengths(spec: str) -> list[int]:
    parts = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not parts:
        raise ValueError("empty --bench-lengths")
    return parts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt2",
                        help="HuggingFace causal LM identifier.")
    parser.add_argument("--quick", action="store_true",
                        help="Faster preset: 16 examples, 1 epoch, 2 lengths.")
    parser.add_argument("--corpus-size", type=int, default=None,
                        help="Override calibration corpus size.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--bench-lengths", default=None,
                        help="Comma-separated context lengths for bench.")
    parser.add_argument("--bench-samples", type=int, default=None,
                        help="Samples per needle position per length.")
    parser.add_argument("--ctx-chars", type=int, default=None,
                        help="Calibration prompt length in chars.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/demo",
                        help="Where to drop JSON + BENCHMARKS.md.")
    args = parser.parse_args(argv)

    # Quick mode defaults
    if args.quick:
        corpus_size = args.corpus_size or 16
        epochs = args.epochs or 1
        lengths = _resolve_lengths(args.bench_lengths or "256,512")
        samples = args.bench_samples or 4
        ctx_chars = args.ctx_chars or 400
    else:
        corpus_size = args.corpus_size or 48
        epochs = args.epochs or 2
        lengths = _resolve_lengths(args.bench_lengths or "256,512,768")
        samples = args.bench_samples or 6
        ctx_chars = args.ctx_chars or 600

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[demo] output dir: {out_dir.resolve()}")
    print(
        f"[demo] config: model={args.model} corpus={corpus_size} epochs={epochs} "
        f"rank={args.rank} top_k={args.top_k} lengths={lengths} samples={samples}"
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("[demo] loading model + tokenizer ...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[demo] loaded {args.model} ({n_params/1e6:.1f}M params) in "
        f"{time.time()-t0:.1f}s"
    )

    print("[demo] mapping channels (SVD on residual streams) ...")
    t0 = time.time()
    channel_map = map_channels(model, model_name=args.model, top_k=16)
    cm_path = out_dir / "channel_map.json"
    channel_map.save(cm_path)
    print(
        f"[demo] ChannelMap: {channel_map.num_layers} layers, d={channel_map.d_model}, "
        f"saved -> {cm_path} ({time.time()-t0:.1f}s)"
    )

    # ----- BASELINE ---------------------------------------------------------
    print("[demo] running BASELINE benchmark ...")
    t0 = time.time()
    baseline = run_benchmark(
        model,
        suite=["needle", "fidelity"],
        context_lengths=lengths,
        tokenizer=tokenizer,
        patched=False,
        model_name=args.model,
        seed=args.seed,
        samples=samples,
    )
    baseline.save(out_dir / "baseline.json")
    print(f"[demo] baseline done in {time.time()-t0:.1f}s")

    # ----- UNTRAINED PATCHED ------------------------------------------------
    print("[demo] patching + benchmarking SOFAR (UNTRAINED, identity-at-init) ...")
    t0 = time.time()
    patched = patch(model, channel_map, rank=args.rank, top_k_directions=args.top_k,
                    seed=args.seed, freeze_base=True)
    untrained = run_benchmark(
        patched,
        suite=["needle", "fidelity"],
        context_lengths=lengths,
        tokenizer=tokenizer,
        patched=True,
        model_name=f"{args.model}-untrained",
        seed=args.seed,
        samples=samples,
    )
    untrained.save(out_dir / "sofar_untrained.json")
    print(f"[demo] untrained done in {time.time()-t0:.1f}s")

    # ----- TRAIN ------------------------------------------------------------
    print(f"[demo] training adapter for {epochs} epoch(s) on {corpus_size} examples ...")
    corpus = make_synthetic_corpus(n=corpus_size, ctx_chars=ctx_chars, seed=args.seed)
    cfg = TrainingConfig(
        epochs=epochs,
        learning_rate=args.lr,
        max_length=max(lengths) // 2,  # train on shorter sequences than we bench
        log_every=max(1, corpus_size // 4),
        seed=args.seed,
    )
    t0 = time.time()
    train_result = train_adapter(patched, tokenizer, corpus, config=cfg)
    print(
        f"[demo] training done: {train_result.steps} steps, "
        f"loss {train_result.initial_loss:.3f} -> {train_result.final_loss:.3f} "
        f"(delta {train_result.loss_delta:+.3f}, best {train_result.best_loss:.3f}), "
        f"{train_result.seconds_elapsed:.1f}s"
    )
    save_adapter_checkpoint(patched, out_dir / "sofar_adapters.pt")
    (out_dir / "training_result.json").write_text(
        json.dumps(train_result.to_json(), indent=2), encoding="utf-8"
    )

    # ----- TRAINED PATCHED --------------------------------------------------
    print("[demo] running SOFAR (TRAINED) benchmark ...")
    t0 = time.time()
    trained = run_benchmark(
        patched,
        suite=["needle", "fidelity"],
        context_lengths=lengths,
        tokenizer=tokenizer,
        patched=True,
        model_name=f"{args.model}-trained",
        seed=args.seed,
        samples=samples,
    )
    trained.save(out_dir / "sofar_trained.json")
    print(f"[demo] trained-bench done in {time.time()-t0:.1f}s")

    # ----- REPORT -----------------------------------------------------------
    report_path = out_dir / "BENCHMARKS.md"
    _write_report(
        report_path,
        model_name=args.model,
        n_params=n_params,
        baseline=baseline,
        untrained=untrained,
        trained=trained,
        train_result=train_result,
        config={
            "corpus_size": corpus_size,
            "epochs": epochs,
            "rank": args.rank,
            "top_k": args.top_k,
            "lr": args.lr,
            "lengths": lengths,
            "samples": samples,
            "ctx_chars": ctx_chars,
            "seed": args.seed,
            "max_train_length": cfg.max_length,
        },
    )
    print(f"[demo] wrote report -> {report_path}")
    print("[demo] DONE")
    return 0


def _format_row(suite: str, length: int, base: float, unt: float, tr: float) -> str:
    delta_unt = unt - base
    delta_tr = tr - base
    return (
        f"| {suite:<8} | {length:>5d} | {base:>7.3f} | {unt:>7.3f} | "
        f"{tr:>7.3f} | {delta_unt:+.3f} | {delta_tr:+.3f} |"
    )


def _write_report(
    path: Path,
    *,
    model_name: str,
    n_params: int,
    baseline: BenchmarkResults,
    untrained: BenchmarkResults,
    trained: BenchmarkResults,
    train_result: Any,
    config: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append(f"# SOFAR benchmark sweep — {model_name}")
    lines.append("")
    lines.append(
        f"**Run config**: {config['corpus_size']} calibration examples × "
        f"{config['epochs']} epoch(s), rank={config['rank']}, "
        f"top-k directions={config['top_k']}, lr={config['lr']}, "
        f"context lengths={config['lengths']}, samples per cell={config['samples']}, "
        f"seed={config['seed']}"
    )
    lines.append("")
    lines.append(f"**Model**: {model_name} ({n_params/1e6:.1f}M params)")
    lines.append("")
    lines.append("## Training")
    lines.append("")
    lines.append(
        f"- Steps: {train_result.steps}"
    )
    lines.append(
        f"- Loss: {train_result.initial_loss:.4f} → {train_result.final_loss:.4f} "
        f"(delta {train_result.loss_delta:+.4f}, best {train_result.best_loss:.4f})"
    )
    lines.append(f"- Wall-clock: {train_result.seconds_elapsed:.1f}s")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| Suite | Ctx | Baseline | SOFAR (untrained) | SOFAR (trained) | Δ untrained | Δ trained |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    suites = sorted(
        set(baseline.suites.keys())
        | set(untrained.suites.keys())
        | set(trained.suites.keys())
    )
    for suite_name in suites:
        bs = baseline.suites.get(suite_name)
        us = untrained.suites.get(suite_name)
        ts = trained.suites.get(suite_name)
        for length in sorted(set(
            list((bs.per_length if bs else {}).keys())
            + list((us.per_length if us else {}).keys())
            + list((ts.per_length if ts else {}).keys())
        )):
            base_v = bs.accuracy_at(length) if bs else 0.0
            unt_v = us.accuracy_at(length) if us else 0.0
            tr_v = ts.accuracy_at(length) if ts else 0.0
            lines.append(_format_row(suite_name, length, base_v, unt_v, tr_v))
    lines.append("")
    lines.append("## Methodology")
    lines.append("")
    lines.append(
        "Three back-to-back benchmark runs against the same model: (1) "
        "baseline (no SOFAR), (2) SOFAR-patched with adapter at "
        "identity-at-init, (3) SOFAR-patched with adapter trained on a "
        "synthetic long-context calibration corpus (magic-number recall, "
        "color tracking, name-location). Identical seeds and tokeniser "
        "configuration across all three. Adapter LoRA + beam_gate are the "
        "only trainable parameters; host model weights are frozen."
    )
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("pip install -e .")
    lines.append(f"python examples/run_demo.py --model {model_name}")
    lines.append("```")
    lines.append("")
    lines.append(
        "Sample sizes here are tuned for fast iteration. For publishable "
        "claims raise `--bench-samples` to 32+ and `--corpus-size` to 256+ "
        "and report standard errors."
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
