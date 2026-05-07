# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""
SOFAR Command-Line Interface
============================

Subcommands
-----------

- ``sofar map <model>`` - SVD a model and save its ChannelMap.
- ``sofar patch <model> <channel_map>`` - inject beam-steering adapter.
- ``sofar bench <model> [--patched]`` - run benchmark suite.
- ``sofar report <results_dir>`` - build a markdown comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sofar.mapper import (
    ChannelMap,
    available_scoring_formulas,
    map_channels,
)
from sofar.attention import patch as sofar_patch
from sofar.export import export_bundle
from sofar.training import (
    TrainingConfig,
    load_adapter_checkpoint,
    make_synthetic_corpus,
    save_adapter_checkpoint,
    train_adapter,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_model(model_name: str):
    """Lazy import so argparse --help works without torch/transformers."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name)


def _positive_int(raw: str) -> int:
    """argparse ``type=`` that rejects non-positive integers."""
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{raw!r} is not an integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(
            f"must be a positive integer, got {value}"
        )
    return value


def _parse_context_lengths(spec: str) -> list[int]:
    parts = [x.strip() for x in spec.split(",") if x.strip()]
    out: list[int] = []
    for p in parts:
        try:
            n = int(p)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"context length {p!r} is not an integer"
            ) from exc
        if n <= 0:
            raise argparse.ArgumentTypeError(
                f"context length must be positive, got {n}"
            )
        out.append(n)
    if not out:
        raise argparse.ArgumentTypeError("at least one context length required")
    return out


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------


def cmd_map(args: argparse.Namespace) -> int:
    model = _load_model(args.model)
    channel_map = map_channels(
        model,
        model_name=args.model,
        top_k=args.top_k,
        formula=args.scoring_formula,
    )
    out = Path(args.output) if args.output else Path(f"{_safe(args.model)}_channels.json")
    channel_map.save(out)
    print(
        f"Saved ChannelMap ({channel_map.num_layers} layers, "
        f"d={channel_map.d_model}, formula={channel_map.scoring_formula}) -> {out}"
    )
    return 0


def cmd_patch(args: argparse.Namespace) -> int:
    model = _load_model(args.model)
    channel_map = ChannelMap.load(args.channel_map)
    patched = sofar_patch(
        model, channel_map, rank=args.rank,
        top_k_directions=args.top_k, seed=args.seed,
        use_frequency_encoder=args.use_encoder,
    )
    out = Path(args.output) if args.output else Path(f"{_safe(args.model)}-sofar")
    out.mkdir(parents=True, exist_ok=True)
    patched.save_pretrained(out)
    # Persist the adapter state via the canonical helper so any future
    # schema metadata (ranks, top_k, encoder presence) propagates here.
    save_adapter_checkpoint(patched, out / "sofar_adapters.pt")
    channel_map.save(out / "channel_map.json")
    print(f"Patched model saved -> {out}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Train the SOFAR adapter on a synthetic calibration corpus."""
    from transformers import AutoTokenizer

    model = _load_model(args.model)
    channel_map = ChannelMap.load(args.channel_map)
    patched = sofar_patch(
        model, channel_map, rank=args.rank,
        top_k_directions=args.top_k, seed=args.seed,
        freeze_base=True,
        use_frequency_encoder=args.use_encoder,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    corpus = make_synthetic_corpus(
        n=args.corpus_size, ctx_chars=args.ctx_chars, seed=args.seed,
    )
    cfg = TrainingConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        max_length=args.max_length,
        log_every=args.log_every,
        seed=args.seed,
    )
    print(
        f"[sofar.train] model={args.model} corpus={len(corpus)} "
        f"epochs={cfg.epochs} lr={cfg.learning_rate}"
    )
    result = train_adapter(patched, tokenizer, corpus, config=cfg)
    print(
        f"[sofar.train] done: steps={result.steps} "
        f"loss {result.initial_loss:.4f} -> {result.final_loss:.4f} "
        f"(delta {result.loss_delta:+.4f}) "
        f"best={result.best_loss:.4f} elapsed={result.seconds_elapsed:.1f}s"
    )
    out_dir = Path(args.output) if args.output else Path(f"{_safe(args.model)}-sofar-trained")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_adapter_checkpoint(patched, out_dir / "sofar_adapters.pt")
    channel_map.save(out_dir / "channel_map.json")
    (out_dir / "training_result.json").write_text(
        json.dumps(result.to_json(), indent=2), encoding="utf-8"
    )
    print(f"[sofar.train] saved -> {out_dir}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """Bundle a trained SOFAR deployment into a single directory."""
    model = _load_model(args.model)
    channel_map = ChannelMap.load(args.channel_map)
    patched = sofar_patch(
        model, channel_map, rank=args.rank,
        top_k_directions=args.top_k, seed=args.seed,
        freeze_base=True,
        use_frequency_encoder=args.use_encoder,
    )
    if args.adapter:
        load_adapter_checkpoint(patched, args.adapter)
    out = export_bundle(
        patched, args.output,
        base_model_name=args.model, notes=args.notes,
    )
    print(f"[sofar.export] bundle written -> {out}")
    print(
        f"[sofar.export] reload with: python -c \"from sofar import "
        f"from_pretrained; m, tok = from_pretrained('{out}')\""
    )
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from sofar.benchmarks import _SUITE_DISPATCH, run_benchmark

    # Validate suite names BEFORE loading the model. A typo in --suite
    # used to trigger a multi-GB HuggingFace weight download just to
    # produce a "unknown suite" error after several minutes of waiting.
    suites = [s.strip() for s in args.suite.split(",") if s.strip()]
    if not suites:
        print("error: --suite must specify at least one suite", file=sys.stderr)
        return 2
    unknown = [s for s in suites if s not in _SUITE_DISPATCH]
    if unknown:
        print(
            f"error: unknown suite(s) {unknown}; expected one of "
            f"{sorted(_SUITE_DISPATCH)}",
            file=sys.stderr,
        )
        return 2

    model = _load_model(args.model)
    lengths = _parse_context_lengths(args.context_lengths)

    if args.patched and args.channel_map:
        channel_map = ChannelMap.load(args.channel_map)
        # Print the active config so train->bench config drift (different
        # --top-k, encoder flag, scoring formula) is visible up-front
        # rather than buried in a quietly-different accuracy number.
        print(
            f"[sofar.bench] patching: rank={args.rank} "
            f"top_k={args.top_k} use_encoder={args.use_encoder} "
            f"channel_map.scoring_formula={channel_map.scoring_formula!r}"
        )
        model = sofar_patch(
            model, channel_map,
            rank=args.rank,
            top_k_directions=args.top_k,
            seed=args.seed,
            freeze_base=True,
            use_frequency_encoder=args.use_encoder,
        )

    results = run_benchmark(
        model,
        suite=suites,
        context_lengths=lengths,
        patched=args.patched,
        model_name=args.model,
        seed=args.seed,
        samples=args.samples,
    )
    out_dir = Path(args.output or "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "sofar" if args.patched else "baseline"
    out = out_dir / f"{_safe(args.model)}_{tag}.json"
    results.save(out)
    print(f"Benchmark results -> {out}")
    for suite_name, suite in results.suites.items():
        print(f"  {suite_name}:")
        for length, score in sorted(suite.per_length.items()):
            print(f"    {length:>6d}  {score:.3f}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    files = sorted(results_dir.glob("*.json"))
    if not files:
        print(f"No JSON results found in {results_dir}", file=sys.stderr)
        return 1

    runs: list[dict] = []
    for f in files:
        runs.append(json.loads(f.read_text(encoding="utf-8")))

    lines: list[str] = []
    lines.append("# SOFAR Benchmark Report")
    lines.append("")
    lines.append(f"Runs analysed: {len(runs)}")
    lines.append("")

    # Group by model
    by_model: dict[str, dict[bool, dict]] = {}
    for r in runs:
        by_model.setdefault(r["model_name"], {})[r["patched"]] = r

    for model_name, variants in by_model.items():
        lines.append(f"## {model_name}")
        lines.append("")
        baseline = variants.get(False)
        patched = variants.get(True)
        suites = sorted(
            set((baseline or {}).get("suites", {}).keys())
            | set((patched or {}).get("suites", {}).keys())
        )
        if not suites:
            lines.append("_no suite results_")
            continue
        for suite in suites:
            lines.append(f"### {suite}")
            lines.append("")
            lines.append("| context | baseline | sofar | delta |")
            lines.append("| ---: | ---: | ---: | ---: |")
            lengths = sorted(
                set(
                    (baseline or {}).get("suites", {}).get(suite, {}).get("per_length", {})
                )
                | set(
                    (patched or {}).get("suites", {}).get(suite, {}).get("per_length", {})
                )
            )
            for L in lengths:
                b = (
                    baseline["suites"][suite]["per_length"].get(str(L))
                    if baseline else None
                )
                p = (
                    patched["suites"][suite]["per_length"].get(str(L))
                    if patched else None
                )
                delta = (p - b) if (b is not None and p is not None) else None
                row = (
                    f"| {L} | "
                    f"{('-' if b is None else f'{b:.3f}')} | "
                    f"{('-' if p is None else f'{p:.3f}')} | "
                    f"{('-' if delta is None else f'{delta:+.3f}')} |"
                )
                lines.append(row)
            lines.append("")

    out = Path(args.out or "reports/report.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report -> {out}")
    return 0


def _safe(name: str) -> str:
    """Sanitise a model identifier into a single filesystem-safe segment.

    Replaces all path-separators (``/``, ``\\``) and Windows drive
    qualifier (``:``) with underscores so the default output filename
    never crosses directory boundaries. Pre-R10 the function only
    replaced ``/`` and ``:``; on Windows this allowed
    ``--model "..\\..\\foo"`` to produce a default output path that
    resolved outside the current working directory.
    """
    return (
        name.replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sofar",
        description="SOFAR: bio-inspired acoustic geometry routing for transformers.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # map
    p_map = sub.add_parser("map", help="Compute a model's ChannelMap via SVD.")
    p_map.add_argument("model", help="HuggingFace model name or local path.")
    p_map.add_argument("--output", help="Output ChannelMap JSON path.")
    p_map.add_argument("--top-k", type=_positive_int, default=None,
                       help="Keep only the top-K directions per layer.")
    p_map.add_argument(
        "--scoring-formula",
        default="default/v0",
        choices=available_scoring_formulas(),
        help="Scoring profile: variance / entropy / alignment weights. "
             "Use to A/B alternative formulas against the published v0 default.",
    )
    p_map.set_defaults(func=cmd_map)

    # patch
    p_patch = sub.add_parser("patch", help="Inject SOFAR beam-steering adapter.")
    p_patch.add_argument("model", help="Base HuggingFace model.")
    p_patch.add_argument("channel_map", help="ChannelMap JSON path.")
    p_patch.add_argument("--output", help="Output directory for patched model.")
    p_patch.add_argument("--rank", type=_positive_int, default=8,
                         help="LoRA rank.")
    p_patch.add_argument("--top-k", type=_positive_int, default=4,
                         help="Number of top directions to feed adapter.")
    p_patch.add_argument("--seed", type=int, default=None,
                         help="Seed torch RNG for deterministic LoRA init.")
    p_patch.add_argument(
        "--use-encoder", action="store_true",
        help="Wire FrequencyLayeredEncoder onto the first transformer "
             "block (opt-in; default off to match published baseline).",
    )
    p_patch.set_defaults(func=cmd_patch)

    # train
    p_train = sub.add_parser(
        "train", help="Train the SOFAR adapter on a synthetic calibration corpus."
    )
    p_train.add_argument("model", help="Base HuggingFace model.")
    p_train.add_argument("channel_map", help="ChannelMap JSON path.")
    p_train.add_argument("--output", help="Output dir for trained adapter.")
    p_train.add_argument("--rank", type=_positive_int, default=8)
    p_train.add_argument("--top-k", type=_positive_int, default=4)
    p_train.add_argument("--corpus-size", type=_positive_int, default=64)
    p_train.add_argument("--ctx-chars", type=_positive_int, default=600)
    p_train.add_argument("--epochs", type=_positive_int, default=3)
    p_train.add_argument("--lr", type=float, default=5e-4)
    p_train.add_argument("--max-length", type=_positive_int, default=512)
    p_train.add_argument("--log-every", type=int, default=25)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument(
        "--use-encoder", action="store_true",
        help="Wire FrequencyLayeredEncoder and train it alongside the "
             "LoRA adapter (opt-in; default off).",
    )
    p_train.set_defaults(func=cmd_train)

    # export
    p_export = sub.add_parser(
        "export",
        help="Bundle (model + channel_map + adapter) into one directory.",
    )
    p_export.add_argument("model", help="Base HuggingFace model.")
    p_export.add_argument("channel_map", help="ChannelMap JSON path.")
    p_export.add_argument("--adapter", default=None,
                          help="Trained adapter .pt to bake in (optional).")
    p_export.add_argument("--output", required=True,
                          help="Output directory for the bundle.")
    p_export.add_argument("--rank", type=_positive_int, default=8)
    p_export.add_argument("--top-k", type=_positive_int, default=4)
    p_export.add_argument("--seed", type=int, default=42)
    p_export.add_argument("--notes", default=None,
                          help="Free-text notes embedded in manifest.")
    p_export.add_argument(
        "--use-encoder", action="store_true",
        help="Re-apply FrequencyLayeredEncoder when re-patching for the "
             "bundle; required when the trained adapter expects encoder "
             "outputs at attention input.",
    )
    p_export.set_defaults(func=cmd_export)

    # bench
    p_bench = sub.add_parser("bench", help="Run benchmark suite.")
    p_bench.add_argument("model", help="HuggingFace model or local path.")
    p_bench.add_argument("--patched", action="store_true",
                         help="Apply SOFAR adapter before benching.")
    p_bench.add_argument("--channel-map", default=None,
                         help="ChannelMap path (required with --patched).")
    p_bench.add_argument("--suite", default="needle,multihop,fidelity",
                         help="Comma-separated suite names.")
    p_bench.add_argument("--context-lengths", default="4096,16384",
                         help="Comma-separated token budgets.")
    p_bench.add_argument("--rank", type=_positive_int, default=8)
    p_bench.add_argument("--top-k", type=_positive_int, default=4,
                         help="Number of top directions to feed adapter "
                              "(must match training; default 4).")
    p_bench.add_argument("--seed", type=int, default=0)
    p_bench.add_argument("--samples", type=_positive_int, default=None,
                         help="Samples per needle/multihop config "
                              "(defaults to 16; bump to 32+ for publishable runs).")
    p_bench.add_argument("--output", default="results",
                         help="Output directory for result JSON.")
    p_bench.add_argument(
        "--use-encoder", action="store_true",
        help="Wire FrequencyLayeredEncoder during patching (must match "
             "how the model was trained / exported).",
    )
    p_bench.set_defaults(func=cmd_bench)

    # report
    p_report = sub.add_parser(
        "report", help="Build a comparison markdown from result JSONs."
    )
    p_report.add_argument("results_dir", nargs="?", default="results",
                          help="Directory containing benchmark JSON files.")
    p_report.add_argument("--out", default=None,
                          help="Output markdown path.")
    p_report.set_defaults(func=cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
