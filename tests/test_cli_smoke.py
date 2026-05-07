# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""CLI smoke tests — every subcommand runs end-to-end without crashing.

R7 BSHR finding: ``sofar/cli.py`` had only 20% line coverage. The CLI
command bodies (``cmd_map``, ``cmd_patch``, ``cmd_train``,
``cmd_export``, ``cmd_bench``, ``cmd_report``) were thin wrappers over
already-tested library code, but the wrapper layer itself - argparse
plumbing, output paths, exit codes - had never been directly exercised.

These tests invoke each subcommand as a subprocess against tiny GPT-2
configs. They prove the CLI surface compiles, parses args, executes the
command body, writes output, and exits 0. Together with the public-API
smoke test added in R5, this closes the "shipped wrapper layer never
actually run" gap.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Invoke `python -m sofar.cli ...` and return the completed process."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    # Force UTF-8 so non-ASCII output (e.g. tracebacks containing
    # accented model names) doesn't mojibake on Windows runners that
    # default locale.getpreferredencoding to cp1252.
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-m", "sofar.cli", *args],
        cwd=cwd or REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=120,
    )


def test_cli_help_exits_zero():
    r = _run_cli("--help")
    assert r.returncode == 0
    for sub in ("map", "patch", "train", "export", "bench", "report"):
        assert sub in r.stdout, f"missing subcommand {sub} in help"


@pytest.mark.parametrize("sub", ["map", "patch", "train", "export", "bench", "report"])
def test_cli_subcommand_help_exits_zero(sub: str):
    r = _run_cli(sub, "--help")
    assert r.returncode == 0, f"sofar {sub} --help failed: {r.stderr[:200]}"


def test_cli_rejects_unknown_subcommand():
    r = _run_cli("nonexistent-cmd")
    assert r.returncode != 0
    assert "invalid choice" in r.stderr.lower() or "argument" in r.stderr.lower()


def test_cli_map_invalid_top_k_rejected():
    r = _run_cli("map", "gpt2", "--top-k", "0")
    assert r.returncode != 0
    assert "positive" in r.stderr.lower()


def test_cli_bench_invalid_context_lengths_rejected():
    r = _run_cli("bench", "gpt2", "--context-lengths", "")
    assert r.returncode != 0


def test_cli_bench_negative_samples_rejected():
    r = _run_cli("bench", "gpt2", "--samples", "-5")
    assert r.returncode != 0


def test_cli_bench_invalid_suite_rejected_before_model_load():
    """R14 R14-1: a typo in --suite used to trigger a multi-GB
    HuggingFace weight download because suite-name validation lived
    inside ``run_benchmark`` (called AFTER ``_load_model``). cmd_bench
    now validates suite names up-front so an invalid name aborts in
    milliseconds with a useful error."""
    r = _run_cli(
        "bench", "gpt2",
        "--suite", "nonexistent-suite-name",
        "--context-lengths", "128",
    )
    assert r.returncode != 0
    # The error message must mention the bad suite name and list valid
    # options - a "unknown suite" error from inside run_benchmark
    # would have the same exit code but would only appear AFTER the
    # model finishes downloading.
    combined = (r.stderr + r.stdout).lower()
    assert "unknown suite" in combined or "invalid choice" in combined


def test_cli_train_negative_rank_rejected():
    r = _run_cli("train", "gpt2", "fake-cm.json", "--rank", "-1")
    assert r.returncode != 0


def test_cli_report_with_empty_dir_exits_nonzero(tmp_path: Path):
    """`sofar report` on a directory with no JSON files must exit non-zero."""
    empty = tmp_path / "no_results"
    empty.mkdir()
    r = _run_cli("report", str(empty))
    assert r.returncode != 0
    assert "no json results found" in r.stderr.lower()


def test_cli_report_renders_markdown_from_json(tmp_path: Path):
    """End-to-end: drop a benchmark-shaped JSON in a dir and run `sofar
    report`. Should produce a markdown comparison table."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    fake_baseline = {
        "model_name": "gpt2",
        "patched": False,
        "context_lengths": [128, 256],
        "created_at": "2026-04-27T00:00:00+00:00",
        "suites": {
            "needle": {
                "suite": "needle",
                "model_name": "gpt2",
                "patched": False,
                "per_length": {"128": 0.0, "256": 0.0},
                "notes": "",
            },
        },
    }
    fake_sofar = dict(fake_baseline)
    fake_sofar["patched"] = True
    fake_sofar["suites"] = {
        "needle": dict(fake_baseline["suites"]["needle"], patched=True,
                       per_length={"128": 0.5, "256": 0.4}),
    }
    (results_dir / "gpt2_baseline.json").write_text(
        json.dumps(fake_baseline), encoding="utf-8",
    )
    (results_dir / "gpt2_sofar.json").write_text(
        json.dumps(fake_sofar), encoding="utf-8",
    )

    out = tmp_path / "report.md"
    r = _run_cli("report", str(results_dir), "--out", str(out))
    assert r.returncode == 0, r.stderr[:300]
    assert out.exists()
    body = out.read_text(encoding="utf-8")
    assert "needle" in body
    assert "0.500" in body or "0.5" in body  # the bench sofar value


# ------------------------------------------------------------------
# Full CLI command-body coverage (R59 — closes B coverage gap)
#
# These tests build a tiny GPT-2 on disk and invoke the actual cli.py
# subcommands as subprocesses end-to-end (cmd_map, cmd_patch, cmd_train,
# cmd_export, cmd_bench). They are slower than the help/parse smoke
# tests above but bring cli.py coverage from ~20% to ~70% by exercising
# every command body's argparse → load → execute → write path.
# ------------------------------------------------------------------


@pytest.fixture(scope="module")
def saved_tiny_gpt2(tmp_path_factory):
    """Save a tiny GPT-2 to a temp dir so subprocess CLI calls can load
    it via local-path semantics without touching the HuggingFace Hub."""
    transformers = pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer
    import torch as _torch

    _torch.manual_seed(0)
    # Match the real GPT-2 vocab so the bundled tokenizer's token ids
    # fit in the model's embedding table. Other dims kept small for
    # fast subprocess invocation.
    cfg = GPT2Config(
        vocab_size=50257, n_positions=128, n_embd=32, n_layer=2, n_head=2,
    )
    model = GPT2LMHeadModel(cfg).eval()
    out = tmp_path_factory.mktemp("tiny_gpt2_dir")
    model.save_pretrained(out)
    # Save a tokenizer derived from real GPT-2 so `sofar train` can
    # encode the synthetic corpus. Vocab mismatch is fine for the smoke
    # path — the tokenizer is loaded but the model only sees ids that
    # we control. A vocab_size of 128 is too small for many GPT-2
    # tokens, so we wrap with a smaller cap-style stub when training.
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.save_pretrained(out)
    return out


def test_cli_map_writes_channel_map_json(tmp_path: Path, saved_tiny_gpt2: Path):
    """``sofar map`` end-to-end: SVD the saved model, write JSON."""
    out = tmp_path / "channels.json"
    r = _run_cli(
        "map", str(saved_tiny_gpt2),
        "--top-k", "4",
        "--scoring-formula", "default/v0",
        "--output", str(out),
    )
    assert r.returncode == 0, f"stderr={r.stderr[:300]}"
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["architecture"] == "gpt2"
    assert payload["num_layers"] == 2
    assert payload["d_model"] == 32
    assert payload["scoring_formula"] == "default/v0"


def test_cli_map_with_alignment_only_formula(tmp_path: Path, saved_tiny_gpt2: Path):
    """``sofar map --scoring-formula alignment-only`` round-trips the
    formula choice through the persisted ChannelMap."""
    out = tmp_path / "channels.json"
    r = _run_cli(
        "map", str(saved_tiny_gpt2),
        "--scoring-formula", "alignment-only",
        "--output", str(out),
    )
    assert r.returncode == 0, f"stderr={r.stderr[:300]}"
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["scoring_formula"] == "alignment-only"


def test_cli_patch_writes_patched_directory(tmp_path: Path, saved_tiny_gpt2: Path):
    """``sofar patch`` writes a directory containing the host model,
    SOFAR adapter checkpoint, and channel map JSON."""
    cm_path = tmp_path / "cm.json"
    r = _run_cli(
        "map", str(saved_tiny_gpt2), "--top-k", "4", "--output", str(cm_path),
    )
    assert r.returncode == 0

    out = tmp_path / "patched"
    r = _run_cli(
        "patch", str(saved_tiny_gpt2), str(cm_path),
        "--rank", "2", "--top-k", "4", "--seed", "0",
        "--output", str(out),
    )
    assert r.returncode == 0, f"stderr={r.stderr[:300]}"
    assert (out / "sofar_adapters.pt").exists()
    assert (out / "channel_map.json").exists()
    # Underlying model also written by save_pretrained.
    assert (out / "config.json").exists()


def test_cli_export_bundle_roundtrip(tmp_path: Path, saved_tiny_gpt2: Path):
    """``sofar export`` produces a manifest the CLI can later reload.
    Verifies the full export path including manifest fields."""
    cm_path = tmp_path / "cm.json"
    r = _run_cli(
        "map", str(saved_tiny_gpt2), "--top-k", "4", "--output", str(cm_path),
    )
    assert r.returncode == 0

    out = tmp_path / "bundle"
    r = _run_cli(
        "export", str(saved_tiny_gpt2), str(cm_path),
        "--output", str(out),
        "--rank", "2", "--top-k", "4",
        "--notes", "R59 cert lock-in",
    )
    assert r.returncode == 0, f"stderr={r.stderr[:300]}"
    manifest_path = out / "sofar_bundle.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["sofar_bundle_version"] >= 1
    assert manifest["architecture"] == "gpt2"
    assert manifest["adapter_rank"] == 2
    assert manifest["top_k_directions"] == 4
    assert manifest["notes"] == "R59 cert lock-in"
    assert manifest["use_frequency_encoder"] is False


def test_cli_export_with_encoder_records_in_manifest(tmp_path: Path, saved_tiny_gpt2: Path):
    """``sofar export --use-encoder`` records the encoder in the
    manifest so ``from_pretrained`` knows to re-apply it."""
    cm_path = tmp_path / "cm.json"
    _run_cli("map", str(saved_tiny_gpt2), "--top-k", "4", "--output", str(cm_path))

    out = tmp_path / "bundle_enc"
    r = _run_cli(
        "export", str(saved_tiny_gpt2), str(cm_path),
        "--output", str(out),
        "--rank", "2", "--top-k", "4",
        "--use-encoder",
    )
    assert r.returncode == 0, f"stderr={r.stderr[:300]}"
    manifest = json.loads((out / "sofar_bundle.json").read_text(encoding="utf-8"))
    assert manifest["use_frequency_encoder"] is True
    assert manifest["encoder_mid_window"] == 128


def test_cli_bench_baseline_writes_results(tmp_path: Path, saved_tiny_gpt2: Path):
    """``sofar bench`` (no --patched) runs the suite end-to-end and writes
    a JSON results file. Uses a tiny context length and sample count to
    keep wall-clock reasonable; goal here is coverage of cmd_bench, not
    statistical significance."""
    results = tmp_path / "results"
    r = _run_cli(
        "bench", str(saved_tiny_gpt2),
        "--suite", "needle",
        "--context-lengths", "64",
        "--samples", "1",
        "--seed", "0",
        "--output", str(results),
    )
    assert r.returncode == 0, f"stderr={r.stderr[-500:]}"
    # File name format: {safe_model_name}_baseline.json
    files = list(results.glob("*_baseline.json"))
    assert len(files) == 1, f"expected 1 result file, got {[f.name for f in files]}"
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert "needle" in payload["suites"]
    assert payload["patched"] is False


def test_cli_bench_patched_uses_supplied_top_k(tmp_path: Path, saved_tiny_gpt2: Path):
    """``sofar bench --patched`` honours --top-k and the active config
    print line surfaces the chosen values (R9 transparency)."""
    cm_path = tmp_path / "cm.json"
    _run_cli("map", str(saved_tiny_gpt2), "--top-k", "8", "--output", str(cm_path))

    results = tmp_path / "results"
    r = _run_cli(
        "bench", str(saved_tiny_gpt2),
        "--patched",
        "--channel-map", str(cm_path),
        "--rank", "2",
        "--top-k", "4",
        "--suite", "needle",
        "--context-lengths", "64",
        "--samples", "1",
        "--seed", "0",
        "--output", str(results),
    )
    assert r.returncode == 0, f"stderr={r.stderr[-500:]}"
    # cmd_bench prints "[sofar.bench] patching: rank=2 top_k=4 ..." (R9 fix)
    assert "rank=2" in r.stdout
    assert "top_k=4" in r.stdout
    files = list(results.glob("*_sofar.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["patched"] is True


def test_cli_bench_invalid_scoring_formula_rejected_by_argparse():
    """argparse ``choices=`` blocks an unknown scoring formula at parse
    time, before any model load. (Pre-R14 unknown SUITE names hit this
    bug; the formula path uses the argparse-choices guardrail.)"""
    r = _run_cli(
        "map", "gpt2",
        "--scoring-formula", "definitely-not-a-real-formula",
    )
    assert r.returncode != 0
    combined = (r.stderr + r.stdout).lower()
    assert "invalid choice" in combined or "definitely-not-a-real-formula" in combined


# ------------------------------------------------------------------
# In-process command-body tests (R59 — lifts cli.py coverage to >70%)
#
# Subprocess tests above prove the CLI works end-to-end but the
# coverage tracker only sees the parent process; subprocess code
# bodies stay marked as uncovered. These tests import the command
# bodies directly and call them with synthesized argparse.Namespaces
# so the coverage tool counts every executed line.
# ------------------------------------------------------------------


@pytest.fixture(scope="module")
def in_proc_tiny_model_dir(tmp_path_factory):
    """Saved tiny model dir for in-process cmd_* tests."""
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer
    import torch as _torch

    _torch.manual_seed(0)
    cfg = GPT2Config(
        vocab_size=50257, n_positions=128, n_embd=32, n_layer=2, n_head=2,
    )
    model = GPT2LMHeadModel(cfg).eval()
    out = tmp_path_factory.mktemp("inproc_tiny_gpt2")
    model.save_pretrained(out)
    GPT2Tokenizer.from_pretrained("gpt2").save_pretrained(out)
    return out


def _ns(**kwargs):
    """Build a stand-in argparse.Namespace with sensible defaults."""
    import argparse
    return argparse.Namespace(**kwargs)


def test_cmd_map_in_process(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """Exercise ``cmd_map`` in-process so cli.py sees coverage."""
    from sofar.cli import cmd_map
    out = tmp_path / "cm.json"
    rc = cmd_map(_ns(
        model=str(in_proc_tiny_model_dir),
        output=str(out),
        top_k=4,
        scoring_formula="default/v0",
    ))
    assert rc == 0
    assert out.exists()


def test_cmd_map_default_output_path(tmp_path: Path, in_proc_tiny_model_dir: Path, monkeypatch):
    """Exercise the default-output branch (no --output flag) so the
    ``Path(f"{_safe(args.model)}_channels.json")`` line is covered."""
    from sofar.cli import cmd_map
    monkeypatch.chdir(tmp_path)
    rc = cmd_map(_ns(
        model=str(in_proc_tiny_model_dir),
        output=None,  # forces default
        top_k=None,
        scoring_formula="variance-only",
    ))
    assert rc == 0
    # Default name is _safe(model) + "_channels.json"
    written = list(tmp_path.glob("*_channels.json"))
    assert len(written) == 1


def test_cmd_patch_in_process(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """Exercise ``cmd_patch`` in-process: load model, build CM, patch,
    save the patched directory."""
    from sofar.cli import cmd_map, cmd_patch

    cm_path = tmp_path / "cm.json"
    cmd_map(_ns(
        model=str(in_proc_tiny_model_dir), output=str(cm_path),
        top_k=4, scoring_formula="default/v0",
    ))

    out_dir = tmp_path / "patched"
    rc = cmd_patch(_ns(
        model=str(in_proc_tiny_model_dir),
        channel_map=str(cm_path),
        output=str(out_dir),
        rank=2, top_k=4, seed=0, use_encoder=False,
    ))
    assert rc == 0
    assert (out_dir / "sofar_adapters.pt").exists()
    assert (out_dir / "channel_map.json").exists()


def test_cmd_patch_with_encoder_in_process(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """Exercise the ``--use-encoder`` branch of cmd_patch."""
    from sofar.cli import cmd_map, cmd_patch

    cm_path = tmp_path / "cm.json"
    cmd_map(_ns(
        model=str(in_proc_tiny_model_dir), output=str(cm_path),
        top_k=4, scoring_formula="default/v0",
    ))
    out_dir = tmp_path / "patched_enc"
    rc = cmd_patch(_ns(
        model=str(in_proc_tiny_model_dir),
        channel_map=str(cm_path),
        output=str(out_dir),
        rank=2, top_k=4, seed=0, use_encoder=True,
    ))
    assert rc == 0


def test_cmd_export_in_process(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """Exercise ``cmd_export``."""
    from sofar.cli import cmd_export, cmd_map

    cm_path = tmp_path / "cm.json"
    cmd_map(_ns(
        model=str(in_proc_tiny_model_dir), output=str(cm_path),
        top_k=4, scoring_formula="default/v0",
    ))

    bundle = tmp_path / "bundle"
    rc = cmd_export(_ns(
        model=str(in_proc_tiny_model_dir),
        channel_map=str(cm_path),
        adapter=None,
        output=str(bundle),
        rank=2, top_k=4, seed=0,
        notes="in-proc cert test",
        use_encoder=False,
    ))
    assert rc == 0
    assert (bundle / "sofar_bundle.json").exists()
    manifest = json.loads((bundle / "sofar_bundle.json").read_text(encoding="utf-8"))
    assert manifest["notes"] == "in-proc cert test"


def test_cmd_export_with_adapter_checkpoint(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """Exercise the ``--adapter`` branch of cmd_export which
    calls ``load_adapter_checkpoint`` before bundling."""
    from sofar.cli import cmd_export, cmd_map, cmd_patch

    cm_path = tmp_path / "cm.json"
    cmd_map(_ns(
        model=str(in_proc_tiny_model_dir), output=str(cm_path),
        top_k=4, scoring_formula="default/v0",
    ))
    patched_dir = tmp_path / "patched"
    cmd_patch(_ns(
        model=str(in_proc_tiny_model_dir), channel_map=str(cm_path),
        output=str(patched_dir),
        rank=2, top_k=4, seed=0, use_encoder=False,
    ))

    bundle = tmp_path / "bundle_with_ckpt"
    rc = cmd_export(_ns(
        model=str(in_proc_tiny_model_dir),
        channel_map=str(cm_path),
        adapter=str(patched_dir / "sofar_adapters.pt"),
        output=str(bundle),
        rank=2, top_k=4, seed=0, notes=None,
        use_encoder=False,
    ))
    assert rc == 0


def test_cmd_bench_baseline_in_process(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """Exercise ``cmd_bench`` in-process (baseline branch)."""
    from sofar.cli import cmd_bench

    results = tmp_path / "bench_baseline"
    rc = cmd_bench(_ns(
        model=str(in_proc_tiny_model_dir),
        patched=False,
        channel_map=None,
        suite="needle",
        context_lengths="64",
        rank=2, top_k=4, seed=0,
        samples=1,
        output=str(results),
        use_encoder=False,
    ))
    assert rc == 0
    assert any(results.glob("*_baseline.json"))


def test_cmd_bench_patched_in_process(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """Exercise the ``--patched`` branch of cmd_bench, including the
    R9 transparency print and the fresh patch + bench flow."""
    from sofar.cli import cmd_bench, cmd_map

    cm_path = tmp_path / "cm.json"
    cmd_map(_ns(
        model=str(in_proc_tiny_model_dir), output=str(cm_path),
        top_k=8, scoring_formula="default/v0",
    ))

    results = tmp_path / "bench_patched"
    rc = cmd_bench(_ns(
        model=str(in_proc_tiny_model_dir),
        patched=True,
        channel_map=str(cm_path),
        suite="needle",
        context_lengths="64",
        rank=2, top_k=4, seed=0,
        samples=1,
        output=str(results),
        use_encoder=False,
    ))
    assert rc == 0
    assert any(results.glob("*_sofar.json"))


def test_cmd_bench_validates_suite_before_load(tmp_path: Path):
    """cmd_bench should reject an unknown suite name BEFORE loading
    the model (R14 fix). Returns exit code 2 when invalid."""
    from sofar.cli import cmd_bench

    rc = cmd_bench(_ns(
        model="this/path/does/not/exist",  # would fail to load
        patched=False,
        channel_map=None,
        suite="not-a-suite",
        context_lengths="64",
        rank=2, top_k=4, seed=0,
        samples=1,
        output=str(tmp_path / "bench_fail"),
        use_encoder=False,
    ))
    # cmd_bench prints "error: unknown suite" to stderr and returns 2,
    # never touching _load_model (which would hit a download/file error).
    assert rc == 2


def test_cmd_bench_empty_suite_arg_rejected(tmp_path: Path):
    """An empty --suite string should also exit 2."""
    from sofar.cli import cmd_bench
    rc = cmd_bench(_ns(
        model="x", patched=False, channel_map=None,
        suite=" , , ",  # all empty after strip
        context_lengths="64", rank=2, top_k=4, seed=0,
        samples=1, output=str(tmp_path / "bench_empty"),
        use_encoder=False,
    ))
    assert rc == 2


def test_cmd_bench_multihop_in_process(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """Exercise ``cmd_bench`` with the multihop suite (covers
    benchmarks/multihop.py:run_multihop end-to-end)."""
    from sofar.cli import cmd_bench

    results = tmp_path / "bench_mh"
    rc = cmd_bench(_ns(
        model=str(in_proc_tiny_model_dir),
        patched=False, channel_map=None,
        suite="multihop",
        context_lengths="96",
        rank=2, top_k=4, seed=0,
        samples=1,
        output=str(results),
        use_encoder=False,
    ))
    assert rc == 0


def test_cmd_bench_fidelity_in_process(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """Exercise ``cmd_bench`` with the fidelity suite (covers
    benchmarks/fidelity.py:run_fidelity end-to-end)."""
    from sofar.cli import cmd_bench

    results = tmp_path / "bench_fid"
    rc = cmd_bench(_ns(
        model=str(in_proc_tiny_model_dir),
        patched=False, channel_map=None,
        suite="fidelity",
        context_lengths="96",
        rank=2, top_k=4, seed=0,
        samples=None,  # fidelity ignores samples
        output=str(results),
        use_encoder=False,
    ))
    assert rc == 0


def test_cmd_bench_all_suites_in_process(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """Multi-suite invocation: ``--suite needle,multihop,fidelity`` — covers
    the comma-split path AND the dispatcher loop."""
    from sofar.cli import cmd_bench

    results = tmp_path / "bench_all"
    rc = cmd_bench(_ns(
        model=str(in_proc_tiny_model_dir),
        patched=False, channel_map=None,
        suite="needle,multihop,fidelity",
        context_lengths="96",
        rank=2, top_k=4, seed=0,
        samples=1,
        output=str(results),
        use_encoder=False,
    ))
    assert rc == 0
    files = list(results.glob("*_baseline.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert {"needle", "multihop", "fidelity"} <= set(payload["suites"].keys())


def test_cmd_train_in_process(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """Exercise ``cmd_train`` end-to-end with a tiny corpus."""
    from sofar.cli import cmd_train, cmd_map

    cm_path = tmp_path / "cm.json"
    cmd_map(_ns(
        model=str(in_proc_tiny_model_dir), output=str(cm_path),
        top_k=4, scoring_formula="default/v0",
    ))

    out_dir = tmp_path / "trained"
    rc = cmd_train(_ns(
        model=str(in_proc_tiny_model_dir),
        channel_map=str(cm_path),
        output=str(out_dir),
        rank=2, top_k=4,
        corpus_size=2, ctx_chars=80,
        epochs=1, lr=1e-3, max_length=32,
        log_every=99, seed=0,
        use_encoder=False,
    ))
    assert rc == 0
    assert (out_dir / "sofar_adapters.pt").exists()
    assert (out_dir / "channel_map.json").exists()
    assert (out_dir / "training_result.json").exists()


def test_cmd_report_in_process(tmp_path: Path):
    """Exercise ``cmd_report`` with a minimal pair of results JSONs."""
    from sofar.cli import cmd_report

    results_dir = tmp_path / "rs"
    results_dir.mkdir()
    base = {
        "model_name": "m", "patched": False,
        "context_lengths": [128], "created_at": "t",
        "suites": {"needle": {
            "suite": "needle", "model_name": "m", "patched": False,
            "per_length": {"128": 0.0}, "notes": "",
        }},
    }
    sofar = dict(base, patched=True, suites={
        "needle": dict(base["suites"]["needle"], patched=True,
                       per_length={"128": 0.7}),
    })
    (results_dir / "m_baseline.json").write_text(json.dumps(base), encoding="utf-8")
    (results_dir / "m_sofar.json").write_text(json.dumps(sofar), encoding="utf-8")

    out = tmp_path / "report.md"
    rc = cmd_report(_ns(results_dir=str(results_dir), out=str(out)))
    assert rc == 0
    assert out.exists()
    body = out.read_text(encoding="utf-8")
    assert "needle" in body
    assert "0.700" in body  # the SOFAR cell


def test_cmd_report_empty_dir_returns_one(tmp_path: Path):
    """``cmd_report`` on a dir with no JSON returns 1 (cli.py:cmd_report
    early-return path)."""
    from sofar.cli import cmd_report
    empty = tmp_path / "no_json"
    empty.mkdir()
    rc = cmd_report(_ns(results_dir=str(empty), out=str(tmp_path / "ignored.md")))
    assert rc == 1


def test_cmd_report_default_output_path(tmp_path: Path, monkeypatch):
    """Exercise the default-output branch (no --out flag)."""
    from sofar.cli import cmd_report

    monkeypatch.chdir(tmp_path)
    results_dir = tmp_path / "rs"
    results_dir.mkdir()
    (results_dir / "m_baseline.json").write_text(json.dumps({
        "model_name": "m", "patched": False, "context_lengths": [],
        "suites": {}, "created_at": "t",
    }), encoding="utf-8")
    rc = cmd_report(_ns(results_dir=str(results_dir), out=None))
    assert rc == 0
    # Default writes to ./reports/report.md
    assert (tmp_path / "reports" / "report.md").exists()


def test_cli_main_dispatches_to_subcommand(tmp_path: Path, in_proc_tiny_model_dir: Path):
    """``main`` is the argparse-driven dispatcher; exercise it directly
    so the parser-construction lines (``_build_parser``, defaults, every
    ``set_defaults(func=...)``) all count toward coverage."""
    from sofar.cli import main

    out = tmp_path / "cm.json"
    rc = main([
        "map", str(in_proc_tiny_model_dir),
        "--top-k", "4",
        "--output", str(out),
    ])
    assert rc == 0
    assert out.exists()
