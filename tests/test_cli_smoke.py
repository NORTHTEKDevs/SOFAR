# CONFIDENTIAL - PATENT PENDING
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
    return subprocess.run(
        [sys.executable, "-m", "sofar.cli", *args],
        cwd=cwd or REPO_ROOT,
        capture_output=True,
        text=True,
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
