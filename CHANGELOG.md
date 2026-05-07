# SOFAR Changelog

> Versioned history. See [`LICENSE`](./LICENSE) (Apache-2.0).

All notable changes to SOFAR are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) loosely;
versioning follows [SemVer](https://semver.org).

---

## [0.5.0] — 2026-05-06

### Changed

- **Open-sourced under Apache License 2.0.** SOFAR was previously developed
  under a proprietary license; v0.5.0 relicenses the entire codebase under
  Apache-2.0. All confidential headers replaced with the standard Apache
  copyright header. Commercial-tier documentation
  (`PRICING.md`, `SALES.md`, `LICENSING.md`, `CONTACT.md`) and the
  internal-only `PATENT_NOTES.md` removed.
- **Added `CONTRIBUTING.md`** with the strict-warning + 100%-coverage
  contribution bar.
- **Added `NOTICE`** per Apache-2.0 attribution requirements.

---

## [0.4.1] — 2026-04-27

### Added

- **`tests/test_public_api_smoke.py`** — 85 parameterized meta-tests
  introspecting `sofar.__all__` and `sofar.benchmarks.__all__`. Every
  public export now has a forced instantiation/call probe. The
  `test_every_export_in_all_has_a_probe` forcing function fails the test
  suite if a future contributor adds an export to `__all__` without a
  paired probe — converting "remember to test new exports" from
  discipline into compile-time enforcement.

### Fixed

- **`EntropyAdaptiveGate` shipping broken since v0.2.0** — `encoder.py`
  used `math.log` without `import math`, causing every `forward()` call
  to NameError-crash. Untested public export caught by R4 BSHR audit;
  fixed via the missing import + 3 dedicated unit tests.
- **Stale `patch_llama.py` references** — R3 renamed the example to
  `compare_baseline_vs_sofar.py`; `README.md:819` and
  `.github/PULL_REQUEST_TEMPLATE.md:27` still pointed at the old name.

### Audit history note

R5 audit: 0 production bugs found (the meta-test made the dominant
"untested public export" class structurally impossible to ship). R6
audit: 0 production bugs (this CHANGELOG entry itself was the only LOW
finding — meta-finding the doc was stale).

### Public API surface

28 + 4 (sub-package) = **32** total public symbols, all probed.

---

## [0.4.0] — 2026-04-26

### Added

- **`sofar.export_bundle()` + `sofar.from_pretrained()`** — bundle a
  trained deployment (model + ChannelMap + adapter) into a single
  directory, then reload with one call. New `sofar export` CLI
  subcommand wraps the same flow.
- **`tests/test_training_corpora_export.py`** — 15 new unit tests for
  `sofar.training`, `sofar.corpora`, and `sofar.export`. Closes the
  coverage gap for v0.2.0/v0.3.0 modules that previously had only
  end-to-end smoke coverage.
- **CHANGELOG.md** — this file.

### Changed

- **Code calibration corpus rewritten** to use "lead with the answer"
  framing (matching legal/medical patterns). Final loss on a 16-example
  GPT-2 training run improved from 1.69 → 0.30 — a 5.6× tightening.

### Security

- **Pinned dependency versions bumped** to address Dependabot CVE alerts:
  - `torch>=2.7` (was `>=2.5`) — patches CVE-2025-32434 (critical) and CVE-2025-2953 (low)
  - `transformers>=4.55` (was `>=4.48`) — patches CVE-2026-1839, CVE-2025-6921, CVE-2025-6051, CVE-2025-6638, CVE-2025-3777
  - `pytest>=8.4` (was `>=8`) — patches CVE-2025-71176

### Public API surface

26 → 28 exports (added `export_bundle`, `from_pretrained`).

---

## [0.3.0] — 2026-04-25

### Added

- **Domain calibration corpora** (`sofar.corpora`):
  `make_legal_corpus`, `make_medical_corpus`, `make_code_corpus`,
  `make_mixed_corpus`. Template-based generators for the three primary
  enterprise verticals; reproducible by seed.
- **Academic license tier** (`$0/year` with attribution + 24-hour
  technical-review SLA on draft papers). For students, postdocs, faculty
  at accredited institutions.
- **`SALES.md`** — enterprise sales one-pager. Bio-inspired framing
  stripped; replaced with concrete ICP, ROI math vs frontier API + RAG +
  full fine-tuning, and honest limitations section.
- **`examples/langchain_integration.py`** — drop a SOFAR-patched model
  into any LangChain pipeline as a `HuggingFacePipeline` LLM.
- **`examples/Modelfile`** — Ollama integration template documenting the
  GGUF conversion path.
- **`examples/generic_wrapper.py`** — three framework-agnostic patterns
  (callable LLM, OpenAI-compatible HTTP API, token streaming generator).
  No LangChain dependency.

### Changed

- **GPT-2 medium reference benchmark** added at
  [`results/medium/`](./results/medium/). Shows scaling behaviour
  (124M: 0% → 33% needle@256; 355M: 0% → 100% needle@256). Same recipe,
  3× the model, 3× the lift.

### Public API surface

21 → 26 exports.

---

## [0.2.0] — 2026-04-24

### Added

- **Training pipeline** (`sofar.training`): `CalibrationExample`,
  `TrainingConfig`, `TrainingResult`, `make_synthetic_corpus`,
  `train_adapter`, `save_adapter_checkpoint`, `load_adapter_checkpoint`.
  AdamW on LoRA + beam_gate, base model frozen, cross-entropy on
  next-token prediction with prompt-token masking.
- **`sofar train` CLI subcommand**.
- **`examples/run_demo.py`** — three-way benchmark harness (baseline /
  SOFAR-untrained / SOFAR-trained) with auto-generated `BENCHMARKS.md`.
- **`EVAL_GUIDE.md`** — four-step evaluation protocol with concrete
  pass thresholds and failure modes.
- **`EntropyAdaptiveGate`** — alternative band-fusion module that shifts
  weight toward LOW-band when attention entropy is high (acoustic
  metaphor analogue: fog horns).

### Changed

- **All four `STRATEGIC-TODO` formulas filled in** with v0.2.0 defaults:
  - `score_channel`: composite of variance preservation
    (alpha=0.55) + spectral entropy (beta=0.20) + cross-layer
    alignment (gamma=0.25)
  - `select_beam_mode`: alignment-driven with depth fallback at 0.65
    threshold
  - `compute_fidelity_score`: position-weighted spectral divergence
    with exponential late-position weighting (tau = seq/4)
  - `fuse_bands`: default unchanged but `EntropyAdaptiveGate` shipped
    as a research-grade alternative
- **`patch()` takes `seed=` and `freeze_base=` kwargs** for deterministic
  LoRA init and LoRA-convention base-weight freezing.
- **`patch()` is idempotent**: calling twice no longer leaks hooks.
- **`unpatch(model)`** added as a public API.
- **Adapter dtype safety**: delta cast to `hidden_states.dtype` so
  bf16/fp16 host models don't see fp32 deltas.
- **Default benchmark sample count** raised from 4 to 16 (with
  `--samples` CLI override for publishable runs).

### Fixed

- **GPT-2 Conv1D vs Linear orientation**: residual-stream SVD now
  handles both via `_w_read` / `_w_write` semantics; previously broke on
  real GPT-2 models (Conv1D weight is `(in, out)` vs Linear's
  `(out, in)`).
- **Identity-at-init violation**: `beam_gate` now zero-initialised so
  untrained adapter is exact identity.
- **`LowBandEncoder` NaN on all-masked rows**: uniform-fallback guard.
- **JSON int→str key mismatch on `per_length` roundtrip**:
  `SuiteResult.__post_init__` coerces keys back to int.
- **Forward-pre-hook kwargs awareness**: hook now finds `hidden_states`
  in either positional or keyword args.
- **`compute_fidelity_score` zero-vector edge case**: returns 0.0
  instead of nonsense 0.5.

### Public API surface

14 → 21 exports.

---

## [0.1.0] — 2026-04-24

### Initial release

- **Resonant Channel Mapper** (`sofar.mapper`): SVD on residual-stream
  read/write matrices, ranked direction output as `ChannelMap`.
- **Beam-Steering Attention** (`sofar.attention`): LoRA-class adapter
  with FOCUS / SWEEP / TRACK modes, attached via `forward_pre_hook`.
- **Frequency-Layered Encoder** (`sofar.encoder`): three-band
  (LOW/MID/HIGH) encoding with optional learned `BandGate`.
- **Benchmark suite** (`sofar.benchmarks`): needle-in-haystack,
  multi-hop, fidelity. JSON results + auto-generated markdown report.
- **CLI** (`sofar`): `map`, `patch`, `bench`, `report` subcommands.
- **22 tests**, strict-warnings clean.

### Public API surface

8 exports.

---

## Unreleased — planned

### v0.5.0

- **vLLM compatibility**: native vLLM operator that exposes the SOFAR
  adapter inside vLLM's compiled attention path (current hook-based
  design bypassed by vLLM's custom CUDA kernels).
- **TGI compatibility**: same engineering effort, separate target.
- **Llama-3-8B + Mistral-7B reference benchmarks**: GPU-host runs at
  4k/8k/16k/32k context lengths.
- **Per-head beam mode selection**: currently per-layer; per-head gives
  finer control at the cost of more selector calls per forward pass.
