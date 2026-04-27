<!--
CONFIDENTIAL - PATENT PENDING. Do not include any architectural details
(mapper formulas, beam-mode logic, fusion gating, fidelity scoring) in
publicly visible PR titles or bodies if this repo is ever made public.
-->

## What

<!-- One-sentence summary of the change. -->

## Why

<!-- Link to issue, design doc, or research thread that motivated this. -->

## Affects strategic TODOs?

- [ ] sofar/mapper.py:score_channel
- [ ] sofar/attention.py:select_beam_mode
- [ ] sofar/encoder.py:fuse_bands
- [ ] sofar/benchmarks/fidelity.py:compute_fidelity_score
- [ ] None

## Verification

- [ ] `python -W error -m pytest tests/` exits 0
- [ ] Public API symbols still resolve (`python -c "import sofar; print(len(sofar.__all__))"`)
- [ ] Real-GPT-2 forward pass survives (`python examples/compare_baseline_vs_sofar.py --model gpt2`)
- [ ] If touching benchmarks: ran with `--samples 32` minimum
- [ ] If touching `_w_read` / `_w_write` / `_extract_residual_projections`:
      verified on at least one real Conv1D-based model AND one Linear-based model
- [ ] PATENT_NOTES.md disclosure log updated if this PR shares architecture
      details with a third party (model evaluators, paper reviewers, etc.)

## Risk

<!-- One of: low (test-only / docs), medium (single-module change),
     high (cross-cutting refactor or new public API), critical (changes
     to mapper/attention/encoder math). -->
