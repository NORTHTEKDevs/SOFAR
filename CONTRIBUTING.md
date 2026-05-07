# Contributing to SOFAR

Thanks for your interest. This is a portfolio + research project, so the bar
is "tests pass and the change is purposeful" rather than "matches a corporate
contribution guide". A few specifics:

## Before you submit a PR

1. **Run the test suite under strict warnings.**
   ```bash
   pip install -e ".[test]"
   pytest -W error
   ```
   The suite must stay 100% green. Strict-warnings (`-W error`) catches
   deprecation regressions that would otherwise slip through CI.

2. **Run coverage if you added/changed code.**
   ```bash
   pytest --cov=sofar --cov-report=term-missing
   ```
   The repo currently sits at 100% line coverage. Don't ship a regression
   below that without explanation.

3. **Match the existing style.**
   - Type hints on public functions.
   - Docstrings on public exports (the `test_public_api_smoke.py` meta-test
     enforces probes for every entry in `sofar.__all__`).
   - Comments explain the **why**, not the **what**. Look at `attention.py`
     and `mapper.py` for the convention.

## Good first issues

- Add a real `bitsandbytes` test (the existing tests use a stub; running
  with bnb actually installed would close a coverage gap that's currently
  mocked).
- Reproduce the published GPT-2 benchmarks on GPU and submit numbers to
  `results/`. The recipe is in `EVAL_GUIDE.md`.
- Port the SOFAR pipeline to a new architecture family (Falcon, Phi-3,
  Gemma) — the Llama path in `_extract_residual_projections` is a good
  template.
- Replace one of the four "STRATEGIC-TODO" formula constants
  (`score_channel`, `select_beam_mode`, `compute_fidelity_score`,
  `fuse_bands`) with an empirically-validated alternative and submit
  ablation numbers.

## Things that are out of scope

- Hosted SOFAR-as-a-service / SaaS wrappers — keep those in your own fork.
- Forks that strip the `LICENSE` and `NOTICE` files. Apache-2.0 requires
  preserving them in derivative works.
- Removing tests to "speed up CI". The tests are part of the value.

## License

By contributing, you agree your contributions are licensed under the same
Apache-2.0 terms as the rest of the project.

## How to report a bug

Open a GitHub issue with:
1. The Python version, OS, and `pip freeze` of the relevant environment.
2. A minimal `python -c "import sofar; ..."` reproduction (or a tiny
   tests-style file).
3. The full stderr + the command you ran.

For long-context / inference-perf reports, include the model architecture,
context length, and a one-line summary of expected vs observed.

---

*The repo's tone: tight commits, honest descriptions, no marketing fluff.
You're contributing to a research codebase, not a venture-backed product.*
