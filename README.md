# SOFAR

**S**ignal-**O**ptimized **F**requency-**A**ligned **R**outing — a drop-in adapter
that helps any HuggingFace transformer stop forgetting things buried in long
context.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests: 365 passing](https://img.shields.io/badge/tests-365%20passing-brightgreen.svg)](#status)
[![Coverage: 100%](https://img.shields.io/badge/coverage-100%25-brightgreen.svg)](#status)

---

## The problem in one paragraph

Modern language models technically "see" your entire input — a 100-page contract,
a 50-file codebase, a 90-minute conversation. But by the time the model is
working on the end of that input, it has reliably **lost the signal** from the
beginning. This is the long-context degradation problem, and every long-running
LLM application hits it eventually.

The standard workaround is **RAG** (retrieval-augmented generation): build a
search engine, look up the relevant snippets, paste them in. RAG works but it's
a band-aid — you're avoiding the bug instead of fixing it. SOFAR fixes the bug.

## The whale analogy

Real whales communicate across thousands of miles of open ocean. Not by yelling
louder — there's a horizontal layer in the ocean called the **SOFAR channel**
where sound travels enormous distances with almost no loss. Whales evolved to
drop their calls into that channel and let the water do the work.

This project does the same thing for transformers. Inside the model's internal
math, certain directions act like the ocean's SOFAR channel — information sent
along them survives across many layers without degrading. SOFAR finds those
directions and steers attention through them.

## What it actually does

Three small mechanisms, all drop-in, all attached as adapters with no
modification to the host model's weights:

### 1. Resonant Channel Mapper
An offline pass that runs SVD on the model's residual-stream read/write matrices
and ranks the directions in embedding space by "transmission efficiency" — how
well they preserve signal across layers. The output is a per-layer **ChannelMap**:
a ranked catalogue of the model's privileged communication directions.

### 2. Beam-Steering Attention
A LoRA-style adapter (~0.03% of host params) that biases attention along the
top ChannelMap directions. Three operational modes:
- **FOCUS** — narrow, "find me this specific fact"
- **SWEEP** — wide, "scan the whole context"
- **TRACK** — moving, "follow this thread across the document"

The model picks the right mode automatically based on what it's doing.

### 3. Frequency-Layered Encoder *(opt-in)*
Inspired by how whales hear at three frequency bands at once, this encodes
hidden states at three semantic resolutions simultaneously:
- **LOW** — global intent (what is this whole document about?)
- **MID** — paragraph coherence (what's the local context?)
- **HIGH** — token precision (the exact word)

Fused with a learned gate before attention sees them.

## Quickstart

```bash
pip install -e .
```

```python
from transformers import AutoModelForCausalLM
from sofar import map_channels, patch

model = AutoModelForCausalLM.from_pretrained("gpt2")
channel_map = map_channels(model)        # offline SVD pass
patched = patch(model, channel_map)      # mechanisms 1+2

# Or opt in to all three mechanisms (encoder + adapter):
patched_all = patch(model, channel_map, use_frequency_encoder=True)
```

CLI flow for the published benchmark recipe:

```bash
sofar map gpt2                                           # build ChannelMap
sofar train gpt2 gpt2_channels.json --epochs 3           # train the adapter
sofar bench gpt2 --patched --channel-map gpt2_channels.json
sofar report results/                                    # markdown comparison
```

## Empirical results

Measured against vanilla HuggingFace baselines on a single GPU. The recipe is
identical across model sizes; the lift scales with the model.

| Model | Context | Baseline needle | SOFAR-trained needle | Lift |
|---|---:|---:|---:|---:|
| GPT-2 small (124M) | 256 | 0.0% | 33.3% | **+33%** |
| GPT-2 small (124M) | 512 | 0.0% | 27.8% | **+28%** |
| GPT-2 small (124M) | 768 | 0.0% | 44.4% | **+44%** |
| GPT-2 medium (355M) | 256 | 0.0% | 100.0% | **+100%** |

Run `sofar bench` against your own model to verify in your environment.

## When to use SOFAR (and when not to)

**Good fit:**
- Long single-document tasks (legal contracts, research papers, codebases)
- Long-running conversations where the early turns still matter
- Domain-specific deployments where the relevant context is the *current* input,
  not an external knowledge base

**Not a good fit:**
- Tasks where the relevant information lives outside the prompt (use RAG)
- Latency-critical inference where every millisecond counts (the adapter adds
  measurable per-token overhead — see `EVAL_GUIDE.md`)
- Closed-weight APIs (Claude, GPT-4, Gemini). SOFAR requires white-box access
  to the model's residual stream; it only works on HuggingFace causal LMs you
  can load locally.

### SOFAR vs memory layers — use both

SOFAR is designed for **within-context** long-range coherence. It does not
replace persistent memory systems (vector databases, agent memory layers,
external context stores). Those handle **cross-session** state — what the user
said yesterday, what the agent learned last week. SOFAR handles what's in
*today's* prompt.

The two compose naturally and the combination is the point: the memory layer
retrieves the right context window, SOFAR makes sure the model can actually
*use* the entire window without dropping signal at the back. If you're building
an agent that needs both long memory across sessions AND coherent reasoning
within a long input, run them together.

## Architecture overview

```
[input tokens] -> [embedding] -> [optional: FrequencyLayeredEncoder]
   |                                   |
   |                                   v
   |              [transformer block 0] <- forward_pre_hook
   |              [transformer block 1] <- forward_pre_hook
   |              [transformer block 2] <- forward_pre_hook
   |                    ...                  ^ BeamSteeringAdapter
   |                                          (one per layer)
   v
[ChannelMap]  <- offline SVD on residual-stream read/write matrices
```

Hooks run via PyTorch `forward_pre_hook(with_kwargs=True)` so the host model's
forward is never modified. Adapters are picklable, multiprocessing-safe, DDP /
FSDP / DataParallel-aware (unwrapped automatically), and quantization-aware
(handles bitsandbytes 8-bit / 4-bit, GPTQ, and AWQ via the
`_extract_dense_weight` helper).

## Project layout

```
sofar/
  mapper.py        Resonant Channel Mapper (SVD + scoring formulas)
  attention.py     Beam-Steering Attention (LoRA + FOCUS/SWEEP/TRACK modes)
  encoder.py       Frequency-Layered Encoder (LOW/MID/HIGH bands)
  training.py      Adapter training pipeline
  corpora.py       Domain calibration corpora (legal/medical/code)
  export.py        Bundle export / from_pretrained
  benchmarks/      Needle / multihop / fidelity suites
  cli.py           map / patch / train / bench / export / report
tests/             365 tests, 100% coverage, -W error clean
examples/          run_demo.py, langchain integration, generic wrapper
EVAL_GUIDE.md      Latency characterization, perf numbers, failure modes
```

## Status

- 365 unit + integration tests
- 100% line coverage
- Strict-warning CI (`pytest -W error`)
- Pickle / deepcopy / multiprocessing safe
- DDP / FSDP / DataParallel-aware
- Quantization-aware (bnb 8-bit, bnb 4-bit, GPTQ, AWQ)
- Tested on GPT-2 small/medium; framework-agnostic via HuggingFace API

## Why this is interesting (technical)

Three things this project demonstrates that you don't normally see together:

1. **Geometric residual-stream analysis.** Most adapter papers (LoRA, Adapter
   Tuning, Prefix Tuning) treat the model as a black box and learn the
   adapter from data. SOFAR runs SVD on the read/write matrices first, then
   learns adapters that are *aligned* to the model's existing geometric
   structure. The Mapper doesn't see any data — it works straight from the
   weights.

2. **Drop-in across architectures.** Same code path handles GPT-2 (Conv1D
   weight orientation), Llama / Mistral / Qwen (separate Q/K/V/O projections),
   and quantized layers (bitsandbytes / GPTQ / AWQ). The Conv1D vs Linear
   weight-orientation handling alone is a non-obvious detail most adapter
   libraries get wrong on first try.

3. **Tested like infrastructure, not research code.** 100% coverage, strict
   warnings, fuzz-style edge-case tests, threading tests, pickle round-trip
   tests. This is the unusual thing — most ML research code wouldn't survive
   `pytest -W error` for ten seconds.

## Limitations and honest disclosures

- Inference overhead on CPU is roughly +60% latency for a *trained* adapter on
  GPT-2-class models. Untrained adapters are bit-exact identity (zero overhead
  via the fast path). On GPU the relative overhead is much smaller because
  attention dominates baseline cost. Concrete CPU numbers in `EVAL_GUIDE.md`.
- Published benchmark numbers go up to 768 token context. Behaviour at 32k+
  hasn't been measured against published results yet (the envelope cache makes
  32k+ feasible without per-token recompute).
- The encoder is opt-in via `--use-encoder`. Published baseline numbers were
  measured WITHOUT the encoder (mechanisms 1+2 only).
- The `top_k_directions` parameter became genuinely meaningful in v0.4.2 — the
  adapter now learns a weighted mixture of all k directions. v0.4.1 and earlier
  effectively used only the top-1 direction.
- This is a portfolio + research project, not a commercial product. Issues and
  PRs welcome but support is best-effort, no SLA.

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Use it, modify
it, ship it in proprietary products — the only obligations are preserving
the license + attribution notices in derivative works.

## Citation

If this is useful in your work or research, a citation is appreciated:

```bibtex
@software{baer_sofar_2026,
  author  = {Baer, Kristian},
  title   = {{SOFAR}: Signal-Optimized Frequency-Aligned Routing},
  year    = {2026},
  url     = {https://github.com/NORTHTEKDevs/SOFAR}
}
```

---

*Built and maintained by Kristian Baer. See [`CONTRIBUTING.md`](CONTRIBUTING.md)
for how to get involved.*
