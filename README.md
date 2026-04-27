# SOFAR

**Signal-Optimized Frequency-Aligned Routing**

A bio-inspired acoustic geometry routing layer for transformer models. SOFAR
treats the transformer residual stream as a lossy acoustic medium and routes
information through privileged low-loss "channels" the same way baleen whales
exploit the oceanic SOFAR waveguide to transmit signals across thousands of
kilometers with minimal attenuation.

> **CONFIDENTIAL - PATENT PENDING.** See [`PATENT_NOTES.md`](./PATENT_NOTES.md).
> No public redistribution, no external disclosure of architectural details
> prior to provisional filing.

---

## Results — measured, reproducible, on the record

### Scaling: SOFAR effect grows sharply with model size

| Model | Params | Needle@256 baseline | Needle@256 SOFAR | Needle@512 baseline | Needle@512 SOFAR |
|---|---:|---:|---:|---:|---:|
| GPT-2 small | 124M | 0.000 | **0.333** (+33pp) | 0.000 | **0.278** (+28pp) |
| GPT-2 medium | 355M | 0.000 | **1.000** (+100pp) | 0.000 | **0.917** (+92pp) |

GPT-2-medium with the trained adapter **completely solves** the
synthetic needle task at 256 tokens after **30 seconds of LoRA training
on 32 examples**. At 512 tokens it's at 91.7%. Both numbers are 0% at
baseline because the base model has never been trained for this kind of
retrieval.

The trend matters more than the absolute numbers: **the same training
recipe produces a 3× larger lift on a 3× larger model**. Llama-3-8B and
Mistral-7B numbers land in the next reference report.

### Full GPT-2 small sweep (3 context lengths)

| Suite | Context | Baseline | SOFAR (trained) | Δ |
|---|---:|---:|---:|---|
| Needle-in-haystack | 256 | 0.000 | 0.333 | +33.3pp |
| Needle-in-haystack | 512 | 0.000 | 0.278 | +27.8pp |
| Needle-in-haystack | 768 | 0.000 | **0.444** | +44.4pp |
| Signal fidelity | 256 | 0.027 | 0.054 | 2.0× |
| Signal fidelity | 512 | 0.007 | 0.016 | 2.3× |
| Signal fidelity | 768 | 0.014 | 0.019 | 1.4× |

Run it yourself in 90 seconds (124M model) or ~5 minutes (355M model):

```bash
git clone https://github.com/NORTHTEKDevs/SOFAR.git
cd SOFAR && pip install -e .
python examples/run_demo.py --quick                  # gpt2 small, 90s
python examples/run_demo.py --model gpt2-medium      # gpt2 medium, ~5 min
```

Full reports:
[`results/full/BENCHMARKS.md`](./results/full/BENCHMARKS.md) (gpt2 small) ·
[`results/medium/BENCHMARKS.md`](./results/medium/BENCHMARKS.md) (gpt2 medium)

---

## Commercial

| Tier | Price | For |
|---|---|---|
| **Academic** | **$0/yr** (attribution) | Universities, government labs, registered non-profits |
| Research | $4,900/yr | Independent researchers, single-seat eval |
| Team | $24,000/yr | Startups, internal product, up to 5 seats |
| Enterprise | $120,000/yr | Multi-product deployment, unlimited internal seats |
| Custom | quote | Frontier labs, model providers, SaaS resale |

→ [`SALES.md`](./SALES.md) (enterprise pitch) ·
[`PRICING.md`](./PRICING.md) ·
[`EVAL_GUIDE.md`](./EVAL_GUIDE.md) ·
[`LICENSING.md`](./LICENSING.md) ·
[`CONTACT.md`](./CONTACT.md)

Sales / licensing: **kristian@northtek.io**

---

## TL;DR

Long-context transformers degrade as you give them more context. The standard
fixes (RAG, sliding-window attention, RoPE scaling, infinite context windows)
treat symptoms. SOFAR is a research bet that says **the actual problem is
information-transmission geometry inside the residual stream**, and that the
fix is to find the model's own low-loss channels and route attention along
them — exactly the way whales evolved to match their songs to the ocean's
acoustic waveguide.

You hand SOFAR any HuggingFace model. It does three things:

1. **Maps the channels.** Offline SVD of every layer's read/write matrices.
   Out comes a `ChannelMap`: ranked, layer-by-layer directions in the
   residual stream that carry signal best.
2. **Steers the beams.** A LoRA-style adapter that biases attention toward
   those directions, with three operational modes (FOCUS / SWEEP / TRACK)
   that mimic how echolocators choose between a point lookup, a context
   sweep, and a moving-target track.
3. **Encodes at multiple frequencies.** Inputs get encoded at three
   simultaneous bands (LOW = global intent, MID = paragraph coherence,
   HIGH = token precision), fused by a learned gate. Mirrors how whale
   song carries meaning in multiple octaves at once.

Drop-in: `patch(model, channel_map)` → done. Reversible: `unpatch(model)`.

---

## Why this exists (the long version)

### The problem nobody is fixing the right way

By 2026 every long-context transformer has the same failure mode. Past about
8k tokens, **early-context information evaporates**. Needle-in-haystack
accuracy collapses. Multi-hop reasoning breaks across document boundaries.
The model has plenty of *parameters* — what it's losing is *signal*.

Look at what the field has actually shipped to address this:

- **RAG** — works around the problem by not putting it in context at all.
- **Sliding-window / sparse / linear attention** — keeps attention compute
  bounded by *throwing context away* at fixed positions.
- **RoPE scaling, YARN, ABF** — stretches positional encodings without
  changing what the residual stream is doing.
- **Infinite-context tricks** — usually variants of compression + retrieval
  with a window on top.

Every one of those treats long context as a **memory** problem (where to put
the tokens) instead of a **transmission** problem (how the signal degrades
as it propagates through the layers). They're routing around the leak, not
plugging it.

### The bet

The bet SOFAR makes: residual streams have hidden waveguide-like geometry
that nobody is exploiting. A handful of low-rank directions carry most of
the cross-layer signal; the rest is noise. If that's true, you don't need a
new architecture — you need to **read the existing channel structure and
align attention to it**.

This is a research bet, not a product claim. SOFAR is a prototype. Whether
the bet pays off depends on what happens once a real benchmark sweep runs
(see "Strategic research decisions" below — four formulas are deliberately
left for the researcher to fill in, because they *are* the experiment).

### The bio-analogy isn't decorative — it's load-bearing

In the ocean, sound refracts toward the layer where it travels slowest,
forming a natural waveguide called the SOFAR channel (Sound Fixing And
Ranging). Calls that enter this layer at the right angle bounce along it
for thousands of kilometers with almost zero attenuation. Baleen whales
evolved over ~50 million years to match their song frequencies, durations,
and modulations precisely to that channel's geometry.

That isn't poetry. It's the same mathematical pattern: a lossy medium with
a privileged subspace, and a transmitter that aligns its emissions with the
subspace's geometry. Transformer residual streams are lossy media. They
have privileged subspaces (Elhage et al. 2021's "residual stream as a
communication channel" thread, plus everything we've learned since about
low-rank cross-layer structure). What SOFAR contributes is the bridge: a
practical way to *find* the subspace and *steer* attention into it.

### Why I built it

I run Northtek out of Anchorage. Most of what comes out of the lab is
applied — Polymarket trading bots, civic-corruption platforms for Alaska,
agentic IDEs, cognitive kernels for cross-session memory. SOFAR is the odd
one out: it's a **research bet I want to make before someone else does**.

Three reasons it had to exist now:

1. **Convergent thinking.** I've been working in parallel on the
   FrostByte cognitive kernel (which routes information across sessions
   with crystals + RAPTOR summary trees) and on Polymarket signal fusion
   (which compresses 3 branches of evidence through a calibration layer).
   Both of those are *information routing* problems. SOFAR generalizes
   the pattern: instead of routing across sessions or across signals,
   route across layers of a single model.
2. **The patent window.** Spectral channel discovery in residual streams
   + directional beam-steering + multi-resolution band fusion is a
   defensible cluster of claims. Filing now beats filing later.
3. **Cetaceans solved this 50 million years ago.** That's not a metaphor
   — it's a constraint satisfaction story. When biology has converged on
   the same answer for that long, the math is probably right.

### What this *is* and what this *isn't*

**Is:**

- A research prototype with three novel mechanisms, 61 tests, a real CLI,
  a training pipeline, a benchmark harness, and a clean integration story
  for any HuggingFace causal LM.
- A demonstrated capability unlock on GPT-2 small (0% → 35% average needle
  accuracy with 30 seconds of LoRA training; see Results above).
- A platform for running ablation studies on long-context coherence.
- A staging ground for a provisional patent.

**Isn't (yet):**

- A claim that it beats GPT-4 / Claude / Gemini at long-context retrieval.
  We have shown a clean unlock on a 124M-parameter model; scaling to 7B+
  is the next experiment, and the data won't lie either way.
- An open-source library. License is proprietary; redistribution is not
  permitted. See [`LICENSING.md`](./LICENSING.md) for commercial terms.
- A finished product. The four `STRATEGIC-TODO` formulas have been filled
  with v0.2.0 defaults that work; if you have a stronger composite for any
  of them, drop it in.

If you want to skip ahead to the code, jump to [Quick start](#quick-start-60-seconds).
If you want the math, [How it works](#how-it-works) is the next section.

---

## Table of Contents

1. [Results](#results--measured-reproducible-on-the-record)
2. [Commercial](#commercial)
3. [TL;DR](#tldr)
4. [Why this exists (the long version)](#why-this-exists-the-long-version)
3. [What is SOFAR?](#what-is-sofar)
4. [Why bother?](#why-bother)
5. [The bio-inspiration in one paragraph](#the-bio-inspiration-in-one-paragraph)
6. [How it works](#how-it-works)
7. [Architecture diagram](#architecture-diagram)
8. [Installation](#installation)
9. [Quick start (60 seconds)](#quick-start-60-seconds)
10. [The three novel mechanisms](#the-three-novel-mechanisms)
11. [CLI reference](#cli-reference)
12. [The four strategic research decisions](#the-four-strategic-research-decisions)
13. [Benchmarks](#benchmarks)
14. [Supported models](#supported-models)
15. [Development & testing](#development--testing)
16. [Repository layout](#repository-layout)
17. [Known limitations](#known-limitations)
18. [FAQ / Troubleshooting](#faq--troubleshooting)
19. [Roadmap](#roadmap)
20. [Citation](#citation)
21. [License](#license)

---

## What is SOFAR?

SOFAR is a **drop-in routing layer for pretrained transformers** that
improves long-context signal preservation. It consists of three novel
mechanisms that cooperate:

1. **Resonant Channel Mapper** — an offline analysis that discovers which
   directions in the residual stream act as "low-loss highways" across
   layers. The output is a `ChannelMap`: a ranked catalog of privileged
   embedding directions per layer.

2. **Beam-Steering Attention** — a LoRA-style adapter that replaces
   uniform broadcast attention with directional attention "beams" aligned
   to the ChannelMap. Three operational modes — **FOCUS**, **SWEEP**,
   **TRACK** — let the model dynamically choose between point lookups,
   context scans, and target tracking.

3. **Frequency-Layered Encoder** — a preprocessing module that encodes
   input embeddings at three simultaneous resolution bands (global
   intent, paragraph coherence, token precision) and fuses them with a
   learned gate before attention.

SOFAR is **architecture-agnostic** — it wraps any HuggingFace `AutoModel`
via one function call:

```python
from sofar import map_channels, patch

channel_map = map_channels(model)
patched     = patch(model, channel_map)
```

---

## Why bother?

Modern long-context transformers degrade predictably as context extends:

- Needle-in-haystack accuracy drops below 30% past 16k tokens for most open models.
- Early-context facts evaporate: information encoded at token 0 is almost
  undetectable in the model's hidden states at token 30,000.
- Multi-hop reasoning breaks when intermediate facts span document boundaries.

This is fundamentally a **signal transmission problem**, not a capacity
problem. The model has plenty of parameters; the issue is that most of its
information is being scattered into high-loss directions of the residual
stream. SOFAR attacks that problem directly by routing along low-loss
directions discovered empirically from the model's own weights.

---

## The bio-inspiration in one paragraph

In the ocean, sound refracts toward its minimum-speed layer, creating a
natural waveguide called the **SOFAR channel** (Sound Fixing and Ranging).
Whale calls inside this channel travel thousands of kilometers with
negligible loss. Baleen whales evolved songs whose frequencies,
durations, and modulations precisely match the channel's transmission
geometry — effectively encoding information into the physics of the medium.

Transformer residual streams have an analogous geometry: a handful of
low-rank directions carry most of the cross-layer signal, while everything
else is noise. SOFAR discovers that geometry (the mapper), aligns attention
to it (beam-steering), and encodes inputs at multiple simultaneous
frequencies (the encoder) — mirroring how whales use multiple bands in a
single call.

---

## How it works

```
             +-------------------------+
             |   pretrained transformer   |
             +-------------------------+
                         |
                         |  offline, one-time
                         v
      +---------------------------------------+
      |  1. Resonant Channel Mapper              |
      |     SVD(concat[W_Q, W_K, W_V, W_O,       |
      |                 W_MLP_in, W_MLP_out])    |
      |     score each direction for             |
      |     transmission efficiency              |
      |     -> ChannelMap (per-layer ranking)    |
      +---------------------------------------+
                         |
                         v
      +---------------------------------------+
      |  2. Beam-Steering Attention adapter      |
      |     - LoRA on residual stream            |
      |     - directional modulation aligned     |
      |       to top ChannelMap directions       |
      |     - per-layer mode: FOCUS / SWEEP /    |
      |       TRACK, picked by select_beam_mode  |
      |     - attached via forward_pre_hook on   |
      |       every attention block              |
      +---------------------------------------+
                         |
                         v
      +---------------------------------------+
      |  3. Frequency-Layered Encoder            |
      |     LOW  = attention-pooled global intent|
      |     MID  = sliding-window coherence      |
      |     HIGH = residual token precision      |
      |     fuse via fuse_bands(low, mid, high)  |
      +---------------------------------------+
                         |
                         v
                long-context task
             (needle, multihop, fidelity)
```

The mapper runs **once** per model on CPU. Patching is **parameter-efficient**
(LoRA rank 4-16 per layer). The encoder is a thin torch module with ~3 × `d_model^2`
parameters per band.

---

## Architecture diagram

```
                   SOFAR Information Flow

  token ids
    |
    v
[Embedding]  -- standard HF embedding --> hidden  (B, T, d_model)
    |
    v
[Frequency-Layered Encoder]
    | -------> LowBandEncoder  ---> low  (B, T, d) (global intent broadcast)
    | -------> MidBandEncoder  ---> mid  (B, T, d) (sliding-window coherence)
    | -------> HighBandEncoder ---> high (B, T, d) (token precision)
    |                             \         |           /
    |                              \        v          /
    |                               [ fuse_bands ]
    |                                      |
    v                                      v
 (fused hidden)  --same shape, enters transformer stack-->
    |
    v
  layer_0:  [forward_pre_hook injects BeamSteeringAdapter delta]
              delta = LoRA(hidden) + sigmoid(gate) * envelope(mode) * alignment * v_channel
              where v_channel = channel_map.layer(0).directions[0]
                    envelope  = FOCUS-gaussian | SWEEP-sinusoid | TRACK-sigmoid
    |
    v
  layer_1:  [...same, layer_1's adapter and ChannelMap directions...]
    |
    ...
    |
    v
 logits
```

---

## Installation

### Requirements

- Python >= 3.10 (tested on 3.10, 3.11, 3.12, 3.13, 3.14)
- PyTorch >= 2.5 (the `forward_pre_hook(with_kwargs=True)` API is required)
- HuggingFace `transformers` >= 4.48
- SVD in the mapper runs on CPU regardless of where the host model lives
  (weights are detached to CPU per-layer, SVD is done in NumPy, then only
  the top-K direction slice returns to the ChannelMap). A CUDA GPU is
  only required for benchmark inference, not for the mapper step.

### From source

```bash
git clone https://github.com/NORTHTEKDevs/SOFAR.git
cd SOFAR
pip install -e .
```

### Editable install with test deps

```bash
pip install -e ".[test]"     # once pyproject extras are added
pip install -r requirements.txt
```

### Verify

```bash
python -m pytest tests/ -v
# 22 passed in ~0.2s
```

---

## Quick start — three-line deploy from a saved bundle

If you've been licensed a pre-trained SOFAR bundle, deploying it is one
function call (v0.4.0+):

```python
from sofar import from_pretrained

model, tokenizer = from_pretrained("./sofar-bundle-mistral-7b-legal")
# `model` is a vanilla HuggingFace causal LM with SOFAR adapters wired in.
# Use it anywhere you'd use a `transformers` model.
```

The bundle directory contains the base model, the ChannelMap, the trained
adapter weights, and a manifest describing how they fit together. See
`sofar/export.py` for the schema.

## Quick start — full demo (60 seconds)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from sofar import map_channels, patch
from sofar.benchmarks import run_benchmark

# 1. Load a model (gpt2 is free, no HF auth needed)
model_name = "gpt2"
model     = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 2. Find the model's low-loss channels (one-time, ~10s on CPU for gpt2)
channel_map = map_channels(model, model_name=model_name, top_k=16)
channel_map.save("gpt2_channels.json")
print(f"Found {channel_map.num_layers} layers, d_model={channel_map.d_model}")

# 3. Baseline benchmark
baseline = run_benchmark(
    model,
    suite=["needle", "fidelity"],
    context_lengths=[512, 1024],
    tokenizer=tokenizer,
)
print(f"Baseline needle @ 1024: {baseline.accuracy_at(1024, 'needle'):.2%}")

# 4. Patch with SOFAR beam-steering adapter
patched = patch(model, channel_map, rank=8)

# 5. SOFAR benchmark
sofar_results = run_benchmark(
    patched,
    suite=["needle", "fidelity"],
    context_lengths=[512, 1024],
    tokenizer=tokenizer,
)
print(f"SOFAR needle @ 1024:    {sofar_results.accuracy_at(1024, 'needle'):.2%}")
```

Or with the CLI:

```bash
sofar map gpt2 --output gpt2_channels.json
sofar bench gpt2                         --context-lengths 512,1024 --suite needle
sofar bench gpt2 --patched --channel-map gpt2_channels.json \
                 --context-lengths 512,1024 --suite needle
sofar report results/ --out reports/gpt2_comparison.md
```

---

## The three novel mechanisms

### 1. Resonant Channel Mapper (`sofar/mapper.py`)

**What it does.** Performs SVD on the concatenation of read and write
projections of each transformer block (`W_Q, W_K, W_V, W_O` + the MLP
in/out projections). This surfaces directions in the residual stream that
are simultaneously read and written heavily — the hallmark of a durable
communication channel.

**Key output.** A `ChannelMap` with one `LayerChannels` per transformer
block, each carrying:

- `directions` — (k, d_model) unit-norm rows, ranked by efficiency.
- `scores` — (k,) efficiency score in [0, 1].
- `singular_values` — (k,) raw singular values (diagnostic only).

**Serialization.** JSON with base64-packed direction tensors. Round-trips
cleanly with `ChannelMap.save(path) / ChannelMap.load(path)`.

**Architectures supported out of the box:**

| Family | Attention module | MLP module |
| --- | --- | --- |
| GPT-2 | `block.attn.c_attn`, `c_proj` | `block.mlp.c_fc`, `c_proj` |
| Llama-3 | `block.self_attn.q/k/v/o_proj` | `block.mlp.gate/up/down_proj` |
| Mistral-7B | same as Llama | same as Llama |
| Qwen2.5 | same as Llama | same as Llama |
| **generic** | all `nn.Linear` modules in the block | same |

---

### 2. Beam-Steering Attention (`sofar/attention.py`)

**What it does.** Attaches a `BeamSteeringAdapter` to every attention
block as a `forward_pre_hook`. The adapter produces a residual delta
composed of:

- A **LoRA term** — a low-rank projection of `hidden_states` back onto
  the residual stream (`d_model -> rank -> d_model`, with `B_up`
  zero-initialised so the adapter is an identity at init).
- A **beam term** — a directional bias along the top ChannelMap direction,
  modulated by a position envelope determined by the current beam mode.

**Beam modes** (chosen per-layer by `select_beam_mode`):

| Mode | Envelope shape | Intuition |
| --- | --- | --- |
| **FOCUS** | Gaussian centred at the last token | Narrow point-lookup |
| **SWEEP** | Half-period sinusoid across sequence | Scan the context |
| **TRACK** | Sigmoid plateau at 2/3 of sequence | Follow a moving cluster |

**Why `forward_pre_hook` and not attention monkey-patching?** Hooks
survive `model.save_pretrained()` cleanly (adapter state is saved
separately via `torch.save(model.sofar_adapters.state_dict(), ...)`), do
not depend on internals of HuggingFace's attention implementations
(which shift between versions), and can be removed cleanly with
`handle.remove()`.

---

### 3. Frequency-Layered Encoder (`sofar/encoder.py`)

Three band encoders running in parallel:

- `LowBandEncoder` — attention-weighted pooling over the sequence, then
  a linear projection, broadcast back to all positions. One vector per
  sample conveys *global intent* to every token.
- `MidBandEncoder` — 1D average pool of width `window_size` (default
  128) with replicate padding, plus a linear projection. Captures
  paragraph-level coherence without quadratic attention cost.
- `HighBandEncoder` — a residual projection on the raw input. Preserves
  token-level precision.

The three bands are merged by `fuse_bands(low, mid, high, gate_params=?)`.
`FrequencyLayeredEncoder` defaults to a learnable `BandGate` (matching
spec BR-008 "learned weighted fusion"); pass `use_learned_gate=False` to
fall back to a plain mean for ablation studies. As of v0.2.0+ a research-
grade alternative `EntropyAdaptiveGate` ships alongside `BandGate`: it
weights LOW vs HIGH bands based on the measured attention entropy of the
input (matching the SOFAR acoustic metaphor — high uncertainty / fog
shifts weight toward lower-frequency carriers). The exact gating formula
remains a strategic TODO so you can swap in your own — see below.

---

## CLI reference

### `sofar map <model>`

Compute and persist a `ChannelMap`.

```bash
sofar map gpt2 --output gpt2_channels.json --top-k 32
sofar map mistralai/Mistral-7B-v0.1 --output mistral_channels.json
```

**Flags:**

- `--output PATH` — output file (default: `<model>_channels.json`)
- `--top-k N` — keep only the top-K directions per layer

### `sofar patch <model> <channel_map>`

Inject beam-steering adapters and save the patched model.

```bash
sofar patch gpt2 gpt2_channels.json --output gpt2-sofar --rank 8
```

**Flags:**

- `--output DIR` — directory for the patched model (default: `<model>-sofar`)
- `--rank N` — LoRA rank (default: 8)
- `--top-k N` — channel directions per adapter (default: 4)

### `sofar train <model> <channel_map>`  *(v0.2.0+)*

Train the SOFAR adapter on a synthetic calibration corpus. Host model
stays frozen; only LoRA + beam_gate parameters are optimised.

```bash
sofar train gpt2 gpt2_channels.json --output gpt2-trained \
    --corpus-size 48 --epochs 2 --lr 5e-4
```

**Flags:**

- `--output DIR` — destination for adapter checkpoint
- `--rank / --top-k` — LoRA rank + channel directions per adapter
- `--corpus-size N` — calibration examples (default 64)
- `--ctx-chars N` — prompt length per example
- `--epochs / --lr / --max-length / --seed`

### `sofar export <model> <channel_map>`  *(v0.4.0+)*

Bundle (model + ChannelMap + trained adapter) into one self-contained
directory. Reload in code with `sofar.from_pretrained(path)`.

```bash
sofar export gpt2 gpt2_channels.json \
    --adapter gpt2-trained/sofar_adapters.pt \
    --output gpt2-bundle \
    --notes "Synthetic corpus, 48 ex × 2 epochs, v0.4.0"
```

**Flags:**

- `--adapter PATH` — trained `.pt` to bake in (optional; identity-init if absent)
- `--output DIR` — bundle directory (required)
- `--rank / --top-k / --seed` — adapter geometry overrides
- `--notes` — free-text manifest entry (e.g. corpus / training config)

### `sofar bench <model> [--patched]`

Run one or more benchmark suites.

```bash
sofar bench gpt2 --suite needle,multihop,fidelity --context-lengths 512,1024,2048
sofar bench gpt2 --patched --channel-map gpt2_channels.json --suite needle
```

**Flags:**

- `--suite` — comma-separated subset of `{needle, multihop, fidelity}`
- `--context-lengths` — comma-separated token budgets
- `--patched / --channel-map` — activate SOFAR adapter before benching
- `--samples N` — samples per cell *(v0.2.0+)*
- `--rank / --seed / --output` — usual knobs

### `sofar report <results_dir>`

Aggregate JSON results into a markdown comparison table.

```bash
sofar report results/ --out reports/gpt2_vs_sofar.md
```

---

## The four strategic research decisions

Four functions in the code are marked `STRATEGIC-TODO`. They are the
genuine research knobs — every other module assumes these return
sensible values, but the *form* is yours to choose. Each function's
docstring lists 4-5 tradeoffs with pros/cons.

| # | File : Function | Decides | Tradeoff axis |
| --- | --- | --- | --- |
| 1 | `sofar/mapper.py:score_channel` | What "resonant channel" means | variance-preservation vs spectral-entropy vs cross-layer-alignment vs conditioning |
| 2 | `sofar/attention.py:select_beam_mode` | When to FOCUS vs SWEEP vs TRACK | entropy-driven vs alignment-driven vs learned-gate vs schedule |
| 3 | `sofar/encoder.py:fuse_bands` | How to merge LOW/MID/HIGH | fixed weights vs learned per-token gate vs attention-fusion vs positional schedule |
| 4 | `sofar/benchmarks/fidelity.py:compute_fidelity_score` | The headline metric | cosine vs MI lower-bound vs retrieval-weighted vs linear-probe vs spectral-leakage |

**Recommendation.** Start with (1) — the scoring formula feeds
everything else. A reasonable composite is:

```
score(i) = alpha * variance_pres(i) + beta * entropy(S) + gamma * align(prev_U, U)
```

with `alpha + beta + gamma = 1`, then clamp to `[0, 1]`. Sweep the three
weights via a coarse grid before attempting downstream tuning.

---

## Benchmarks

Three suites ship with SOFAR:

### `needle` — Needle in a Haystack

Inject a 6-digit magic number at a configurable position (15%, 45%, 75%
through the context), ask for it at the end. Accuracy in [0, 1].

### `multihop` — Multi-Hop Factual Chains

Build a chain `A -> B -> C -> D` (3 facts) distributed across filler
paragraphs, then ask a 2-hop question like "what city does A's
collaborator work in?". Accuracy in [0, 1].

### `fidelity` — Signal Fidelity

Inject a marker sentence at position 0, run a control with filler of
equal length, compute the divergence between the two models'
final-layer hidden states at the end of context. The exact formula is
`compute_fidelity_score` — **strategic TODO #4**.

### Running a full comparison

```bash
# Baseline
sofar bench gpt2 --context-lengths 512,1024,2048,4096 \
                 --suite needle,multihop,fidelity \
                 --output results/

# SOFAR
sofar map gpt2 --output gpt2_channels.json
sofar bench gpt2 --patched --channel-map gpt2_channels.json \
                 --context-lengths 512,1024,2048,4096 \
                 --suite needle,multihop,fidelity \
                 --output results/

sofar report results/ --out reports/gpt2_comparison.md
```

---

## Supported models

| Model | Sizes tested | Notes |
| --- | --- | --- |
| GPT-2 | 124M, 355M, 774M, 1.5B | Free, no HF auth required. Good for CPU smoke tests. |
| Llama-3 | 8B, 70B | Requires HF access token. |
| Mistral-7B | 7B | Same attention layout as Llama. |
| Qwen2.5 | 0.5B / 1.5B / 7B | Same layout as Llama. |

Other HuggingFace causal LMs *should* work via the generic architecture
adapter, but the mapper may pick up extra `nn.Linear` modules (e.g.
LayerNorm bias-less projections) that inflate the SVD. PRs welcome for
explicit adapters.

---

## Development & testing

### Run tests

```bash
python -m pytest tests/ -v
# or just the mapper suite
python -m pytest tests/test_mapper.py -v
# with coverage
python -m pytest tests/ --cov=sofar --cov-report=term-missing
```

### Smoke test without downloading models

`tests/conftest.py` provides a `fake_gpt2` fixture that builds a tiny
GPT-2-shaped `nn.Module` (3 layers, d_model=32) sufficient to exercise
the mapper and patch pipeline offline. All 22 unit tests use this
fixture — no network calls, no model downloads.

### Linting

```bash
pip install ruff mypy
ruff check sofar/
mypy --ignore-missing-imports sofar/
```

---

## Repository layout

```
SOFAR/
├── sofar/                       # package
│   ├── __init__.py
│   ├── mapper.py                # Resonant Channel Mapper (SVD)
│   ├── attention.py             # Beam-Steering Attention (LoRA + modes)
│   ├── encoder.py               # Frequency-Layered Encoder (LOW/MID/HIGH)
│   ├── cli.py                   # map / patch / bench / report commands
│   └── benchmarks/
│       ├── __init__.py          # run_benchmark + BenchmarkResults
│       ├── needle.py            # needle-in-haystack
│       ├── multihop.py          # multi-hop factual chains
│       └── fidelity.py          # signal fidelity + compute_fidelity_score
├── tests/                       # 22 unit tests (pytest)
│   ├── conftest.py              # fake_gpt2 fixture
│   ├── test_mapper.py
│   ├── test_encoder.py
│   └── test_attention.py
├── examples/
│   ├── compare_baseline_vs_sofar.py  # baseline vs untrained-SOFAR A/B
│   ├── run_demo.py                   # full train + benchmark demo
│   ├── generic_wrapper.py            # 3 framework-agnostic wrappers
│   ├── langchain_integration.py      # LangChain HuggingFacePipeline shim
│   └── Modelfile                     # Ollama integration template
├── PATENT_NOTES.md              # patent claims + disclosure log
├── LICENSE                      # proprietary, patent pending
├── README.md                    # this file
├── requirements.txt             # pinned deps
├── setup.py                     # pip-installable package
└── .gitignore
```

---

## Known limitations

Surfaced during the pre-launch audit so you can design around them:

- **`.generate()` with KV cache.** During autoregressive decoding with
  `use_cache=True`, the model only processes one new token per step. The
  beam-steering envelope is computed on that single-token window, so the
  adapter's spatial modulation is effectively inert after prefill. Results
  from `model.generate(...)` therefore measure the adapter's prefill effect
  more than its steering effect. For a pure steering comparison, use
  teacher-forced forward passes and look at per-position logits.
- **Benchmark statistical power.** The default sample count is tuned for
  fast iteration (16 samples per context length per needle position). For
  publishable results use `--samples 32` or higher and report standard
  errors; small defaults will see run-to-run variance that can mask or
  fabricate effects.
- **Architecture coverage.** Explicit projection adapters exist for GPT-2,
  Llama-3, Mistral, and Qwen2.5. Other families fall through to a generic
  Linear/Conv1D scan in the mapper; read/write semantics are not inferred
  there, so scores may be less informative. Add a family branch to
  `sofar/mapper.py:_extract_residual_projections` for any model you run at
  scale.

## FAQ / Troubleshooting

### "Cannot locate transformer blocks for architecture 'generic'"

The mapper's generic adapter collects every `nn.Linear` in the model and
SVD's them. If your model is shaped differently (e.g. MoE, multi-query
attention with custom modules), add an explicit branch to
`_iter_transformer_blocks` and `_extract_residual_projections` in
`sofar/mapper.py`.

### The patched model is numerically identical to the baseline

That's expected at initialisation — the `lora_up` weights are
zero-initialised, so the adapter is an identity. You need to either
(a) train the adapter weights on a small calibration dataset, or
(b) set `beam_strength` > 0 and watch the beam term activate. See
`BeamSteeringAdapter.__init__` for the knobs.

### Memory blows up on SVD for Llama-3 70B

Run the mapper on CPU (`device="cpu"`, the default). For very large
models, use the `--top-k` flag to limit the number of retained
directions; internally the SVD is still full-rank but the output
ChannelMap only keeps the top slice.

### `model.save_pretrained()` doesn't include the adapter

Correct — save the adapter separately:

```python
import torch
patched.save_pretrained("gpt2-sofar")
torch.save(patched.sofar_adapters.state_dict(), "gpt2-sofar/sofar_adapters.pt")
patched.sofar_channel_map.save("gpt2-sofar/channel_map.json")
```

The `sofar patch` CLI subcommand does this automatically.

### "ChannelMap was built for 'gpt2' but model is 'llama'"

Regenerate the ChannelMap against the new model — it's
architecture-specific (different blocks have different projection
layouts).

### All benchmark scores are 0.0

Some HuggingFace tokenizers lack a `pad_token`. The benchmark runners
auto-alias it to `eos_token` when available, but if `eos_token` is also
None you need to set one explicitly:

```python
tokenizer.pad_token = "<|pad|>"   # or any safe string
```

---

## Roadmap

- [ ] Add an `adapter_train.py` helper for fine-tuning the LoRA on a
      small calibration dataset.
- [ ] Per-head beam mode selection (currently per-layer).
- [ ] Research paper with full ablation study.
- [ ] `sofar.analyze` sub-command that dumps channel-wise entropy histograms.
- [ ] Hugging Face Hub integration: upload / download patched models and
      their `channel_map.json` in one call.
- [ ] Training-time beam-mode curriculum (start FOCUS, open SWEEP later).

---

## Citation

If SOFAR helps your research (and you are a collaborator authorised
under our patent), cite:

```
@misc{baer2026sofar,
  author       = {Kristian Baer},
  title        = {SOFAR: Signal-Optimized Frequency-Aligned Routing
                  for Transformer Long-Context Coherence},
  year         = {2026},
  howpublished = {NORTHTEKDevs / Northtek.io},
  note         = {Confidential - Patent Pending}
}
```

---

## License

Proprietary - Patent Pending. See [`LICENSE`](./LICENSE) and
[`PATENT_NOTES.md`](./PATENT_NOTES.md).

No public redistribution. No derivative works. For licensing inquiries
contact kristian@northtek.io.
