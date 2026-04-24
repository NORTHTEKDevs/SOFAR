# SOFAR

**Signal-Optimized Frequency-Aligned Routing**

Bio-inspired acoustic geometry routing for transformer models. SOFAR treats the
transformer residual stream as a lossy acoustic medium and routes information
through privileged low-loss "channels" the same way baleen whales exploit the
oceanic SOFAR waveguide to transmit signals across thousands of kilometers.

> **CONFIDENTIAL - PATENT PENDING.** See `PATENT_NOTES.md`.

---

## Why

Modern long-context transformers degrade predictably as context extends: early
context evaporates, needle-in-haystack accuracy collapses, and multi-hop
reasoning breaks across document boundaries. This is an **information-
transmission** problem, not a capacity problem - most of the model's signal is
being scattered into high-loss directions.

Whales solved an analogous problem 50 million years ago. In the ocean's SOFAR
channel, sound refracts minimally and travels thousands of kilometers with low
attenuation. Whale song evolved to match that channel's geometry.

SOFAR does the same for transformers:

1. **Find the channel.** SVD the residual stream; rank directions by transmission efficiency.
2. **Point the beam.** Replace broadcast attention with steerable beams aligned to those directions.
3. **Modulate the carrier.** Encode context at three simultaneous frequency bands.

---

## Architecture

```
          input tokens
               |
               v
    +---------------------------+
    |  Frequency-Layered        |
    |  Encoder                  |
    |    LOW  MID  HIGH         |      three simultaneous
    |    \   |   /              |      resolution bands
    |     \  |  /               |      merged by learned
    |      \ | /                |      gating
    |    [fused embedding]      |
    +---------------------------+
               |
               v
    +---------------------------+
    |  Beam-Steering            |      directional attention
    |  Attention (LoRA)         |      aligned to ChannelMap
    |    FOCUS / SWEEP / TRACK  |      per-head mode selection
    +---------------------------+
               |
               v
    +---------------------------+
    |  Resonant Channel Mapper  |      offline SVD of W_Q/K/V/O
    |    -> ChannelMap          |      ranks embedding directions
    +---------------------------+      by transmission efficiency
               |
               v
          output logits
```

---

## Install

```bash
git clone https://github.com/NORTHTEKDevs/SOFAR.git
cd SOFAR
pip install -e .
```

Requires Python >= 3.10 and a CUDA-capable GPU for full benchmark runs (CPU
works for small-model smoke tests).

---

## Quick Start

```python
from transformers import AutoModelForCausalLM
from sofar import map_channels, patch, run_benchmark

# 1. Load a baseline model
model = AutoModelForCausalLM.from_pretrained("gpt2")

# 2. Find its low-loss channels
channel_map = map_channels(model)
channel_map.save("gpt2_channels.json")

# 3. Inject beam-steering attention
patched = patch(model, channel_map)

# 4. Compare on long-context tasks
baseline = run_benchmark(model, suite="needle", context_lengths=[4096, 16384])
improved = run_benchmark(patched, suite="needle", context_lengths=[4096, 16384])

print(f"Baseline 16k accuracy: {baseline.accuracy_at(16384):.2%}")
print(f"SOFAR 16k accuracy:    {improved.accuracy_at(16384):.2%}")
```

---

## CLI

```bash
# Offline: compute the ChannelMap for a model (SVD across all layers)
sofar map gpt2 --output gpt2_channels.json

# Inject the beam-steering adapter
sofar patch gpt2 gpt2_channels.json --output gpt2-sofar

# Run benchmarks
sofar bench gpt2              --suite needle,multihop,fidelity
sofar bench gpt2-sofar        --suite needle,multihop,fidelity --patched

# Generate a comparison report (markdown + JSON)
sofar report results/ --out reports/gpt2_vs_sofar.md
```

---

## Supported Models

Any model loadable via `transformers.AutoModel`. Tested / verified targets:

- GPT-2 (small, medium, large, xl)
- Llama-3 (8B, 70B)
- Mistral-7B
- Qwen2.5

Residual-stream topology varies across families; see `sofar/mapper.py` for
architecture adapters.

---

## Status

Alpha. The three novel mechanisms are all implemented; core research decisions
(channel scoring formula, beam mode selector, band fusion gate, fidelity
metric) are flagged as `STRATEGIC-TODO` in the code and should be tuned by the
researcher before running production benchmarks.

---

## License

Proprietary - Patent Pending. See `PATENT_NOTES.md`. No public redistribution.
