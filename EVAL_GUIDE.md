# SOFAR Evaluation Guide

How to evaluate SOFAR against status-quo long-context approaches: what
to measure, what numbers count as good, and what failure modes to watch
for during a bake-off.

---

## Step 1 — Run the demo (60 minutes)

```bash
pip install -e .
python examples/run_demo.py --model gpt2 --quick
```

This runs end-to-end on CPU in ~90 seconds and emits
`results/demo/BENCHMARKS.md` with numbers similar to the reference
benchmarks at [`results/full/BENCHMARKS.md`](./results/full/BENCHMARKS.md).

Expected output: needle accuracy goes from 0% baseline → 25-45% with the
trained adapter at 256-768 token contexts on GPT-2-small. If your run
deviates by more than ±15 percentage points, something in your
environment is off (different transformers version, different tokeniser
defaults).

---

## Step 2 — Run on your own model (1-2 days)

```bash
python examples/run_demo.py --model <your-model-id>
```

Use whichever causal LM you actually plan to deploy. SOFAR ships with
explicit family adapters for GPT-2, Llama-3, Mistral, and Qwen2.5; other
HuggingFace causal LMs go through a generic fallback.

**Plan for compute:**
- Mapper SVD: CPU, ~minutes for 7B, ~hour for 70B, ~few hours for MoE
- Adapter training: 1× A100 for 1-2 hours covers most cases
- Benchmark sweep: dominated by inference; budget 1-4 GPU-hours

**What to record:**
- Baseline needle accuracy at 4k / 8k / 16k / 32k
- SOFAR-trained needle accuracy at the same lengths
- Fidelity score deltas (signal preservation)
- Wall-clock time for mapper + training + bench

---

## Step 3 — Use your own data (1-2 weeks)

The synthetic calibration corpus shipped with SOFAR is a smoke-test
proxy. For real-world deployment you should train the adapter on:

- Long-context examples drawn from **your domain** (legal contracts,
  medical case notes, codebases, customer transcripts).
- Tasks that **exercise the failure mode you actually care about**
  (multi-hop reasoning, factual recall, cross-document coherence,
  long-conversation continuity).

We provide a `CalibrationExample` dataclass and a `train_adapter()` loop
that take any list of `(prompt, target)` pairs. Most prospects find that
500-2,000 domain examples are sufficient for a useful adapter; the
synthetic corpus uses 48 to demonstrate the pipeline.

---

## Step 4 — Compare against alternatives

Run the same evaluation suite against:

1. **Baseline** (no SOFAR, no other modifications)
2. **SOFAR-trained** (adapter trained on your corpus)
3. **RAG-equivalent**: retrieve top-k passages and inject before the
   query. Tools: LangChain, LlamaIndex, anything from your existing stack.
4. **Sparse-attention baseline**: Longformer-style sliding window, or
   FlashAttention with a longer context if your model supports it.
5. *(Optional)* **Frontier API**: Claude / GPT-4 long context as a ceiling
   reference.

The bet SOFAR makes: at production volume, an architectural fix is
cheaper per token than RAG infrastructure or per-query frontier API
calls. Your evaluation should price both axes.

---

## What "good" looks like

Concrete pass criteria for a typical buyer:

| Metric | Pass threshold | Why |
|---|---|---|
| Needle accuracy improvement at your target context length | ≥ 15 percentage points absolute | clear capability unlock |
| Signal fidelity score improvement | ≥ 1.5× over baseline | hidden states actually carry the early-context signal |
| Inference latency overhead | ≤ 3% wall-clock increase per token | adapter is cheap |
| Adapter training time | ≤ 4 GPU-hours on your full corpus | feasible to retrain quarterly |
| Reproducibility | identical seeds → identical outputs to within FP error | training is deterministic |

Anything substantially below those numbers is a real signal that SOFAR
isn't the right fit for your model + domain combination — and we'd
rather hear that from you in week 2 of a pilot than month 6 of a
deployment.

---

## Strategic constants — what's a default, what's been tuned

Three knobs in SOFAR are seeded from a single GPT-2 sweep, not from a
broad ablation. If your numbers don't match ours on a different model,
these are the first places to swap before concluding SOFAR doesn't fit.

| Knob | Default | Where | A/B knob |
|---|---|---|---|
| Channel scoring weights | `(0.55, 0.20, 0.25)` for `(variance, entropy, alignment)` | `score_channel` in `sofar/mapper.py` | `sofar map --scoring-formula <profile>` — choices: `default/v0`, `variance-only`, `alignment-only`, `entropy-only`, `uniform` |
| Beam-mode thresholds | `alignment > 0.45 -> TRACK`; `depth_fraction < 0.65 -> SWEEP`; else `FOCUS` | `select_beam_mode` in `sofar/attention.py` | edit constants directly; per-head selector planned for v0.5 |
| Fidelity weighting | `tau = seq_len / 4` (exponential late-position emphasis) | `compute_fidelity_score` in `sofar/benchmarks/fidelity.py` | edit `tau` directly; alternative formulations listed in the function's research note |

**Practical bake-off recipe:** on your model, run `sofar map ... --scoring-formula
variance-only` and `--scoring-formula alignment-only` alongside the
default, then compare needle accuracy at your target context length.
If `default/v0` is not the best of the three, train your adapter on the
winning profile and re-bench.

## FrequencyLayeredEncoder — opt-in research module

SOFAR's third mechanism (the LOW/MID/HIGH band encoder) is **opt-in**
via `--use-encoder` on the CLI or `use_frequency_encoder=True` in
`sofar.patch()`. It is OFF by default to keep the published baseline
benchmark numbers reproducible. Enable it explicitly when you want to
exercise all three SOFAR mechanisms end-to-end:

```bash
sofar patch  gpt2 cm.json --use-encoder
sofar train  gpt2 cm.json --use-encoder --epochs 3
sofar bench  gpt2 --patched --channel-map cm.json --use-encoder
sofar export gpt2 cm.json --output bundle/ --use-encoder
```

The encoder presence is recorded in the bundle manifest, so
`from_pretrained()` re-applies it automatically without an explicit
flag at load time. Mixing trained-with-encoder weights into a
patched-without-encoder model is refused at load time rather than
silently degrading.

**Identity-at-init caveat (v0.4.1):** the LoRA adapter is
zero-initialised, so a freshly patched, untrained model with
`use_frequency_encoder=False` is bit-identical to the baseline. The
encoder, by contrast, uses random `nn.Linear` initialisations - an
untrained `use_frequency_encoder=True` model will produce different
logits from the baseline before any training. Train the encoder +
adapter together via `sofar train ... --use-encoder` before drawing
comparisons, and never report "untrained SOFAR-with-encoder" numbers
as a baseline degradation: that gap is initialisation noise, not
SOFAR's effect.

## Inference-latency characterisation (measure these, don't guess)

SOFAR adds a per-layer adapter hook + (optional) a per-prefill encoder
hook. Concrete CPU latency overhead measured against a 124M-class
GPT-2 stack (`n_layer=8, n_embd=256`) on a 64-token prefill, untrained
weights:

| Variant | Prefill (seq=64) latency | Cache-cont (seq=1) latency |
|---|---|---|
| baseline (no SOFAR) | reference | reference |
| +adapter, *untrained* (identity-at-init fast path active) | ≈ 0% | ≈ 0% |
| +adapter, **trained** (LoRA + beam non-zero) | ≈ +60% | ≈ +60% |
| +encoder + adapter, **trained** | ≈ +90% (prefill only) | ≈ +60% |

**Read this carefully:** the +60% is on CPU where torch dispatch
dominates the absolute time. On GPU the relative overhead drops
sharply because the baseline forward becomes attention-quadratic and
the adapter's small ops are dwarfed by the base model's matmuls. We
do not publish GPU numbers ourselves until we have hardware-matched
evaluation; **measure on YOUR target hardware before signing**.

The encoder is FREE during the cache-continuation phase of
`model.generate()` because the encoder hook fires only on the first
transformer block, and that block's input during cache-cont is a
single-token tensor that flows through the encoder in microseconds.
The +30% encoder overhead seen on prefill is paid once per request,
not per token.

The identity-at-init fast path means an UNTRAINED adapter inserts no
measurable latency: lora_up = 0 and beam_gate = 0 both shortcircuit
to a zero delta with no per-layer math. This makes the LoRA-convention
"untrained adapter is exact identity" promise also a *performance*
guarantee, not just a numerical one.

**Memory overhead:** the adapter adds `n_layer × (rank × d_model × 2 +
top_k × d_model + 2)` parameters. For `n_layer=8, rank=8, d=256, top_k=4`
that is 8 × (8·256·2 + 4·256 + 2) ≈ 41k parameters - 0.03% of the base
124M-param GPT-2 footprint. The encoder adds ~3·d_model² = 200k params
for d_model=256 (similar fraction).

## Failure modes to watch for

These are the patterns we've seen in our own testing. Catching them in
evaluation prevents late-stage surprises.

### `.generate()` with KV cache softens the *signal*, not the *cost*

During autoregressive generation with `use_cache=True`, the adapter
sees single-token hidden states after prefill. The beam-steering
envelope degenerates on length-1 inputs, so the *accuracy effect* is
concentrated in the prefill pass. **Mitigation**: evaluate using
teacher-forced forward passes for headline numbers; report
`.generate()` numbers separately as "deployed" performance.

(The encoder, by contrast, adds NO per-token cost during cache-cont -
see the latency table above. The earlier note about "encoder runs
every step" is empirically wrong; the cache-cont overhead is
dominated by the per-layer LoRA hooks, not the encoder.)

### Architecture drift between mapper and patch

If your inference runtime differs from the runtime used for `map_channels`
(e.g. mixed precision, quantisation, KV-cache compilation), the
ChannelMap directions may not align with the operational hidden states.
**Mitigation**: re-run the mapper in the same precision and runtime
configuration you'll deploy under, even if it's identical math.

### Calibration corpus too narrow

A corpus that drills only one task type (e.g. magic-number recall) trains
an adapter that helps only that task and may even hurt unrelated tasks.
**Mitigation**: balance your corpus across at least 3 task families.

### Sample-size noise in benchmark

Default benchmark sample sizes are tuned for fast iteration, not
significance. **Mitigation**: for any number you intend to publish or
present, raise `--bench-samples` to 32 minimum and report standard errors.

---

## Questions worth asking before adopting

1. **Would the same outcome be achievable with just RAG?** For some
   tasks (factoid retrieval over a fixed corpus), yes. SOFAR is most
   useful on tasks where the relevant context is the *current
   conversation / document*, not retrievable knowledge.
2. **What's the realistic latency budget?** SOFAR adds ~60% inference
   overhead on CPU for trained adapters. On GPU the relative cost is
   smaller. Measure on your target hardware before committing.
3. **What's the smallest model that works?** Run the recipe on the
   smallest member of your model family first; if the lift isn't
   visible there, it's unlikely to scale up cleanly.
