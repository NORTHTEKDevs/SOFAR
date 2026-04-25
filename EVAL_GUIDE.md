# SOFAR Evaluation Guide

> Designed for technical buyers comparing SOFAR against status-quo
> long-context approaches. Should give your ML lead enough to run a
> credible bake-off in 1-3 weeks.

This guide describes how a prospective licensee should evaluate SOFAR:
what to measure, what numbers count as good, what failure modes to look
for, and how to talk to your team about whether the bet is worth making.

---

## Step 1 — Run the demo (60 minutes)

```bash
git clone https://github.com/NORTHTEKDevs/SOFAR.git   # access granted post-NDA
cd SOFAR
pip install -e .
python examples/run_demo.py --model gpt2 --quick
```

This runs end-to-end on CPU in ~90 seconds and emits
`results/demo/BENCHMARKS.md` with numbers similar to ours
(see [reference benchmarks](./results/full/BENCHMARKS.md)).

Expected output: needle accuracy goes from 0% baseline → 25-45% with the
trained adapter at 256-768 token contexts on GPT-2-small. If your run
deviates by more than ±15 percentage points from those, something in your
environment is off (different transformers version, different tokeniser
defaults). Email us before drawing conclusions.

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

## Failure modes to watch for

These are the patterns we've seen in our own testing. Catching them in
evaluation prevents late-stage surprises.

### `.generate()` with KV cache softens the effect

During autoregressive generation with `use_cache=True`, the adapter sees
single-token hidden states after prefill. The beam-steering envelope
degenerates on length-1 inputs, so the effect is concentrated in the
prefill pass. **Mitigation**: evaluate using teacher-forced forward
passes for headline numbers; report `.generate()` numbers separately as
"deployed" performance.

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

## Talking to your team

Three questions worth pushing on internally before signing:

1. **"Would the same outcome be achievable with just RAG?"** For some
   tasks (factoid retrieval over a fixed corpus), yes. SOFAR is most
   defensible on tasks where the relevant context is the *current
   conversation / document*, not retrievable knowledge.
2. **"Are we paying for IP or for a service?"** SOFAR is IP licensing.
   The patent claims, the trained adapters, and the integration support
   are what you're buying. If your team treats it as a hosted service,
   you'll be disappointed.
3. **"What's our exit if it doesn't work?"** All paid tiers include a
   30-day evaluation window with credit toward the annual fee. If the
   numbers from Step 4 above don't justify the spend, don't sign.

---

## Talk to us

`kristian@northtek.io` — direct email to the founder. We respond
personally to all evaluation requests. The "Schedule a demo" link is
deliberately not here; we'd rather you run the demo yourself first and
come to the call with numbers.
