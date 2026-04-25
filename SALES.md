# SOFAR for enterprise on-prem AI deployments

**Northtek** | kristian@northtek.io | NDA-gated demo available

---

## The problem you have

You self-host an open-weight model (Llama, Mistral, Qwen, Phi) because
your industry can't send data to OpenAI or Anthropic. Compliance is
non-negotiable. Latency over a frontier API is a non-starter.

Your model is bad at long-context retrieval. Past 4-8k tokens, it forgets
facts from the start of the document. Your users notice. Your evaluations
show 0-20% needle-in-haystack accuracy on your own domain. RAG closes
some of the gap but breaks on multi-hop reasoning. Fine-tuning the base
model is multi-month, multi-GPU, and risks regressing on other tasks.

You have a long-context problem you cannot solve by buying API credits.

---

## What SOFAR does

A 30-minute one-time training step on your data turns it on.

SOFAR is a parameter-efficient adapter (LoRA-class, ~0.05% of base
parameters) that wraps any Hugging Face causal LM. It does three things
the base model wasn't doing:

1. **Discovers low-loss communication channels** in the model's residual
   stream via offline SVD. Once per model, takes minutes.
2. **Steers attention along those channels** via a directional bias with
   three operational modes (focused lookup, sweep search, target tracking).
   Selected per-layer based on what the input asks for.
3. **Encodes inputs at three resolutions simultaneously** (global intent,
   paragraph coherence, token precision). Merges them via a learned gate.

You patch your model with one function call, train the adapter on a few
hundred domain examples, deploy on the same hardware you already have.

---

## Numbers

Reference benchmark on GPT-2-small (124M parameters, smallest realistic
test target):

| Suite             | Context | Baseline | SOFAR-trained | Δ        |
|-------------------|--------:|---------:|--------------:|----------|
| Needle-in-haystack | 256    | 0.000    | 0.333         | +33.3pp  |
| Needle-in-haystack | 512    | 0.000    | 0.278         | +27.8pp  |
| Needle-in-haystack | 768    | 0.000    | 0.444         | +44.4pp  |
| Signal fidelity    | 256    | 0.027    | 0.054         | 2.0×     |
| Signal fidelity    | 512    | 0.007    | 0.016         | 2.3×     |
| Signal fidelity    | 768    | 0.014    | 0.019         | 1.4×     |

GPT-2-small literally cannot retrieve a fact from a 768-token haystack at
baseline (0% across the board). 30 seconds of LoRA training takes that to
44%.

Larger-model results land monthly. Numbers on Mistral-7B and Llama-3-8B
will be in the next reference report. To get pre-release access to those
under NDA, see "How to evaluate" below.

---

## How it stacks up against alternatives

| Approach | Per-token cost | Data sovereignty | Multi-hop | Up-front |
|----------|----------------|------------------|-----------|----------|
| Frontier API (Claude, GPT-4 long-context) | $15-60 / 1M tokens | **No** — data leaves your perimeter | Strong | None |
| RAG infrastructure | $500-50k / month | Yes | **Weak** — single-shot retrieval breaks across hops | 1-3 months engineering |
| Full fine-tuning of base model | GPU compute | Yes | Strong | 2-6 GPU-weeks, risk of regression |
| **SOFAR** | **$0** (no per-token costs) | **Yes** | **Strong** | **30 min training + $24-120k/yr license** |

SOFAR is a **structural** fix that runs once and amortises forever. The
license is a fixed cost, not a per-token tax. At scale, that math gets
extreme: a system processing 100M tokens/month against a frontier API
costs $1.5-6M/year. SOFAR is a $24-120k/year license that runs on
hardware you already own.

---

## What you actually receive

A signed paid license unlocks:

1. **Trained adapters** (`sofar_adapters.pt`) for your model family,
   pre-trained on a corpus you provide or one of our three vertical
   defaults (legal contracts, medical notes, source code).
2. **ChannelMaps** (`channel_map.json`) precomputed per-model. The SVD
   step is slow on 70B models (1-2 hours on commodity CPU); we ship it
   pre-baked.
3. **Reproducible benchmark harness** wired to your model. Run
   `python examples/run_demo.py --model <yours>` and verify the numbers
   we quote.
4. **Integration support**, scaled to tier (8-40 hours of synchronous
   engineering time).
5. **Patent indemnity** at Enterprise+. Provisional patent coverage
   protects you from third-party IP claims on the techniques SOFAR uses.

---

## Pricing

| Tier         | Price            | Best for |
|--------------|------------------|----------|
| Academic     | **$0** (attribution)  | Universities, labs, single-author papers |
| Research     | $4,900 / year    | Independent researchers, single-seat eval |
| Team         | $24,000 / year   | Startups, internal product, ≤5 engineers |
| Enterprise   | $120,000 / year  | Multi-product deployments, unlimited internal seats |
| Custom       | quote            | Frontier labs, model providers, SaaS resale |

Volume discounts: 15% off 2-year prepay, 25% off 3-year prepay. Pilot
window: 30-day evaluation at 25% of annual fee, full credit toward annual
license if you proceed.

Full terms: [`PRICING.md`](./PRICING.md), [`LICENSING.md`](./LICENSING.md).

---

## How to evaluate

A serious evaluation takes 1-3 weeks of an ML engineer's time.

**Step 1 — Run the public demo (60 minutes)**

```bash
git clone https://github.com/NORTHTEKDevs/SOFAR.git   # NDA-gated access
cd SOFAR
pip install -e .
python examples/run_demo.py --quick
```

Reproduces the GPT-2 baseline numbers above on CPU in 90 seconds.
Confirms the pipeline runs in your environment.

**Step 2 — Run on your model (1-2 days)**

```bash
python examples/run_demo.py --model <your-model-id>
```

Hitting your actual deployment target. Records baseline, untrained-SOFAR,
trained-SOFAR numbers across context lengths you care about.

**Step 3 — Use your own data (1-2 weeks)**

Replace the synthetic calibration corpus with 500-2,000 examples from
your domain. We provide `make_legal_corpus`, `make_medical_corpus`,
`make_code_corpus` as starting templates; for production training the
custom corpus is what matters.

Pass criteria for going to license: ≥15 percentage points improvement on
needle accuracy at your target context length, signal fidelity ≥1.5×,
inference overhead ≤3%, training fits in ≤4 GPU-hours.

Full protocol: [`EVAL_GUIDE.md`](./EVAL_GUIDE.md).

---

## What you do not get

We are not selling a hosted service. SOFAR is on-prem, by design. We do
not train your base model. We do not transfer the patent. The "SOFAR"
trademark and the technical framing remain ours; you license use, not
ownership.

If you want a hosted long-context API, the right answer is a frontier
provider (Claude, GPT-4). SOFAR exists for the case where that answer is
unavailable to you.

---

## Risk and limitations

**Honest caveats**:

- **Reference numbers are on a 124M model.** Numbers on 7B-70B will land
  in subsequent reports. If you want them under NDA before public
  release, ask.
- **`.generate()` with KV cache softens the effect.** SOFAR is most
  effective in the prefill pass; teacher-forced metrics are higher than
  end-to-end generation metrics. Plan benchmarks accordingly.
- **Calibration corpus quality matters.** A narrow corpus produces a
  narrow adapter. Plan for at least three task families in your training
  data.
- **Patent is provisional.** Filing is in progress. If a competing claim
  filed earlier surfaces during examination, license terms may need to
  be revisited; we share that risk transparently.

---

## Decision

The argument for SOFAR is concise:

> If you have a regulated-data, on-prem, open-weights deployment with a
> long-context retrieval problem, paying $24-120k a year to fix it
> structurally is cheaper than paying per-token to a frontier API and
> safer than rebuilding RAG infrastructure for multi-hop. The license
> amortises immediately at production volume.

If you fit that profile, the next step is a 30-minute call:
**kristian@northtek.io**, subject `SOFAR / <tier>`. Bring your model,
your data sovereignty constraint, and one concrete failure mode you're
trying to solve.

If you don't fit that profile — most companies don't — SOFAR isn't the
right tool. We'd rather hear that fast than ship you a license you don't
need.
