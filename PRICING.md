# SOFAR Pricing

> **CONFIDENTIAL.** Pricing reflects the v0.1.0 research-grade prototype.
> All tiers come with the proprietary [LICENSE](./LICENSE) terms; this
> document supplements but does not supersede the license.

SOFAR is sold as a **license + integration** package, not a SaaS subscription.
You run it on your own infrastructure against your own models; we license
the IP, give you the trained adapters, and stay involved through the
integration window.

---

## Tiers

### Academic — **$0 / year** (with attribution)

For students, postdocs, and faculty at accredited research institutions
(universities, government labs, registered non-profits) who want to use
SOFAR in published research.

| Includes | |
|---|---|
| Source-code license | full repo, single named PI + their direct students |
| Pre-trained adapter weights | for GPT-2 family models |
| ChannelMap presets | for the same models |
| Calibration corpus | the synthetic dataset + the three vertical templates |
| Reproduction scripts | `examples/run_demo.py` |
| Updates | continuous |
| Support | community email; best-effort response |
| Publication rights | yes, with mandatory attribution + 24-hour technical-review SLA |

**Requirements:**

- Cite Northtek SOFAR in any paper, preprint, or talk that uses the work.
- Submit drafts touching SOFAR's claims to `kristian@northtek.io` for
  technical review (24-hour SLA) before public posting. We reserve the
  right to suggest factual corrections; we do **not** gate publication.
- Do not deploy in commercial / production systems. Move to Research or
  Team tier if the work transitions to commercial use.

To activate: email `kristian@northtek.io` with your institutional
affiliation, advisor / PI name, and a one-paragraph research description.
Approved within 1-2 business days.

---

### Research — $4,900 / year (single seat)

For independent researchers, postdocs, and small academic groups who want
to evaluate SOFAR or use it in published work.

| Includes | |
|---|---|
| Source-code license | full repo, single named user |
| Pre-trained adapter weights | for GPT-2-small / -medium / -large |
| ChannelMap presets | for the same model family |
| Calibration corpus | the synthetic dataset used in our benchmarks |
| Reproduction scripts | `examples/run_demo.py` plus benchmark tooling |
| Updates | for 1 year |
| Support | community email; 5-business-day response |
| Publication rights | yes, with co-author attribution required |

Excluded: redistribution, sub-licensing, commercial deployment.

---

### Team — $24,000 / year (up to 5 seats)

For startups and product teams integrating SOFAR into a single internal
product.

| Includes | |
|---|---|
| Everything in Research | |
| Adapter weights for | Llama-3 8B, Mistral-7B, Qwen2.5-7B, Phi-3-medium |
| Custom ChannelMap mapping | one model family of your choice, included |
| Integration assistance | 8 hours of synchronous engineering support |
| Updates | for 1 year |
| Support | priority email; 1-business-day response |
| Deployment | one production environment, internal use only |

Excluded: external SaaS deployment, redistribution to your customers.

---

### Enterprise — $120,000 / year (unlimited internal seats)

For organisations deploying SOFAR across multiple internal products or as
a research-platform component.

| Includes | |
|---|---|
| Everything in Team | |
| Adapter weights for | any open-weights model up to 70B |
| Custom ChannelMap mapping | three model families, included |
| Integration assistance | 40 hours of synchronous engineering support |
| Custom calibration corpus | tailored to one of your domains (legal, medical, code, etc.) |
| Updates | continuous; quarterly minor releases |
| Support | dedicated Slack channel; 4-business-hour response |
| Deployment | unlimited internal environments |
| Indemnification | mutual, capped at fees paid |

Excluded: SaaS resale to your customers, branding as own.

---

### Custom — quote on request

For frontier labs, model providers, and platform companies who want SOFAR
integrated as a feature of their offering or licensed for SaaS resale.

Typical engagement shapes:

- **Per-deployment royalty**: percentage of revenue from products that ship
  SOFAR as a feature.
- **Acquisition / exclusive license**: full rights, capped time window.
- **Joint research agreement**: co-development on a frontier-model
  benchmark, joint publication, joint patent claims.

Contact `kristian@northtek.io` for terms.

---

## What you actually get for the money

Concretely, every paid tier includes:

1. **A trained `sofar_adapters.pt`** — not just the prototype scaffolding.
   Drops onto a frozen base model and produces measurable lift on
   long-context retrieval and signal fidelity (see
   [BENCHMARKS.md](./results/full/BENCHMARKS.md)).
2. **A `channel_map.json`** for your model — the mapper run is sometimes
   slow on 70B models (~1-2 hours on commodity CPU), and we ship it pre-baked.
3. **A reproducible benchmark harness** wired to your model. You run
   `python examples/run_demo.py --model <yours>` and see the same numbers
   we report.
4. **The strategic-TODO formulas filled in** at the v0.2.0 default. These
   are the four research decisions that shape behaviour; you can swap your
   own in if you have stronger ideas, but the defaults are themselves
   defensible and tested.
5. **Patent indemnity at Enterprise+** — we have provisional patent
   coverage and we make our license safe to use.

---

## What you do **not** get

Even at the highest tier:

- We do **not** train your base model. Adapters only.
- We do **not** provide hosted inference. License is on-prem.
- We do **not** transfer the patent. Even an exclusive license keeps the
  underlying IP with Northtek.
- We do **not** open-source the kernel. Source is delivered under the
  proprietary license.

---

## Pilot terms

For Research and Team tiers, we offer a **30-day evaluation** at 25% of
the annual fee, with full credit toward the annual license if you proceed
within the evaluation window.

For Enterprise and Custom, the evaluation is bespoke; typical pattern is
a 60-day paid pilot scoped to a single benchmark and a go/no-go decision
gate.

See [EVAL_GUIDE.md](./EVAL_GUIDE.md) for what a pilot looks like.

---

## Comparison vs. alternatives

| Approach | What it costs | What it gets you |
|---|---|---|
| Train your own LoRA from scratch | 2-6 GPU-weeks, $5-50k cloud, ML hire | A LoRA tuned to your use case, no theoretical novelty |
| Buy a long-context model (Claude, GPT-4-128k) | $15-60 / 1M tokens, ongoing | Long context but no on-prem control, no IP ownership |
| RAG infrastructure (Pinecone, etc.) | $500-50k/mo | Long context via retrieval, fragile on multi-hop |
| **SOFAR Team license** | **$24k / year, on-prem** | **Architectural long-context fix on your own models, no per-token cost** |

The pitch: long-context-as-architecture is structurally cheaper than
long-context-as-context-window once volume is high enough.

---

## Volume / multi-year discounts

- 2-year prepay: **15% off**
- 3-year prepay: **25% off**
- Multiple tiers in one PO (e.g. 3× Team): **10% off**

Volume discounts do not stack with pilot evaluation credits.
