# PATENT NOTES — SOFAR

**CONFIDENTIAL — PATENT PENDING**

- **Project:** SOFAR (Signal-Optimized Frequency-Aligned Routing)
- **Inventor / Assignee:** Kristian Baer — NORTHTEKDevs / Northtek.io
- **Date of Record:** 2026-04-24
- **Status:** Provisional filing in preparation. Do not publish, distribute, demo externally, or disclose architectural details prior to filing.

---

## Novel Claims

### Claim 1 — Resonant Channel Discovery via Spectral Decomposition of Transformer Residual Streams

A method for identifying privileged low-loss transmission subspaces inside a
pre-trained transformer by performing spectral decomposition (SVD) on the
residual-stream read/write matrices (`W_Q`, `W_K`, `W_V`, `W_O`, and the MLP
in/out projections) across all layers, then ranking embedding directions by a
composite "transmission efficiency" score that combines (a) variance
preservation across layers, (b) spectral entropy of singular-value
distribution, and (c) cross-layer alignment of top singular vectors. Resulting
ranked-direction set is termed a **ChannelMap**.

**Novelty:** Prior art on residual-stream interpretability (Elhage 2021, Olsson
2022) observes low-rank structure but does not use it as a routing substrate.
SOFAR treats these directions as a routable acoustic channel analogue.

### Claim 2 — Directional Beam-Steering Attention with Sweep / Focus / Track Modes

A LoRA-style adapter wrapping standard multi-head attention that replaces
uniform broadcast attention distributions with directional "beam" distributions
parameterised by (a) a beam center in sequence space, (b) a beam width, and (c)
a beam direction in the ChannelMap-defined embedding subspace. The adapter
supports three operational modes:

- **FOCUS:** concentrate attention energy on a narrow sequence region.
- **SWEEP:** scan the beam across the context window while tracking signal strength.
- **TRACK:** follow a high-salience token cluster as context extends.

Mode selection is performed per-head per-layer by a selector policy driven by
the current query, the ChannelMap, and recent attention entropy.

**Novelty:** Existing long-context attention variants (sliding-window,
dilated, ring, streaming) are fixed sparsity masks. SOFAR's beam is a *steerable*
continuous-position distribution whose direction is tied to the model's own
low-loss channel geometry.

### Claim 3 — Multi-Resolution Frequency-Layered Encoding (Cetacean-Inspired)

An encoder that produces three simultaneous embedding streams at different
semantic frequencies — LOW (global intent, single compressed vector), MID
(paragraph-level coherence, sliding window), HIGH (token-level precision,
standard) — and merges them via a learned gating mechanism before downstream
attention. Inspired by how baleen whales communicate across multiple
simultaneous frequency bands in the SOFAR channel.

**Novelty:** Hierarchical / multi-scale transformers exist (HIRE, Longformer
hierarchical) but they route serially or operate on distinct models. SOFAR
fuses three resolutions *in one embedding* and routes them through shared
beam-steered attention.

---

## Disclosure Log

Keep a running log of any disclosure event. Every prompt sent to a third-party
LLM that includes SOFAR architectural details must be recorded here with date,
recipient, and content summary.

| Date       | Event                                | Recipient / Audience    | Notes |
| ---------- | ------------------------------------ | ----------------------- | ----- |
| 2026-04-24 | Initial implementation drafted       | Claude (internal tool)  | Local use only, no external transmission |
| 2026-04-24 | v0.1.0 pushed to NORTHTEKDevs/SOFAR  | GitHub (private repo)   | Repo private; only NORTHTEKDevs has read access. Source visible to GitHub itself per ToS. |
| 2026-04-24 | v0.2.0 commercial doc set added      | NORTHTEKDevs/SOFAR private | PRICING.md, EVAL_GUIDE.md, LICENSING.md, CONTACT.md describe commercial offering. Architectural framing kept high-level (mechanisms named: SVD channel mapper, beam-steering attention, multi-resolution band fusion). No formula-level disclosure. |
| 2026-04-25 | v0.3.0 SALES.md + scaling numbers    | NORTHTEKDevs/SOFAR private | Sales one-pager strips bio framing; benchmark tables for GPT-2 small + medium. Numbers describable as performance lift; do not disclose strategic-TODO formulas. |
| 2026-04-26 | v0.4.0 + provisional preparation log | Internal                | export bundle + corpora + training tests added. No new external disclosures. |

---

## Do / Don't

**Do:**
- Keep repo private until provisional is filed.
- Commit PATENT_NOTES updates alongside code changes.
- Include the confidentiality header in any extracted module.

**Don't:**
- Publish benchmark results externally before filing.
- Demo beam-steering mode switching to outside parties.
- Include architectural descriptions in public talks, blog posts, or papers.
- Share the ChannelMap generation formula publicly.
