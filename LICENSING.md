# SOFAR Commercial Licensing

> This document describes the **terms** of commercial licenses. The
> [LICENSE](./LICENSE) file at the repo root states the proprietary
> default. PATENT_NOTES.md governs disclosure obligations.

SOFAR is licensed under one of four commercial agreements (Research /
Team / Enterprise / Custom). This document explains what each agreement
obligates Northtek to deliver, what it obligates the licensee to respect,
and what happens at termination.

---

## Common terms (all tiers)

### What's licensed

A non-exclusive, non-transferable, time-bounded license to:

1. Use the SOFAR source code in the licensee's own systems for the
   purposes specified in the tier (research / internal product / etc.).
2. Train, modify, and deploy adapter weights derived from the source.
3. Run benchmarks and report numerical results in licensee-internal
   documents.

### What's not licensed

The license does **not** grant:

- Sublicense rights (you cannot license SOFAR to your customers).
- Redistribution of source code or pre-trained adapter weights.
- Use of the "SOFAR" trademark or the cetacean-acoustic framing in
  marketing copy without prior written consent.
- Patent rights beyond the implicit license needed to use SOFAR
  internally. Outbound patent filings that build on SOFAR's claims must
  be coordinated with Northtek.

### Confidentiality

Source code, ChannelMaps, trained adapter weights, the strategic-TODO
formulas, and any architectural details disclosed during integration
support are **confidential information** under standard NDA terms.
Numerical benchmark results may be shared internally; external
publication of such results requires Northtek review (24-hour SLA).

### Updates and support

Each tier specifies a support response SLA and an update cadence. Updates
include: new family adapters, improved strategic-TODO formulas, new
benchmark suites, security patches. Major version upgrades (v1.0 → v2.0)
are included for the first year, then carry a separate upgrade fee.

### Audit rights

Northtek may request, no more than once per year and with 14-day notice,
a summary of how many seats / instances / models the license covers, to
confirm tier compliance. Audits are non-invasive: a written attestation
from a senior engineer is sufficient unless terms are clearly being
violated.

### Termination

The license terminates at the end of the term unless renewed.
Termination obligations:

- All deployed instances of SOFAR must be removed within 90 days.
- Trained adapter weights derived from SOFAR may be **retained** for
  internal documentation purposes but **not deployed** in any
  production system.
- Confidentiality obligations survive termination indefinitely.

### Assignment

The license is non-assignable without Northtek's prior written consent.
A licensee that is acquired must notify Northtek; the acquiring entity
must execute a fresh license at its appropriate tier within 30 days.

---

## Tier-specific terms

### Academic ($0 / year)

- **Eligibility**: students, postdocs, faculty at accredited universities,
  government research labs, registered 501(c)(3) non-profits.
- **Seats**: one named PI plus their direct supervisees.
- **Deployment**: research environments only. No commercial / production
  deployments. No bundling into a product or service that generates
  revenue.
- **Publication**: required attribution ("Northtek SOFAR (v0.x.x), used
  under academic license"). Drafts that disclose architectural details
  must be sent to `kristian@northtek.io` 24 hours before public posting
  for technical review. We may suggest corrections; we do not gate
  publication.
- **Patent**: Academic-tier work that produces independent inventions —
  the licensee retains ownership of those inventions. Inventions that
  build directly on SOFAR's claimed methods (channel mapping via SVD,
  beam-steering attention modes, multi-resolution band fusion) are
  subject to a no-cost cross-license to Northtek.
- **Termination**: license auto-terminates 30 days after the licensee
  leaves the qualifying institution. To continue, request a Research
  tier license at the standard fee.

### Research ($4,900 / year)

- **Seats**: 1 named user.
- **Deployment**: research environment only; no production deployment of
  derivative products.
- **Publication**: papers and preprints citing SOFAR are encouraged.
  Co-author attribution required ("Northtek SOFAR (v0.1.0), used under
  research license"); submit drafts for technical review (3-business-day
  SLA) before public posting.
- **Patent**: licensee retains ownership of any independent inventions;
  inventions that incorporate SOFAR's claimed methods are subject to a
  joint-coordination clause (we file together or you grant us a
  no-cost cross-license).

### Team ($24,000 / year)

- **Seats**: up to 5 named users; addition / replacement of seats is
  free within the term.
- **Deployment**: one internal product, one production environment.
- **Customer-facing**: products that include SOFAR may be sold to
  end-users so long as SOFAR itself is not the product. (Example: an
  internal analytics tool can use SOFAR; a "long-context-as-a-service"
  API cannot.)
- **Branding**: a small "Powered by SOFAR (Northtek)" footer is required
  in any UI that surfaces SOFAR's effect to end-users. Optional at
  Enterprise+.

### Enterprise ($120,000 / year)

- **Seats**: unlimited within the licensee organisation.
- **Deployment**: unlimited internal environments.
- **Customer-facing**: same as Team for SaaS resale (still excluded).
- **Branding**: footer optional.
- **Integration**: 40 hours of synchronous engineering support, billable
  at $400/hr beyond the included pool.
- **Indemnification**: mutual indemnity for IP claims, capped at fees
  paid in the prior 12 months.
- **Source escrow**: optional, $5,000 setup fee, $1,200/year maintenance.
  Releases on Northtek's bankruptcy or 90-day continuous support failure.

### Custom

Negotiated. Typical clauses:

- **Per-deployment royalty**: 2-5% of revenue from products that ship
  SOFAR as a feature. Tiered down with volume.
- **Time-bounded exclusivity**: e.g. "exclusive in healthcare for 2
  years, then non-exclusive". Carries a substantial premium.
- **Joint patent**: co-inventor status on improvements to SOFAR's
  claimed methods that arise during the engagement.
- **Acquisition option**: Right of First Refusal for Northtek if
  licensee considers a competing acquisition.

---

## How to start

1. Email `kristian@northtek.io` with: tier of interest, target model(s),
   deployment context, timeline.
2. We send a one-page eval agreement (mutual NDA + access grant).
3. You run `python examples/run_demo.py` against your target model.
4. If the numbers justify the spend, we send a formal license for
   counter-signature.
5. Wire transfer / ACH; license activates the same business day.

Typical evaluation-to-signature window: 2-6 weeks. Custom engagements
can take 60-120 days due to legal review on both sides.

---

## What you'd actually wire money for

A signed paid license unlocks four things at once:

1. **Use rights** - you can deploy SOFAR for the licensed purpose without
   risk of IP claim from us.
2. **Trained adapters** - we ship `sofar_adapters.pt` for the model
   families covered by your tier, pre-trained to a quality level the
   benchmark report demonstrates.
3. **ChannelMaps** - precomputed per-model so you skip the multi-hour
   SVD step on large models.
4. **Integration time** - direct synchronous time with the founder
   covering deployment, training-corpus design, and benchmark
   interpretation.

The first three are artifacts; the fourth is the part most licensees
actually under-budget for. Plan for it.
