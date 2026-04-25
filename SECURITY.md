# Security Policy

> **CONFIDENTIAL - PATENT PENDING.** SOFAR is proprietary research IP held
> by Kristian Baer / Northtek. This document describes how to report
> vulnerabilities; it does **not** grant any right to redistribute, study,
> or derive from the source. See [`LICENSE`](./LICENSE) and
> [`PATENT_NOTES.md`](./PATENT_NOTES.md).

## Scope

This policy covers the SOFAR Python package and accompanying benchmark
harness in this repository. It does not cover:

- Third-party models loaded via `transformers.AutoModel*`
- Third-party datasets loaded for benchmarking
- Downstream applications that import SOFAR

## Reporting a vulnerability

Email **kristian@northtek.io** with subject line `SECURITY: SOFAR <one-liner>`.

Please include:

1. A short summary of the issue and its impact (what an attacker could do).
2. Affected version(s) / commit SHA.
3. Reproduction steps or a proof-of-concept.
4. Whether you intend to disclose publicly, and on what timeline.

Do **not** open a public GitHub issue for security reports. The repository
is private; even so, please use email for the initial report so we can
triage privately.

## Response timeline

| Stage | Target |
| --- | --- |
| Acknowledge receipt | within 3 business days |
| Initial triage + severity assessment | within 7 business days |
| Patch released to affected users | within 30 days for High/Critical |
| Public advisory (if applicable) | coordinated with reporter |

## Threat model

Because SOFAR is a Python library that:

- has **no network code**,
- has **no auth or session handling**,
- does **no SQL** or arbitrary command execution,
- does **not load pickled checkpoints** from untrusted paths,

the realistic attack surface is small. Reports we are most interested in:

1. **Supply-chain attacks** on pinned dependencies (`requirements.txt`,
   `pyproject.toml`).
2. **Resource exhaustion** in mapper / encoder / attention code paths
   (e.g. unbounded SVD on adversarial input).
3. **Numerical bugs** that silently corrupt model output (NaN, Inf, sign
   flips that would invalidate research conclusions).
4. **Information leakage** — unexpected logging or persistence of model
   weights or hidden states by SOFAR itself.

## Out of scope

- Vulnerabilities in PyTorch, NumPy, SciPy, transformers, etc. — please
  report those upstream.
- Issues that require local administrator access to the user's machine.
- Theoretical attacks without a concrete proof-of-concept.

## IP / disclosure

Do **not** publish architectural details (mapper formulas, beam-mode
selector logic, fusion gating, fidelity scoring) in any public security
advisory before checking with us. The same details that make a security
report useful also constitute the substance of pending patent claims.
