# Security Policy

SOFAR is open-source software under the Apache License 2.0 (see
[`LICENSE`](./LICENSE)). This document describes the supported versions
and how to report vulnerabilities.

## Supported Versions

The latest minor release on `main` receives security patches. Older
minor releases are not supported; please upgrade.

## Scope

This policy covers the SOFAR Python package and accompanying benchmark
harness in this repository. It does not cover:

- Third-party models loaded via `transformers.AutoModel*`
- Third-party datasets loaded for benchmarking
- Downstream applications that import SOFAR

## Reporting a vulnerability

Use GitHub's [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing/privately-reporting-a-security-vulnerability)
on this repository, or email the maintainer listed in `pyproject.toml`
with subject line `SECURITY: SOFAR <one-liner>`.

Please include:

1. A short summary of the issue and its impact (what an attacker could do).
2. Affected version(s) / commit SHA.
3. Reproduction steps or a proof-of-concept.
4. Whether you intend to disclose publicly, and on what timeline.

Do **not** open a public GitHub issue for security reports. Use the
private-reporting flow above so we can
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

