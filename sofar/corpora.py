# Copyright 2026 Kristian Baer
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
"""
Domain-specific calibration corpora for SOFAR adapter training.

Each generator produces template-based long-context examples shaped to
exercise the failure modes specific to that vertical. Use these as
starting points; for production-grade adapters, replace the templates
with samples drawn from your actual domain corpus.

Verticals shipped in v0.3.0:

- ``make_legal_corpus``     - contract clause recall + party tracking
- ``make_medical_corpus``   - patient-history continuity + medication recall
- ``make_code_corpus``      - cross-file symbol resolution + import tracking

Each function returns ``list[CalibrationExample]`` compatible with
:func:`sofar.train_adapter`.
"""

from __future__ import annotations

import random
from typing import Callable

from sofar.training import CalibrationExample


# ---------------------------------------------------------------------------
# Legal — contract review patterns
# ---------------------------------------------------------------------------


_CONTRACT_PARTIES = [
    ("Acme Industries Inc.", "Buyer"),
    ("Cascade Trading LLC", "Vendor"),
    ("Alpine Holdings", "Lessor"),
    ("Coastal Logistics", "Carrier"),
    ("Meridian Capital", "Lender"),
]
_CONTRACT_FILLER = (
    "Each party hereby represents and warrants to the other that, as of the "
    "Effective Date, it is duly organized, validly existing, and in good "
    "standing under the laws of its jurisdiction of formation, and has full "
    "corporate power and authority to enter into this Agreement and perform "
    "its obligations hereunder. The parties further acknowledge that this "
    "Agreement shall be governed by and construed in accordance with the "
    "laws of the State of Delaware, without giving effect to any choice or "
    "conflict of law provision or rule. "
)


def _legal_party_recall(rng: random.Random, ctx_chars: int) -> CalibrationExample:
    party_a, role_a = rng.choice(_CONTRACT_PARTIES)
    party_b, role_b = rng.choice(
        [p for p in _CONTRACT_PARTIES if p[0] != party_a]
    )
    head = (
        f"This Master Services Agreement is entered into between {party_a} "
        f"(\"the {role_a}\") and {party_b} (\"the {role_b}\"). "
    )
    body = _tile_to(_CONTRACT_FILLER, max(0, ctx_chars - len(head) - 80))
    prompt = head + body + f"\n\nWho is the {role_a} in this Agreement? Answer:"
    return CalibrationExample(
        prompt=prompt, target=f" {party_a}", category="legal-party"
    )


def _legal_clause_recall(rng: random.Random, ctx_chars: int) -> CalibrationExample:
    notice_days = rng.choice([15, 30, 45, 60, 90])
    head = (
        f"Section 14.2 (Termination for Convenience). Either party may "
        f"terminate this Agreement upon {notice_days} days' prior written "
        f"notice to the other party. "
    )
    body = _tile_to(_CONTRACT_FILLER, max(0, ctx_chars - len(head) - 80))
    prompt = (
        head + body
        + "\n\nHow many days of prior notice are required to terminate "
        + "this Agreement for convenience? Answer:"
    )
    return CalibrationExample(
        prompt=prompt, target=f" {notice_days}", category="legal-clause"
    )


def _legal_jurisdiction_recall(
    rng: random.Random, ctx_chars: int
) -> CalibrationExample:
    state = rng.choice(["Delaware", "California", "New York", "Texas", "Alaska"])
    head = (
        f"This Agreement shall be governed by and construed in accordance "
        f"with the laws of the State of {state}. "
    )
    body = _tile_to(_CONTRACT_FILLER, max(0, ctx_chars - len(head) - 80))
    prompt = (
        head + body
        + "\n\nWhich state's law governs this Agreement? Answer:"
    )
    return CalibrationExample(
        prompt=prompt, target=f" {state}", category="legal-jurisdiction"
    )


# ---------------------------------------------------------------------------
# Medical — patient-history continuity
# ---------------------------------------------------------------------------


_MEDICATIONS = [
    "metformin 500mg", "lisinopril 10mg", "atorvastatin 40mg",
    "amlodipine 5mg", "levothyroxine 50mcg", "metoprolol 25mg",
    "albuterol inhaler", "warfarin 5mg",
]
_CONDITIONS = [
    "type 2 diabetes mellitus", "essential hypertension",
    "hyperlipidemia", "hypothyroidism", "atrial fibrillation",
    "chronic kidney disease stage 3", "asthma", "GERD",
]
_MEDICAL_FILLER = (
    "Patient denies chest pain, shortness of breath, or palpitations at this "
    "visit. Vital signs are within normal limits with blood pressure 128/76, "
    "heart rate 72 and regular, oxygen saturation 98% on room air. Physical "
    "examination is unremarkable. Patient reports good adherence to current "
    "medication regimen and denies any new complaints. Review of systems is "
    "otherwise negative. "
)


def _medical_medication_recall(
    rng: random.Random, ctx_chars: int
) -> CalibrationExample:
    med = rng.choice(_MEDICATIONS)
    head = (
        f"Active medications on admission: {med}. "
        f"This is a continuation of long-standing therapy. "
    )
    body = _tile_to(_MEDICAL_FILLER, max(0, ctx_chars - len(head) - 80))
    prompt = (
        head + body
        + "\n\nList the active medication on admission: Answer:"
    )
    return CalibrationExample(
        prompt=prompt, target=f" {med}", category="medical-medication"
    )


def _medical_condition_recall(
    rng: random.Random, ctx_chars: int
) -> CalibrationExample:
    cond = rng.choice(_CONDITIONS)
    head = (
        f"Past medical history includes {cond}, well controlled at present. "
    )
    body = _tile_to(_MEDICAL_FILLER, max(0, ctx_chars - len(head) - 80))
    prompt = (
        head + body
        + "\n\nWhat is the patient's primary listed past medical condition? Answer:"
    )
    return CalibrationExample(
        prompt=prompt, target=f" {cond}", category="medical-condition"
    )


def _medical_allergy_recall(
    rng: random.Random, ctx_chars: int
) -> CalibrationExample:
    allergen = rng.choice(["penicillin", "sulfa drugs", "iodinated contrast",
                           "latex", "shellfish", "NSAIDs"])
    reaction = rng.choice(["rash", "anaphylaxis", "swelling", "hives"])
    head = (
        f"ALLERGIES: {allergen} (reaction: {reaction}). "
        f"Patient should not receive this agent. "
    )
    body = _tile_to(_MEDICAL_FILLER, max(0, ctx_chars - len(head) - 80))
    prompt = (
        head + body
        + "\n\nWhat is this patient allergic to? Answer:"
    )
    return CalibrationExample(
        prompt=prompt, target=f" {allergen}", category="medical-allergy"
    )


# ---------------------------------------------------------------------------
# Code — cross-file symbol resolution
# ---------------------------------------------------------------------------


_CODE_FILLER = (
    "    # Standard validation block: ensure inputs are well-formed before\n"
    "    # delegating to the underlying executor. Caller is responsible for\n"
    "    # supplying a non-null context and for handling any exceptions that\n"
    "    # propagate out of this method.\n"
    "    if context is None:\n"
    "        raise ValueError('context required')\n"
    "    logger.debug('processing batch with size=%d', len(payload))\n"
    "    metrics.increment('batch.processed')\n"
)


def _code_import_recall(rng: random.Random, ctx_chars: int) -> CalibrationExample:
    """Code-import recall with explicit "remember this" framing.

    v0.4.0 update: prompts now state the imported symbol in plain English
    BEFORE the code, then ask for it. This matches the recall-style
    convergence profile of the legal/medical corpora and lets a small
    base model (GPT-2) actually learn the task in 16-32 steps.
    """
    pairs = [
        ("utils.cache", "redis"),
        ("auth.jwt", "verify"),
        ("db.session", "session"),
        ("billing.stripe", "charge"),
        ("email.smtp", "send"),
        ("queue.tasks", "enqueue"),
    ]
    module, symbol = rng.choice(pairs)
    head = (
        f"Note: the imported symbol is {symbol}. "
        f"This module also pulls in logging and metrics. "
        f"Code follows.\n\n"
        f"from {module} import {symbol}\n"
    )
    body = _tile_to(_CODE_FILLER, max(0, ctx_chars - len(head) - 80))
    prompt = head + body + "\n# Q: imported symbol? A:"
    return CalibrationExample(
        prompt=prompt, target=f" {symbol}", category="code-import"
    )


def _code_class_method_recall(
    rng: random.Random, ctx_chars: int
) -> CalibrationExample:
    """Class-method recall with explicit recall framing."""
    class_name = rng.choice(["Worker", "Server", "Client", "Cache", "Queue"])
    method_name = rng.choice(["run", "stop", "start", "send", "load", "save"])
    head = (
        f"Note: the {class_name} class exposes a single public method "
        f"named {method_name}. Code follows.\n\n"
        f"class {class_name}:\n"
        f"    def {method_name}(self):\n"
        f"        pass\n"
    )
    body = _tile_to(_CODE_FILLER, max(0, ctx_chars - len(head) - 80))
    prompt = head + body + f"\n# Q: method name on {class_name}? A:"
    return CalibrationExample(
        prompt=prompt, target=f" {method_name}", category="code-method"
    )


def _code_constant_recall(rng: random.Random, ctx_chars: int) -> CalibrationExample:
    """Constant-value recall with prefix-stated value."""
    pairs = [
        ("TIMEOUT", "30"),
        ("RETRIES", "5"),
        ("PORT", "8080"),
        ("MAX", "100"),
        ("MIN", "1"),
        ("LIMIT", "10"),
    ]
    name, value = rng.choice(pairs)
    head = (
        f"Note: the configuration constant {name} is set to {value}. "
        f"Code follows.\n\n{name} = {value}\n"
    )
    body = _tile_to(_CODE_FILLER, max(0, ctx_chars - len(head) - 80))
    prompt = head + body + f"\n# Q: value of {name}? A:"
    return CalibrationExample(
        prompt=prompt, target=f" {value}", category="code-constant"
    )


# ---------------------------------------------------------------------------
# Helpers + public API
# ---------------------------------------------------------------------------


def _tile_to(seed_text: str, target_chars: int) -> str:
    if target_chars <= 0:
        return ""
    reps = target_chars // len(seed_text) + 1
    return (seed_text * reps)[:target_chars]


_LEGAL_BUILDERS: list[Callable[[random.Random, int], CalibrationExample]] = [
    _legal_party_recall,
    _legal_clause_recall,
    _legal_jurisdiction_recall,
]
_MEDICAL_BUILDERS: list[Callable[[random.Random, int], CalibrationExample]] = [
    _medical_medication_recall,
    _medical_condition_recall,
    _medical_allergy_recall,
]
_CODE_BUILDERS: list[Callable[[random.Random, int], CalibrationExample]] = [
    _code_import_recall,
    _code_class_method_recall,
    _code_constant_recall,
]


def make_legal_corpus(
    n: int = 64, ctx_chars: int = 800, seed: int = 0
) -> list[CalibrationExample]:
    """Generate a legal-domain calibration corpus.

    Mix of party recall, clause recall (notice periods), and governing-law
    questions. Realistic-enough boilerplate to teach the adapter to extract
    contract-relevant facts from long stretches of legal filler.
    """
    rng = random.Random(seed)
    return [rng.choice(_LEGAL_BUILDERS)(rng, ctx_chars) for _ in range(n)]


def make_medical_corpus(
    n: int = 64, ctx_chars: int = 800, seed: int = 0
) -> list[CalibrationExample]:
    """Generate a medical-domain calibration corpus.

    Mix of medication, past-medical-history, and allergy recall - the three
    facts most often buried inside long clinical notes that downstream
    decision support actually needs.
    """
    rng = random.Random(seed)
    return [rng.choice(_MEDICAL_BUILDERS)(rng, ctx_chars) for _ in range(n)]


def make_code_corpus(
    n: int = 64, ctx_chars: int = 800, seed: int = 0
) -> list[CalibrationExample]:
    """Generate a code-domain calibration corpus.

    Mix of import resolution, class-method recall, and constant lookup.
    Targets the failure mode where a code assistant 'forgets' a symbol
    defined earlier in the same file or imported from a non-obvious module.
    """
    rng = random.Random(seed)
    return [rng.choice(_CODE_BUILDERS)(rng, ctx_chars) for _ in range(n)]


def make_mixed_corpus(
    n: int = 96, ctx_chars: int = 800, seed: int = 0
) -> list[CalibrationExample]:
    """Equal mix of legal, medical, and code examples.

    Useful for evaluating SOFAR's *generalisation* across verticals on a
    single base model, or when the deployed product spans multiple domains.
    """
    rng = random.Random(seed)
    out: list[CalibrationExample] = []
    builders = _LEGAL_BUILDERS + _MEDICAL_BUILDERS + _CODE_BUILDERS
    for _ in range(n):
        out.append(rng.choice(builders)(rng, ctx_chars))
    return out
