"""
Level 2 — Overall AI-origin assessment.

Extends the work-placement continuous inferential score (Level 1,
:mod:`~src.genai_detection.integration_pipeline.fusion`) by integrating
three additional heterogeneous transparency-evidence streams:

* cryptographically validated C2PA provenance,
* Adobe TrustMark watermarks (only where a payload is explicitly
  registered as an AI-origin marker), and
* SHA-256 registry lookups (only where the matched record carries an
  AI-origin label).

The continuous inferential score ``P_I(AI)`` computed by ``fusion.py`` is
**preserved verbatim** — David's work-placement contribution. This layer
consumes it as one of four typed inputs and never re-derives it, retunes
its weights, or moves the ``theta_I = 0.16`` threshold. Any change to
those constants remains a fusion-formula change and requires David's
sign-off.

The output — :class:`AIOriginAssessment` — is what the pipeline uses to
gate the conditional deepfake stage (Level 3). It replaces the old
``fusion_result.is_ai`` gate, so structured evidence can now trigger
semantic assessment even when the continuous inferential score is below
0.16, and contradictory evidence can withhold assessment even when the
inferential score is above 0.16.

Design rules the module enforces
================================

1. **Fusion untouched.** ``fusion_result`` is consumed as-is. This module
   never rescales weights, retunes thresholds, or "combines" it with
   other evidence numerically. Levels 1 and 2 are compositional, not
   substitutive.
2. **Absence is inconclusive, not real.** No branch collapses a missing
   manifest / no watermark / no hash match / unavailable validator to
   "camera or human origin". A negative TrustMark result never
   contradicts AI origin; only positive camera/human-origin evidence
   does.
3. **UNTRUSTED_SIGNER is supporting-only.** A structurally valid but
   untrusted C2PA AI-origin claim cannot independently push
   :attr:`AIOriginStatus.AI_SUPPORTED`. It contributes to the rationale.
4. **Generic watermark detection is not AI-support.** Only payloads
   registered in :mod:`~src.genai_detection.watermark_module
   .ai_origin_registry` count as W+. Any other decoded payload — the
   robustness experiment payload ``ROBUST_EXP_2026`` included — is
   supporting context only.
5. **Hash EXACT_MATCH is not AI-support on its own.** The matched
   record's :class:`~src.genai_detection.hash_module.models.OriginLabel`
   decides. AI_GENERATED / AI_MODIFIED → H+. CAMERA_OR_HUMAN →
   contradiction. UNKNOWN → supporting note.
6. **Conflicts are surfaced, not silenced.** Any pair of {AI-positive
   component, camera/human-positive component} collapses to
   :attr:`AIOriginStatus.CONFLICTING_EVIDENCE`. The pipeline will
   withhold the deepfake stage on this state.

The module is intentionally pure — a caller assembles the four typed
inputs and receives one typed output. No I/O, no model loads, no
side-effects. This is what makes it trivially unit-testable across every
policy branch.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.genai_detection.hash_module import (
    HashLookupResult,
    HashLookupStatus,
    OriginLabel,
)
from src.genai_detection.metadata_module import (
    OriginClaim,
    ProvenanceResult,
    ProvenanceStatus,
)
from src.genai_detection.watermark_module import (
    AIOriginWatermarkRegistry,
    TrustMarkResult,
    TrustMarkStatus,
)

from .fusion import FusionResult


# ---------------------------------------------------------------------------
# Component-state vocabulary
# ---------------------------------------------------------------------------


class ComponentPolarity(str, Enum):
    """
    How one transparency component contributes to the overall AI-origin
    assessment.

    Kept small on purpose: only three polarities have any effect on the
    top-level decision. Everything else (unavailable, error, absent) maps
    to :attr:`INCONCLUSIVE`, which is silent at the decision layer but
    always shown in the rationale so an operator can see *why* no signal
    was received.
    """

    AI_POSITIVE = "ai_positive"
    """The component supplied a decisive AI-origin signal
    (``I+`` / ``C+`` / ``W+`` / ``H+``)."""

    CAMERA_OR_HUMAN_POSITIVE = "camera_or_human_positive"
    """The component supplied a decisive non-AI-origin signal
    (trusted camera-origin C2PA claim, camera-labelled hash match)."""

    SUPPORTING = "supporting"
    """The component supplied non-decisive context that appears in the
    rationale but never drives the top-level decision (untrusted C2PA
    claim, unmapped watermark payload, UNKNOWN hash match)."""

    INCONCLUSIVE = "inconclusive"
    """The component supplied nothing useful (absent, unavailable,
    unsupported, error). Always shown; never affects the decision."""


class AIOriginStatus(str, Enum):
    """
    Overall Level-2 AI-origin assessment.

    * :attr:`AI_SUPPORTED` — at least one AI-positive component and no
      camera/human-positive contradiction.
    * :attr:`CONFLICTING_EVIDENCE` — at least one AI-positive component
      AND at least one camera/human-positive component. The pipeline
      withholds the deepfake stage on this state.
    * :attr:`INCONCLUSIVE` — no AI-positive component.
    """

    AI_SUPPORTED = "ai_supported"
    INCONCLUSIVE = "inconclusive"
    CONFLICTING_EVIDENCE = "conflicting_evidence"


# ---------------------------------------------------------------------------
# Per-component evidence record
# ---------------------------------------------------------------------------


class ComponentEvidence(BaseModel):
    """
    Structured summary of one transparency component's contribution.

    One of these is produced per component (inferential, provenance,
    watermark, hash) even when the component was absent, unavailable or
    inconclusive — a stable shape is what makes the UI able to render a
    card per component unconditionally.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    """Short identifier: ``inferential`` | ``provenance`` | ``watermark``
    | ``hash``."""

    polarity: ComponentPolarity
    """See :class:`ComponentPolarity`."""

    label: str
    """One-word status token safe for compact UI display. Deliberately
    part of a small closed vocabulary so a card can colour it
    consistently. Example values: ``supporting`` | ``contradictory`` |
    ``inconclusive`` | ``not_detected`` | ``no_match`` | ``unavailable``.
    """

    detail: str
    """One-line human-readable rationale for this component's
    contribution. Suitable for direct display in the top rationale
    string."""


# ---------------------------------------------------------------------------
# Overall assessment
# ---------------------------------------------------------------------------


class AIOriginAssessment(BaseModel):
    """
    Level-2 overall AI-origin assessment.

    Produced by :func:`assess_ai_origin` from the four typed inputs.
    Consumed by ``app.py`` to gate the conditional deepfake stage and
    to render the UI's top summary + per-component cards.
    """

    model_config = ConfigDict(extra="forbid")

    status: AIOriginStatus
    """Top-level outcome — see :class:`AIOriginStatus`."""

    inferential_positive: bool
    """``I+`` — ``fusion_result.decision_score >= theta_I`` (the unrounded
    Level-1 score against the Level-1 threshold theta_v). Direct
    pass-through — this module never recomputes the score."""

    provenance_positive: bool
    """``C+`` — trusted, VALID C2PA claim asserting AI generation
    (``origin_claim in {AI_GENERATED, AI_MODIFIED}`` with
    ``signer_trusted=True``)."""

    watermark_positive: bool
    """``W+`` — detected TrustMark whose payload is registered in
    :mod:`~src.genai_detection.watermark_module.ai_origin_registry` as
    an AI-origin marker."""

    hash_positive: bool
    """``H+`` — SHA-256 EXACT_MATCH whose registered
    :class:`~src.genai_detection.hash_module.models.OriginLabel` is
    AI_GENERATED or AI_MODIFIED."""

    provenance_contradicts: bool
    """Trusted, VALID camera/human-origin C2PA claim."""

    hash_contradicts: bool
    """SHA-256 EXACT_MATCH whose registered origin label is
    CAMERA_OR_HUMAN."""

    ai_positive_components: list[str] = Field(default_factory=list)
    """Ordered list of component names that contributed ``AI_POSITIVE``
    polarity. Used by the rationale + UI."""

    contradictory_components: list[str] = Field(default_factory=list)
    """Ordered list of component names that contributed
    ``CAMERA_OR_HUMAN_POSITIVE`` polarity."""

    components: list[ComponentEvidence] = Field(default_factory=list)
    """Full per-component breakdown. Always four entries — one per
    component — regardless of polarity."""

    rationale: str = ""
    """Human-readable summary suitable for direct UI display."""

    trigger_basis: str | None = None
    """When ``status == AI_SUPPORTED``, the short trigger key that
    caused it (``inferential``, ``provenance``, ``watermark``, ``hash``,
    or a ``+``-joined combination). ``None`` for INCONCLUSIVE and
    CONFLICTING_EVIDENCE."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def assess_ai_origin(
    *,
    fusion_result: FusionResult,
    provenance: ProvenanceResult,
    watermark: TrustMarkResult,
    hash_lookup: HashLookupResult,
    ai_watermark_registry: AIOriginWatermarkRegistry,
    inferential_threshold: float,
) -> AIOriginAssessment:
    """
    Combine the four typed transparency inputs into an
    :class:`AIOriginAssessment`.

    Parameters
    ----------
    fusion_result:
        The Level-1 ``FusionResult`` produced by
        :class:`~src.genai_detection.integration_pipeline
        .fusion.WeightedAverageFusion`. Consumed as-is; never
        recomputed.
    provenance:
        The typed C2PA provenance result from
        :func:`~src.genai_detection.metadata_module
        .provenance_validation.validate_provenance`.
    watermark:
        The typed TrustMark detection result from
        :class:`~src.genai_detection.watermark_module.trustmark_detector
        .TrustMarkDetector`.
    hash_lookup:
        The typed SHA-256 registry lookup result from
        :class:`~src.genai_detection.hash_module.registry.HashRegistry`
        (or a startup-failure sentinel from :func:`load_registry`).
    ai_watermark_registry:
        The explicit POC mapping deciding which decoded TrustMark
        payloads count as AI-origin markers (W+). See
        :mod:`~src.genai_detection.watermark_module.ai_origin_registry`.
    inferential_threshold:
        The Level-1 ``theta_I`` threshold at or above which the unrounded
        ``fusion_result.decision_score`` counts as I+. Passed in
        explicitly so this module never hard-codes a threshold that
        legally belongs to fusion; ``config.WA_DECISION_THRESHOLD`` is
        the canonical value.

    Returns
    -------
    AIOriginAssessment
        The Level-2 typed output.
    """
    inferential = _evaluate_inferential(fusion_result, inferential_threshold)
    provenance_ev = _evaluate_provenance(provenance)
    watermark_ev = _evaluate_watermark(watermark, ai_watermark_registry)
    hash_ev = _evaluate_hash(hash_lookup)

    components = [inferential, provenance_ev, watermark_ev, hash_ev]

    ai_positive = [c.name for c in components if c.polarity == ComponentPolarity.AI_POSITIVE]
    contradictory = [
        c.name for c in components if c.polarity == ComponentPolarity.CAMERA_OR_HUMAN_POSITIVE
    ]

    if ai_positive and contradictory:
        status = AIOriginStatus.CONFLICTING_EVIDENCE
        trigger_basis = None
    elif ai_positive:
        status = AIOriginStatus.AI_SUPPORTED
        trigger_basis = "+".join(ai_positive)
    else:
        status = AIOriginStatus.INCONCLUSIVE
        trigger_basis = None

    rationale = _rationale_for(status, ai_positive, contradictory, components)

    return AIOriginAssessment(
        status=status,
        inferential_positive=(inferential.polarity == ComponentPolarity.AI_POSITIVE),
        provenance_positive=(provenance_ev.polarity == ComponentPolarity.AI_POSITIVE),
        watermark_positive=(watermark_ev.polarity == ComponentPolarity.AI_POSITIVE),
        hash_positive=(hash_ev.polarity == ComponentPolarity.AI_POSITIVE),
        provenance_contradicts=(
            provenance_ev.polarity == ComponentPolarity.CAMERA_OR_HUMAN_POSITIVE
        ),
        hash_contradicts=(hash_ev.polarity == ComponentPolarity.CAMERA_OR_HUMAN_POSITIVE),
        ai_positive_components=ai_positive,
        contradictory_components=contradictory,
        components=components,
        rationale=rationale,
        trigger_basis=trigger_basis,
    )


# ---------------------------------------------------------------------------
# Per-component evaluators — one function per transparency stream so the
# policy is obvious file-locally and every branch is trivially testable.
# ---------------------------------------------------------------------------


def _evaluate_inferential(fusion_result: FusionResult, threshold: float) -> ComponentEvidence:
    """
    Map the Level-1 continuous inferential score into a Level-2
    component. The score itself is preserved verbatim in the rationale;
    this function only decides whether it clears the ``I+`` threshold.
    """
    # Decide on the UNROUNDED score (same value Level 1 used for is_ai);
    # the rounded ai_probability is used only in the human-readable detail.
    score = float(fusion_result.decision_score)
    prob = float(fusion_result.ai_probability)
    if score >= threshold:
        return ComponentEvidence(
            name="inferential",
            polarity=ComponentPolarity.AI_POSITIVE,
            label="supporting",
            detail=(
                f"Composite AI-origin score {prob:.2%} at or above the "
                f"Level-1 threshold {threshold:.2%} (I+)."
            ),
        )
    return ComponentEvidence(
        name="inferential",
        polarity=ComponentPolarity.INCONCLUSIVE,
        label="inconclusive",
        detail=(
            f"Composite AI-origin score {prob:.2%} below the Level-1 "
            f"threshold {threshold:.2%}. Inconclusive from the inferential "
            f"stream alone; other components may still trigger AI support."
        ),
    )


def _evaluate_provenance(provenance: ProvenanceResult) -> ComponentEvidence:
    """
    Map a :class:`ProvenanceResult` into a Level-2 component.

    Only a VALID manifest whose signer is trusted contributes decisive
    polarity. UNTRUSTED_SIGNER is supporting-only; ABSENT / INVALID /
    UNAVAILABLE / ERROR are inconclusive and never interpreted as
    non-AI evidence.
    """
    status = provenance.status
    claim = provenance.origin_claim
    trusted = provenance.signer_trusted is True

    if status is ProvenanceStatus.VALID and trusted:
        if claim in (OriginClaim.AI_GENERATED, OriginClaim.AI_MODIFIED):
            return ComponentEvidence(
                name="provenance",
                polarity=ComponentPolarity.AI_POSITIVE,
                label="supporting",
                detail=(
                    "Trusted, valid C2PA manifest asserts AI "
                    f"{claim.value.replace('_', ' ')} origin (C+)."
                ),
            )
        if claim is OriginClaim.CAMERA_OR_HUMAN_ORIGIN:
            return ComponentEvidence(
                name="provenance",
                polarity=ComponentPolarity.CAMERA_OR_HUMAN_POSITIVE,
                label="contradictory",
                detail=(
                    "Trusted, valid C2PA manifest asserts "
                    "camera / human origin (contradicts AI support)."
                ),
            )
        if claim is OriginClaim.CONFLICTING:
            return ComponentEvidence(
                name="provenance",
                polarity=ComponentPolarity.SUPPORTING,
                label="inconclusive",
                detail=(
                    "Trusted C2PA manifest carries conflicting origin "
                    "assertions — no single interpretation available."
                ),
            )
        return ComponentEvidence(
            name="provenance",
            polarity=ComponentPolarity.SUPPORTING,
            label="inconclusive",
            detail=(
                "Trusted C2PA manifest present but carries no digital-source-"
                "type assertion that identifies origin."
            ),
        )

    if status is ProvenanceStatus.UNTRUSTED_SIGNER:
        if claim in (OriginClaim.AI_GENERATED, OriginClaim.AI_MODIFIED):
            return ComponentEvidence(
                name="provenance",
                polarity=ComponentPolarity.SUPPORTING,
                label="supporting",
                detail=(
                    "C2PA manifest asserts AI "
                    f"{claim.value.replace('_', ' ')} origin, but the signer is "
                    "not in the configured trust list — supporting context only, "
                    "not decisive."
                ),
            )
        if claim is OriginClaim.CAMERA_OR_HUMAN_ORIGIN:
            return ComponentEvidence(
                name="provenance",
                polarity=ComponentPolarity.SUPPORTING,
                label="supporting",
                detail=(
                    "C2PA manifest asserts camera / human origin, but the signer "
                    "is not trusted — supporting context only."
                ),
            )
        return ComponentEvidence(
            name="provenance",
            polarity=ComponentPolarity.SUPPORTING,
            label="supporting",
            detail=(
                "C2PA manifest present but signer is not trusted and the manifest "
                "carries no origin assertion we can interpret."
            ),
        )

    if status is ProvenanceStatus.ABSENT:
        return ComponentEvidence(
            name="provenance",
            polarity=ComponentPolarity.INCONCLUSIVE,
            label="not_detected",
            detail=(
                "No C2PA manifest was found in the file — inconclusive, "
                "not proof of camera / human origin."
            ),
        )
    if status is ProvenanceStatus.INVALID_OR_TAMPERED:
        return ComponentEvidence(
            name="provenance",
            polarity=ComponentPolarity.INCONCLUSIVE,
            label="inconclusive",
            detail=(
                "A C2PA manifest was present but failed cryptographic "
                "validation — no origin interpretation possible."
            ),
        )
    if status is ProvenanceStatus.UNSUPPORTED_FORMAT:
        return ComponentEvidence(
            name="provenance",
            polarity=ComponentPolarity.INCONCLUSIVE,
            label="unavailable",
            detail=(
                "C2PA validator cannot parse this file format — no "
                "assertion could be made."
            ),
        )
    if status is ProvenanceStatus.VALIDATOR_UNAVAILABLE:
        return ComponentEvidence(
            name="provenance",
            polarity=ComponentPolarity.INCONCLUSIVE,
            label="unavailable",
            detail=(
                "C2PA validator library is unavailable — no assertion "
                "about provenance could be made."
            ),
        )
    return ComponentEvidence(
        name="provenance",
        polarity=ComponentPolarity.INCONCLUSIVE,
        label="unavailable",
        detail="C2PA validator raised an unexpected error — no assertion possible.",
    )


def _evaluate_watermark(
    watermark: TrustMarkResult,
    ai_watermark_registry: AIOriginWatermarkRegistry,
) -> ComponentEvidence:
    """
    Map a :class:`TrustMarkResult` into a Level-2 component.

    A TrustMark DETECTED result alone does NOT imply AI origin — see
    the module docstring. It is only W+ when its payload is registered
    in the AI-origin watermark registry.
    """
    status = watermark.status

    if status is TrustMarkStatus.DETECTED:
        payload = watermark.payload
        registered = ai_watermark_registry.lookup(payload)
        if registered is not None:
            return ComponentEvidence(
                name="watermark",
                polarity=ComponentPolarity.AI_POSITIVE,
                label="supporting",
                detail=(
                    f"TrustMark payload registered as an AI-origin marker "
                    f"({registered.description or registered.payload}) (W+)."
                ),
            )
        return ComponentEvidence(
            name="watermark",
            polarity=ComponentPolarity.SUPPORTING,
            label="supporting",
            detail=(
                "TrustMark watermark detected but its payload is not registered "
                "as an AI-origin marker in the proof-of-concept mapping — "
                "supporting context only; does NOT imply AI generation."
            ),
        )

    if status is TrustMarkStatus.NOT_DETECTED:
        return ComponentEvidence(
            name="watermark",
            polarity=ComponentPolarity.INCONCLUSIVE,
            label="not_detected",
            detail=(
                "No supported TrustMark watermark was decoded — inconclusive, "
                "not proof the image is unwatermarked or real."
            ),
        )
    if status is TrustMarkStatus.UNSUPPORTED:
        return ComponentEvidence(
            name="watermark",
            polarity=ComponentPolarity.INCONCLUSIVE,
            label="unavailable",
            detail="TrustMark variant / input unsupported by this detector.",
        )
    if status is TrustMarkStatus.DETECTOR_UNAVAILABLE:
        return ComponentEvidence(
            name="watermark",
            polarity=ComponentPolarity.INCONCLUSIVE,
            label="unavailable",
            detail="TrustMark detector unavailable — no watermark assertion possible.",
        )
    return ComponentEvidence(
        name="watermark",
        polarity=ComponentPolarity.INCONCLUSIVE,
        label="unavailable",
        detail="TrustMark detector raised an unexpected error — no assertion possible.",
    )


def _evaluate_hash(hash_lookup: HashLookupResult) -> ComponentEvidence:
    """
    Map a :class:`HashLookupResult` into a Level-2 component.

    Only EXACT_MATCH is decisive, and only via the matched record's
    origin_label. NO_MATCH, REGISTRY_UNAVAILABLE, INVALID_REGISTRY,
    ERROR are all inconclusive — never interpreted as non-AI evidence.
    """
    status = hash_lookup.status

    if status is HashLookupStatus.EXACT_MATCH and hash_lookup.match is not None:
        label = hash_lookup.match.origin_label
        if label in (OriginLabel.AI_GENERATED, OriginLabel.AI_MODIFIED):
            return ComponentEvidence(
                name="hash",
                polarity=ComponentPolarity.AI_POSITIVE,
                label="supporting",
                detail=(
                    "Exact SHA-256 match against a registered "
                    f"{label.value.replace('_', ' ')} record (H+)."
                ),
            )
        if label is OriginLabel.CAMERA_OR_HUMAN:
            return ComponentEvidence(
                name="hash",
                polarity=ComponentPolarity.CAMERA_OR_HUMAN_POSITIVE,
                label="contradictory",
                detail=(
                    "Exact SHA-256 match against a registered "
                    "camera / human record (contradicts AI support)."
                ),
            )
        return ComponentEvidence(
            name="hash",
            polarity=ComponentPolarity.SUPPORTING,
            label="supporting",
            detail=(
                "Exact SHA-256 match against a registered record whose origin "
                "is not established (unknown) — supporting context only."
            ),
        )

    if status is HashLookupStatus.NO_MATCH:
        return ComponentEvidence(
            name="hash",
            polarity=ComponentPolarity.INCONCLUSIVE,
            label="no_match",
            detail=(
                "No exact byte-for-byte match in the registry — inconclusive; "
                "any recompression or metadata edit changes the digest."
            ),
        )
    if status is HashLookupStatus.REGISTRY_UNAVAILABLE:
        return ComponentEvidence(
            name="hash",
            polarity=ComponentPolarity.INCONCLUSIVE,
            label="unavailable",
            detail=(
                "Hash registry unavailable — no exact-match check was performed. "
                "This is NOT the same as no match."
            ),
        )
    if status is HashLookupStatus.INVALID_REGISTRY:
        return ComponentEvidence(
            name="hash",
            polarity=ComponentPolarity.INCONCLUSIVE,
            label="unavailable",
            detail="Hash registry file present but failed schema validation.",
        )
    return ComponentEvidence(
        name="hash",
        polarity=ComponentPolarity.INCONCLUSIVE,
        label="unavailable",
        detail="Hash registry raised an unexpected error — no assertion possible.",
    )


# ---------------------------------------------------------------------------
# Rationale composition
# ---------------------------------------------------------------------------


def _rationale_for(
    status: AIOriginStatus,
    ai_positive: list[str],
    contradictory: list[str],
    components: list[ComponentEvidence],
) -> str:
    """
    Compose a short, human-readable rationale suitable for the top of
    the UI summary. Every component is mentioned once, in the fixed
    order (inferential → provenance → watermark → hash) so viewers can
    scan the same layout every time.
    """
    if status is AIOriginStatus.AI_SUPPORTED:
        head = f"AI origin supported by: {', '.join(ai_positive)}."
    elif status is AIOriginStatus.CONFLICTING_EVIDENCE:
        head = (
            f"AI-supporting evidence ({', '.join(ai_positive)}) contradicted by "
            f"non-AI evidence ({', '.join(contradictory)})."
        )
    else:
        head = "No component supplied a decisive AI-origin signal."

    body = " ".join(c.detail for c in components)
    return f"{head} {body}"


__all__ = [
    "ComponentPolarity",
    "AIOriginStatus",
    "ComponentEvidence",
    "AIOriginAssessment",
    "assess_ai_origin",
]
