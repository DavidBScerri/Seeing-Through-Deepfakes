"""
Unit tests for the Level-2 evidence-integration layer.

The point of these tests is to pin every policy branch of
:func:`assess_ai_origin` — the wrong answer here silently reshapes the
overall AI-origin verdict and gates the deepfake stage on/off, so this
suite treats every rule from the module's docstring as a test case.

Fusion, watermark and hash results are constructed by hand rather than
by running the real detectors: the module is deliberately pure, and
constructing inputs directly is what lets us cover the CONFLICTING_EVIDENCE
matrix without embedding real crypto assets.
"""

from __future__ import annotations

import pytest

from src.genai_detection.hash_module import (
    HashLookupResult,
    HashLookupStatus,
    HashRecord,
    OriginLabel,
    SCHEME_NAME as HASH_SCHEME_NAME,
    SCOPE_STATEMENT as HASH_SCOPE,
)
from src.genai_detection.integration_pipeline.evidence_integration import (
    AIOriginAssessment,
    AIOriginStatus,
    ComponentPolarity,
    assess_ai_origin,
)
from src.genai_detection.integration_pipeline.fusion import FusionResult
from src.genai_detection.metadata_module import (
    OriginClaim,
    ProvenanceResult,
    ProvenanceStatus,
)
from src.genai_detection.watermark_module import (
    AIOriginPayload,
    AIOriginWatermarkRegistry,
    SCHEME_NAME as WM_SCHEME,
    SCOPE_STATEMENT as WM_SCOPE,
    SUPPORTED_VARIANTS as WM_VARIANTS,
    TrustMarkResult,
    TrustMarkStatus,
)


THETA_I = 0.16  # canonical Level-1 threshold (David, 2026-09-06)


# ---------------------------------------------------------------------------
# Test fixtures — small builders for the four typed inputs
# ---------------------------------------------------------------------------


def _fusion(p: float) -> FusionResult:
    return FusionResult(
        ai_probability=p,
        is_ai=p >= THETA_I,
        formula_name="Weighted Average",
        explanation={},
    )


def _prov(
    *,
    status: ProvenanceStatus = ProvenanceStatus.ABSENT,
    origin: OriginClaim = OriginClaim.UNSPECIFIED,
    trusted: bool | None = None,
) -> ProvenanceResult:
    return ProvenanceResult(
        status=status,
        manifest_found=(status is not ProvenanceStatus.ABSENT
                        and status is not ProvenanceStatus.VALIDATOR_UNAVAILABLE),
        validation_passed=(True if status is ProvenanceStatus.VALID else
                           False if status is ProvenanceStatus.INVALID_OR_TAMPERED else
                           None),
        signer_trusted=trusted,
        origin_claim=origin,
        has_ai_generation_assertion=(origin in (OriginClaim.AI_GENERATED,)),
        has_ai_manipulation_assertion=(origin is OriginClaim.AI_MODIFIED),
    )


def _wm(
    *,
    status: TrustMarkStatus = TrustMarkStatus.NOT_DETECTED,
    payload: str | None = None,
) -> TrustMarkResult:
    return TrustMarkResult(
        scheme=WM_SCHEME,
        supported_variants=list(WM_VARIANTS),
        variant_used="Q",
        status=status,
        detected=(status is TrustMarkStatus.DETECTED),
        schema_version=0 if status is TrustMarkStatus.DETECTED else None,
        payload=payload,
        rationale="",
        error_details=None,
        processing_time_seconds=0.0,
        scope_statement=WM_SCOPE,
    )


def _hash(
    *,
    status: HashLookupStatus = HashLookupStatus.NO_MATCH,
    label: OriginLabel | None = None,
) -> HashLookupResult:
    match = None
    if status is HashLookupStatus.EXACT_MATCH:
        assert label is not None, "EXACT_MATCH fixture needs an origin label"
        match = HashRecord(sha256="a" * 64, origin_label=label)
    return HashLookupResult(
        scheme=HASH_SCHEME_NAME,
        sha256="a" * 64,
        status=status,
        match=match,
        registry_available=(status not in (HashLookupStatus.REGISTRY_UNAVAILABLE,
                                            HashLookupStatus.INVALID_REGISTRY)),
        registry_path=None,
        registry_entry_count=1 if match else None,
        rationale="",
        error_details=None,
        scope_statement=HASH_SCOPE,
    )


def _registry(payloads: list[str] | None = None) -> AIOriginWatermarkRegistry:
    """
    Build a fresh in-memory AI-origin watermark registry with the given
    payloads all mapped to `ai_generated`. Empty registry by default —
    tests that need `THESIS_AI_ORIGIN_2026` to be registered ask for it
    explicitly.
    """
    entries = payloads or []
    return AIOriginWatermarkRegistry(
        scheme=WM_SCHEME,
        payloads={
            p: AIOriginPayload(payload=p, origin_label="ai_generated", description=p)
            for p in entries
        },
        source_path=None,
        load_error=None,
        notes=(),
    )


def _assess(
    *,
    fusion: FusionResult | None = None,
    provenance: ProvenanceResult | None = None,
    watermark: TrustMarkResult | None = None,
    hash_lookup: HashLookupResult | None = None,
    ai_registry: AIOriginWatermarkRegistry | None = None,
) -> AIOriginAssessment:
    return assess_ai_origin(
        fusion_result=fusion or _fusion(0.05),
        provenance=provenance or _prov(),
        watermark=watermark or _wm(),
        hash_lookup=hash_lookup or _hash(),
        ai_watermark_registry=ai_registry or _registry(),
        inferential_threshold=THETA_I,
    )


# ---------------------------------------------------------------------------
# INCONCLUSIVE baseline
# ---------------------------------------------------------------------------


class TestInconclusiveBaseline:
    def test_all_absent_evidence_is_inconclusive(self):
        """No evidence anywhere → INCONCLUSIVE, no trigger basis."""
        r = _assess()
        assert r.status is AIOriginStatus.INCONCLUSIVE
        assert r.trigger_basis is None
        assert not r.inferential_positive
        assert not r.provenance_positive
        assert not r.watermark_positive
        assert not r.hash_positive
        assert r.ai_positive_components == []
        assert r.contradictory_components == []

    def test_absence_never_becomes_camera_positive(self):
        """No watermark decoded, no manifest, no hash match — none of
        those absences may be reported as non-AI evidence."""
        r = _assess()
        assert not r.provenance_contradicts
        assert not r.hash_contradicts
        assert all(
            c.polarity is not ComponentPolarity.CAMERA_OR_HUMAN_POSITIVE
            for c in r.components
        )

    def test_all_four_components_always_present(self):
        """Even when everything is absent, the assessment carries one
        component entry per stream — the UI depends on this."""
        r = _assess()
        names = [c.name for c in r.components]
        assert names == ["inferential", "provenance", "watermark", "hash"]


# ---------------------------------------------------------------------------
# I+  — inferential-only AI support
# ---------------------------------------------------------------------------


class TestInferentialGate:
    def test_score_at_threshold_is_ai_positive(self):
        """P_I(AI) == theta_I clears the I+ gate (>= comparison)."""
        r = _assess(fusion=_fusion(0.16))
        assert r.inferential_positive is True
        assert r.status is AIOriginStatus.AI_SUPPORTED
        assert r.trigger_basis == "inferential"

    def test_score_just_below_threshold_is_inconclusive(self):
        r = _assess(fusion=_fusion(0.1599))
        assert r.inferential_positive is False
        assert r.status is AIOriginStatus.INCONCLUSIVE

    def test_score_well_above_threshold_is_ai_supported(self):
        r = _assess(fusion=_fusion(0.72))
        assert r.status is AIOriginStatus.AI_SUPPORTED
        assert r.ai_positive_components == ["inferential"]


# ---------------------------------------------------------------------------
# C+ — trusted C2PA provenance
# ---------------------------------------------------------------------------


class TestProvenance:
    def test_valid_trusted_ai_generated_is_c_plus(self):
        r = _assess(provenance=_prov(
            status=ProvenanceStatus.VALID,
            origin=OriginClaim.AI_GENERATED,
            trusted=True,
        ))
        assert r.provenance_positive is True
        assert r.status is AIOriginStatus.AI_SUPPORTED
        assert r.trigger_basis == "provenance"

    def test_valid_trusted_ai_modified_is_c_plus(self):
        r = _assess(provenance=_prov(
            status=ProvenanceStatus.VALID,
            origin=OriginClaim.AI_MODIFIED,
            trusted=True,
        ))
        assert r.provenance_positive is True
        assert r.status is AIOriginStatus.AI_SUPPORTED

    def test_valid_trusted_camera_is_contradictory(self):
        r = _assess(provenance=_prov(
            status=ProvenanceStatus.VALID,
            origin=OriginClaim.CAMERA_OR_HUMAN_ORIGIN,
            trusted=True,
        ))
        assert r.provenance_contradicts is True
        # No AI positive elsewhere ⇒ INCONCLUSIVE not CONFLICTING
        assert r.status is AIOriginStatus.INCONCLUSIVE

    def test_untrusted_signer_ai_claim_is_supporting_only(self):
        """UNTRUSTED_SIGNER + AI_GENERATED must NOT independently force
        AI_SUPPORTED — only supporting note."""
        r = _assess(provenance=_prov(
            status=ProvenanceStatus.UNTRUSTED_SIGNER,
            origin=OriginClaim.AI_GENERATED,
            trusted=False,
        ))
        assert r.provenance_positive is False
        assert r.status is AIOriginStatus.INCONCLUSIVE

    @pytest.mark.parametrize("status", [
        ProvenanceStatus.ABSENT,
        ProvenanceStatus.INVALID_OR_TAMPERED,
        ProvenanceStatus.UNSUPPORTED_FORMAT,
        ProvenanceStatus.VALIDATOR_UNAVAILABLE,
        ProvenanceStatus.ERROR,
    ])
    def test_absent_or_broken_provenance_is_never_contradictory(self, status):
        """None of these states may be interpreted as non-AI evidence."""
        r = _assess(provenance=_prov(status=status))
        assert r.provenance_positive is False
        assert r.provenance_contradicts is False

    def test_valid_trusted_no_claim_is_supporting(self):
        r = _assess(provenance=_prov(
            status=ProvenanceStatus.VALID,
            origin=OriginClaim.UNSPECIFIED,
            trusted=True,
        ))
        assert r.provenance_positive is False
        assert r.provenance_contradicts is False


# ---------------------------------------------------------------------------
# W+ — watermark payload mapping
# ---------------------------------------------------------------------------


class TestWatermark:
    def test_registered_payload_is_w_plus(self):
        r = _assess(
            watermark=_wm(status=TrustMarkStatus.DETECTED, payload="THESIS_AI_ORIGIN_2026"),
            ai_registry=_registry(["THESIS_AI_ORIGIN_2026"]),
        )
        assert r.watermark_positive is True
        assert r.status is AIOriginStatus.AI_SUPPORTED
        assert r.trigger_basis == "watermark"

    def test_unregistered_payload_is_supporting_only(self):
        """A generic decoded payload is NEVER an AI-origin claim."""
        r = _assess(
            watermark=_wm(status=TrustMarkStatus.DETECTED, payload="ROBUST_EXP_2026"),
            ai_registry=_registry([]),   # empty
        )
        assert r.watermark_positive is False
        assert r.status is AIOriginStatus.INCONCLUSIVE

    def test_robust_exp_2026_is_not_ai_origin_by_default(self):
        """Explicit regression: the robustness payload must NOT map to
        AI-origin under the shipped registry."""
        r = _assess(
            watermark=_wm(status=TrustMarkStatus.DETECTED, payload="ROBUST_EXP_2026"),
            ai_registry=_registry(["THESIS_AI_ORIGIN_2026"]),
        )
        assert r.watermark_positive is False

    @pytest.mark.parametrize("status", [
        TrustMarkStatus.NOT_DETECTED,
        TrustMarkStatus.UNSUPPORTED,
        TrustMarkStatus.DETECTOR_UNAVAILABLE,
        TrustMarkStatus.ERROR,
    ])
    def test_non_detection_states_never_positive(self, status):
        r = _assess(watermark=_wm(status=status))
        assert r.watermark_positive is False


# ---------------------------------------------------------------------------
# H+ — hash registry lookup
# ---------------------------------------------------------------------------


class TestHash:
    def test_ai_labelled_exact_match_is_h_plus(self):
        r = _assess(hash_lookup=_hash(
            status=HashLookupStatus.EXACT_MATCH,
            label=OriginLabel.AI_GENERATED,
        ))
        assert r.hash_positive is True
        assert r.status is AIOriginStatus.AI_SUPPORTED
        assert r.trigger_basis == "hash"

    def test_ai_modified_exact_match_is_h_plus(self):
        r = _assess(hash_lookup=_hash(
            status=HashLookupStatus.EXACT_MATCH,
            label=OriginLabel.AI_MODIFIED,
        ))
        assert r.hash_positive is True

    def test_camera_labelled_exact_match_is_contradictory(self):
        r = _assess(hash_lookup=_hash(
            status=HashLookupStatus.EXACT_MATCH,
            label=OriginLabel.CAMERA_OR_HUMAN,
        ))
        assert r.hash_contradicts is True

    def test_unknown_labelled_exact_match_is_supporting_only(self):
        r = _assess(hash_lookup=_hash(
            status=HashLookupStatus.EXACT_MATCH,
            label=OriginLabel.UNKNOWN,
        ))
        assert r.hash_positive is False
        assert r.hash_contradicts is False

    @pytest.mark.parametrize("status", [
        HashLookupStatus.NO_MATCH,
        HashLookupStatus.REGISTRY_UNAVAILABLE,
        HashLookupStatus.INVALID_REGISTRY,
        HashLookupStatus.ERROR,
    ])
    def test_non_match_states_never_positive_or_contradictory(self, status):
        r = _assess(hash_lookup=_hash(status=status))
        assert r.hash_positive is False
        assert r.hash_contradicts is False


# ---------------------------------------------------------------------------
# CONFLICTING_EVIDENCE  — AI-positive + camera/human-positive
# ---------------------------------------------------------------------------


class TestConflict:
    def test_inferential_positive_plus_camera_c2pa_is_conflict(self):
        r = _assess(
            fusion=_fusion(0.72),
            provenance=_prov(
                status=ProvenanceStatus.VALID,
                origin=OriginClaim.CAMERA_OR_HUMAN_ORIGIN,
                trusted=True,
            ),
        )
        assert r.status is AIOriginStatus.CONFLICTING_EVIDENCE
        assert "inferential" in r.ai_positive_components
        assert "provenance" in r.contradictory_components
        assert r.trigger_basis is None

    def test_inferential_positive_plus_camera_hash_is_conflict(self):
        r = _assess(
            fusion=_fusion(0.99),
            hash_lookup=_hash(
                status=HashLookupStatus.EXACT_MATCH,
                label=OriginLabel.CAMERA_OR_HUMAN,
            ),
        )
        assert r.status is AIOriginStatus.CONFLICTING_EVIDENCE

    def test_watermark_positive_plus_camera_c2pa_is_conflict(self):
        r = _assess(
            watermark=_wm(status=TrustMarkStatus.DETECTED, payload="THESIS_AI_ORIGIN_2026"),
            ai_registry=_registry(["THESIS_AI_ORIGIN_2026"]),
            provenance=_prov(
                status=ProvenanceStatus.VALID,
                origin=OriginClaim.CAMERA_OR_HUMAN_ORIGIN,
                trusted=True,
            ),
        )
        assert r.status is AIOriginStatus.CONFLICTING_EVIDENCE

    def test_ai_hash_plus_camera_hash_would_be_conflict_but_two_hashes_impossible(self):
        """A single hash lookup can't be both AI and camera at once — but
        cross-mechanism conflicts (hash AI + provenance camera) are the
        real scenario. Included here for symmetry."""
        r = _assess(
            hash_lookup=_hash(status=HashLookupStatus.EXACT_MATCH, label=OriginLabel.AI_GENERATED),
            provenance=_prov(
                status=ProvenanceStatus.VALID,
                origin=OriginClaim.CAMERA_OR_HUMAN_ORIGIN,
                trusted=True,
            ),
        )
        assert r.status is AIOriginStatus.CONFLICTING_EVIDENCE
        assert "hash" in r.ai_positive_components
        assert "provenance" in r.contradictory_components


# ---------------------------------------------------------------------------
# Concordant multi-mechanism AI support
# ---------------------------------------------------------------------------


class TestConcordance:
    def test_inferential_plus_watermark_ai_support(self):
        r = _assess(
            fusion=_fusion(0.72),
            watermark=_wm(status=TrustMarkStatus.DETECTED, payload="THESIS_AI_ORIGIN_2026"),
            ai_registry=_registry(["THESIS_AI_ORIGIN_2026"]),
        )
        assert r.status is AIOriginStatus.AI_SUPPORTED
        assert r.trigger_basis == "inferential+watermark"

    def test_all_four_mechanisms_concordant_ai(self):
        r = _assess(
            fusion=_fusion(0.99),
            provenance=_prov(status=ProvenanceStatus.VALID,
                             origin=OriginClaim.AI_GENERATED, trusted=True),
            watermark=_wm(status=TrustMarkStatus.DETECTED,
                          payload="THESIS_AI_ORIGIN_2026"),
            ai_registry=_registry(["THESIS_AI_ORIGIN_2026"]),
            hash_lookup=_hash(status=HashLookupStatus.EXACT_MATCH,
                              label=OriginLabel.AI_GENERATED),
        )
        assert r.status is AIOriginStatus.AI_SUPPORTED
        assert r.ai_positive_components == ["inferential", "provenance", "watermark", "hash"]


# ---------------------------------------------------------------------------
# Rationale sanity
# ---------------------------------------------------------------------------


def test_rationale_mentions_every_component():
    """The rationale is the top-of-UI explanation; every component's
    one-line detail must survive into it so the top summary is
    self-contained."""
    r = _assess(fusion=_fusion(0.72))
    for c in r.components:
        assert c.detail in r.rationale


def test_rationale_head_matches_status():
    ai = _assess(fusion=_fusion(0.72))
    assert ai.rationale.startswith("AI origin supported by:")

    conflict = _assess(
        fusion=_fusion(0.72),
        provenance=_prov(status=ProvenanceStatus.VALID,
                         origin=OriginClaim.CAMERA_OR_HUMAN_ORIGIN, trusted=True),
    )
    assert conflict.rationale.startswith("AI-supporting evidence")

    inc = _assess()
    assert inc.rationale.startswith("No component supplied")
