"""
Tests for the decision-fusion engine
(src/genai_detection/integration_pipeline/fusion.py).

The WeightedAverageFusion expectations are taken from the work placement
report, Annex II (4): w_m=0.3, w_v=0.7, a_m=0.70, a_v=0.84. If these tests
break, the thesis formula changed — that requires David's sign-off, not a
test update.
"""

import pytest

from src.genai_detection.integration_pipeline.fusion import (
    VisualInferentialFusion,
    WeightedAverageFusion,
    ConservativeThresholdFusion,
    BayesianFusion,
    extract_visual_ai_probability,
    get_fusion_strategy,
)

REPORT_KWARGS = dict(w_meta=0.3, w_visual=0.7, meta_accuracy=0.70, visual_accuracy=0.84)


class TestWeightedAverageFusion:
    @pytest.mark.parametrize(
        "meta_prob, visual_prob, expected_fused",
        [
            # Rows from report Annex II (4)
            (0.99, 0.8264, 0.8695),  # ai+metadata-place-face
            (0.50, 0.8264, 0.7405),  # ai-metadata-place-face
            (0.99, 0.0625, 0.3066),  # deepfake+metadata+place-face
            (0.53, 0.0625, 0.1855),  # deepfake-metadata+place-face
            (0.50, 0.2168, 0.2913),  # real-metadata+place-face
            (0.35, 0.1147, 0.1766),  # real+metadata-place-face
        ],
    )
    def test_matches_report_annex_values(self, meta_prob, visual_prob, expected_fused):
        strategy = WeightedAverageFusion(**REPORT_KWARGS)
        result = strategy.fuse(metadata_ai_prob=meta_prob, visual_ai_prob=visual_prob)
        assert result.ai_probability == pytest.approx(expected_fused, abs=1e-4)

    def test_crop_max_rule_takes_stronger_face_signal(self):
        strategy = WeightedAverageFusion(**REPORT_KWARGS)
        without_crop = strategy.fuse(metadata_ai_prob=0.5, visual_ai_prob=0.2)
        with_crop = strategy.fuse(metadata_ai_prob=0.5, visual_ai_prob=0.2, cropped_visual_ai_prob=0.9)
        assert with_crop.explanation["visual_ai_prob_effective"] == 0.9
        assert with_crop.ai_probability > without_crop.ai_probability

    def test_crop_max_rule_ignores_weaker_crop(self):
        strategy = WeightedAverageFusion(**REPORT_KWARGS)
        result = strategy.fuse(metadata_ai_prob=0.5, visual_ai_prob=0.8, cropped_visual_ai_prob=0.3)
        assert result.explanation["visual_ai_prob_effective"] == 0.8

    def test_zero_weights_edge_case(self):
        strategy = WeightedAverageFusion(w_meta=0.0, w_visual=0.0)
        result = strategy.fuse(metadata_ai_prob=0.99, visual_ai_prob=0.99)
        assert result.ai_probability == 0.0
        assert result.is_ai is False

    def test_decision_threshold_boundary(self):
        strategy = WeightedAverageFusion(**REPORT_KWARGS, decision_threshold=0.5)
        # Equal inputs of p fuse to exactly p regardless of weights
        assert strategy.fuse(metadata_ai_prob=0.5, visual_ai_prob=0.5).is_ai is True
        assert strategy.fuse(metadata_ai_prob=0.49, visual_ai_prob=0.49).is_ai is False

    def test_explanation_exposes_reasoning(self):
        result = WeightedAverageFusion(**REPORT_KWARGS).fuse(metadata_ai_prob=0.9, visual_ai_prob=0.1)
        for key in ("w_meta_effective", "w_visual_effective", "metadata_ai_prob", "combined_score", "decision_threshold"):
            assert key in result.explanation


class TestConservativeThresholdFusion:
    def test_and_gate_requires_both(self):
        strategy = ConservativeThresholdFusion(meta_threshold=0.70, visual_threshold=0.65)
        assert strategy.fuse(metadata_ai_prob=0.9, visual_ai_prob=0.9).is_ai is True
        assert strategy.fuse(metadata_ai_prob=0.9, visual_ai_prob=0.1).is_ai is False
        assert strategy.fuse(metadata_ai_prob=0.1, visual_ai_prob=0.9).is_ai is False

    def test_disagreement_halves_min_score(self):
        strategy = ConservativeThresholdFusion()
        result = strategy.fuse(metadata_ai_prob=0.9, visual_ai_prob=0.2)
        assert result.ai_probability == pytest.approx(0.1)


class TestBayesianFusion:
    def test_agreeing_high_evidence_amplifies(self):
        result = BayesianFusion(prior=0.5).fuse(metadata_ai_prob=0.8, visual_ai_prob=0.8)
        # 0.64 / (0.64 + 0.04)
        assert result.ai_probability == pytest.approx(0.9412, abs=1e-4)
        assert result.is_ai is True

    def test_neutral_evidence_returns_prior(self):
        result = BayesianFusion(prior=0.5).fuse(metadata_ai_prob=0.5, visual_ai_prob=0.5)
        assert result.ai_probability == pytest.approx(0.5)

    def test_extreme_probabilities_do_not_crash(self):
        result = BayesianFusion().fuse(metadata_ai_prob=1.0, visual_ai_prob=0.0)
        assert 0.0 <= result.ai_probability <= 1.0


class TestExtractVisualAiProbability:
    def test_direct_ai_generated_score(self):
        assert extract_visual_ai_probability({"all_scores": {"AI-generated": 0.83}}) == pytest.approx(0.83)

    def test_fallback_ai_prediction_uses_confidence(self):
        result = {"all_scores": {"FAKE": 0.9, "REAL": 0.1}, "prediction": "AI Generated", "confidence": 0.9}
        assert extract_visual_ai_probability(result) == pytest.approx(0.9)

    def test_fallback_real_prediction_inverts_confidence(self):
        result = {"all_scores": {"FAKE": 0.2, "REAL": 0.8}, "prediction": "Real", "confidence": 0.8}
        assert extract_visual_ai_probability(result) == pytest.approx(0.2)


class TestGetFusionStrategy:
    def test_factory_returns_each_strategy(self):
        assert isinstance(
            get_fusion_strategy("visual_inferential", decision_threshold=0.5),
            VisualInferentialFusion,
        )
        assert isinstance(get_fusion_strategy("weighted_average"), WeightedAverageFusion)
        assert isinstance(get_fusion_strategy("conservative_threshold"), ConservativeThresholdFusion)
        assert isinstance(get_fusion_strategy("bayesian"), BayesianFusion)

    def test_factory_rejects_unknown_name(self):
        with pytest.raises(ValueError):
            get_fusion_strategy("majority_vote")


# ---------------------------------------------------------------------------
# MSc-canonical strategy: face-aware visual-only inferential score
# (David, 2026-09-20). Metadata must be strictly no-op — the corrective pass
# was motivated precisely by the neutral-metadata leak in WeightedAverageFusion.
# ---------------------------------------------------------------------------


class TestVisualInferentialFusion:
    THRESHOLD = 0.5  # arbitrary test threshold — decoupled from config.py

    @pytest.mark.parametrize("meta_prob", [0.01, 0.50, 0.99])
    def test_metadata_has_zero_effect_on_score(self, meta_prob):
        """Metadata 0.01/0.50/0.99 all yield the same canonical Level-1 score
        when visual inputs are identical — this is the load-bearing property
        of the corrected strategy."""
        strategy = VisualInferentialFusion(decision_threshold=self.THRESHOLD)
        result_low = strategy.fuse(
            metadata_ai_prob=0.01, visual_ai_prob=0.30, cropped_visual_ai_prob=0.45
        )
        result_mid = strategy.fuse(
            metadata_ai_prob=0.50, visual_ai_prob=0.30, cropped_visual_ai_prob=0.45
        )
        result_high = strategy.fuse(
            metadata_ai_prob=0.99, visual_ai_prob=0.30, cropped_visual_ai_prob=0.45
        )
        # Score identical regardless of metadata
        assert result_low.ai_probability == result_mid.ai_probability == result_high.ai_probability
        # Decision identical regardless of metadata
        assert result_low.is_ai == result_mid.is_ai == result_high.is_ai
        # And the effective score is the visual max, not any function of meta
        assert result_mid.ai_probability == pytest.approx(0.45)

    def test_metadata_alone_cannot_trigger_ai_positive(self):
        """meta=0.99, visual=0 must NOT clear any positive threshold ≥ 0.
        Contrast with WeightedAverageFusion, where meta=0.5, visual=0 already
        yields ≈ 0.122 and can therefore clear a 0.16 boundary."""
        strategy = VisualInferentialFusion(decision_threshold=0.16)
        result = strategy.fuse(metadata_ai_prob=0.99, visual_ai_prob=0.0)
        assert result.ai_probability == pytest.approx(0.0)
        assert result.is_ai is False

    def test_whole_image_only_when_no_face_crop(self):
        strategy = VisualInferentialFusion(decision_threshold=self.THRESHOLD)
        result = strategy.fuse(metadata_ai_prob=0.5, visual_ai_prob=0.72)
        assert result.ai_probability == pytest.approx(0.72)
        assert result.explanation["cropped_visual_ai_prob"] is None
        assert result.explanation["visual_ai_prob_effective"] == pytest.approx(0.72)

    def test_face_crop_max_takes_stronger_crop(self):
        strategy = VisualInferentialFusion(decision_threshold=self.THRESHOLD)
        result = strategy.fuse(
            metadata_ai_prob=0.5, visual_ai_prob=0.30, cropped_visual_ai_prob=0.80
        )
        assert result.ai_probability == pytest.approx(0.80)
        assert result.explanation["visual_ai_prob_effective"] == pytest.approx(0.80)

    def test_face_crop_max_ignores_weaker_crop(self):
        strategy = VisualInferentialFusion(decision_threshold=self.THRESHOLD)
        result = strategy.fuse(
            metadata_ai_prob=0.5, visual_ai_prob=0.85, cropped_visual_ai_prob=0.20
        )
        assert result.ai_probability == pytest.approx(0.85)
        assert result.explanation["visual_ai_prob_effective"] == pytest.approx(0.85)

    def test_threshold_boundary_just_below(self):
        strategy = VisualInferentialFusion(decision_threshold=0.50)
        result = strategy.fuse(metadata_ai_prob=0.99, visual_ai_prob=0.4999)
        assert result.is_ai is False

    def test_threshold_boundary_exactly_at(self):
        strategy = VisualInferentialFusion(decision_threshold=0.50)
        result = strategy.fuse(metadata_ai_prob=0.01, visual_ai_prob=0.50)
        assert result.is_ai is True

    def test_threshold_boundary_just_above(self):
        strategy = VisualInferentialFusion(decision_threshold=0.50)
        result = strategy.fuse(metadata_ai_prob=0.01, visual_ai_prob=0.5001)
        assert result.is_ai is True

    def test_explanation_marks_metadata_contextual(self):
        result = VisualInferentialFusion(decision_threshold=self.THRESHOLD).fuse(
            metadata_ai_prob=0.9, visual_ai_prob=0.1
        )
        assert result.explanation["metadata_contextual_only"] is True
        assert result.explanation["metadata_effect_on_score"] == 0.0
        assert result.explanation["strategy"] == "visual_inferential"
        # Metadata value is still surfaced so the UI can render it
        assert result.explanation["metadata_ai_prob"] == 0.9

    def test_formula_name_signals_msc_canonical_strategy(self):
        result = VisualInferentialFusion(decision_threshold=self.THRESHOLD).fuse(
            metadata_ai_prob=0.5, visual_ai_prob=0.5
        )
        assert "Visual Inferential" in result.formula_name


class TestVisualInferentialCannotTriggerLevel2AiSupported:
    """metadata-only inputs must not produce AI_SUPPORTED at Level 2 either.

    Guards the end-to-end plumbing: even if a caller feeds an extreme
    metadata_ai_prob to VisualInferentialFusion, the resulting FusionResult
    must have ai_probability driven entirely by the visual signal, so
    assess_ai_origin's inferential_positive check on that probability
    cannot fire.
    """

    def test_metadata_at_099_visual_at_zero_stays_inconclusive(self):
        from src.genai_detection.integration_pipeline.evidence_integration import (
            AIOriginStatus,
            assess_ai_origin,
        )
        from src.genai_detection.metadata_module import ProvenanceResult, ProvenanceStatus
        from src.genai_detection.hash_module import HashLookupResult, HashLookupStatus
        from src.genai_detection.watermark_module import TrustMarkResult, TrustMarkStatus
        from src.genai_detection.watermark_module import load_ai_origin_watermark_registry

        strategy = VisualInferentialFusion(decision_threshold=0.5)
        fusion = strategy.fuse(metadata_ai_prob=0.99, visual_ai_prob=0.0)

        provenance = ProvenanceResult(status=ProvenanceStatus.ABSENT)
        watermark = TrustMarkResult(status=TrustMarkStatus.NOT_DETECTED)
        hash_lookup = HashLookupResult(
            scheme="SHA-256", sha256="0" * 64, status=HashLookupStatus.NO_MATCH
        )
        assessment = assess_ai_origin(
            fusion_result=fusion,
            provenance=provenance,
            watermark=watermark,
            hash_lookup=hash_lookup,
            ai_watermark_registry=load_ai_origin_watermark_registry(),
            inferential_threshold=0.5,
        )
        assert assessment.status == AIOriginStatus.INCONCLUSIVE
        assert assessment.inferential_positive is False
