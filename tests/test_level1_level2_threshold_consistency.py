"""Level 1 and Level 2 must take the same decision at theta_v (correction 3.1).

Before the fix, VisualInferentialFusion decided ``is_ai`` on the unrounded
score while Level 2 compared the 4-decimal ``ai_probability`` with theta_v,
so scores in [0.87905, theta_v) were I- at Level 1 but I+ at Level 2.
"""

import math

import pytest

from src.genai_detection.integration_pipeline import config
from src.genai_detection.integration_pipeline.evidence_integration import (
    ComponentPolarity,
    _evaluate_inferential,
)
from src.genai_detection.integration_pipeline.fusion import (
    FusionResult,
    VisualInferentialFusion,
)

THETA_V = 0.8790642619132996
HIST_THETA_V = 0.03173401206731796


def test_config_theta_v_frozen():
    assert config.VISUAL_DECISION_THRESHOLD == THETA_V
    assert config.HISTORICAL_VISUAL_DECISION_THRESHOLD_SEPT2026 == HIST_THETA_V
    assert config.WA_DECISION_THRESHOLD == 0.16  # legacy threshold unchanged


def _both_levels(score: float, theta: float) -> tuple[bool, bool, FusionResult]:
    fr = VisualInferentialFusion(decision_threshold=theta).fuse(
        metadata_ai_prob=0.5, visual_ai_prob=score
    )
    l2 = _evaluate_inferential(fr, theta).polarity is ComponentPolarity.AI_POSITIVE
    return fr.is_ai, l2, fr


@pytest.mark.parametrize("theta", [THETA_V, HIST_THETA_V])
@pytest.mark.parametrize(
    "offset, expected",
    [(-1e-12, False), (0.0, True), (1e-12, True)],
    ids=["just_below", "at", "just_above"],
)
def test_boundary_decisions_agree(theta, offset, expected):
    score = theta + offset if offset else theta
    l1, l2, fr = _both_levels(score, theta)
    assert l1 is expected
    assert l2 is expected
    assert fr.decision_score == score  # unrounded value carried through


@pytest.mark.parametrize(
    "score, theta",
    [
        (0.87906, THETA_V),        # rounds UP to 0.8791 > theta_v: was I+ at L2
        (0.879064, THETA_V),       # rounds to 0.8791, still below theta_v
        (0.0317345, HIST_THETA_V), # rounds DOWN to 0.0317 < theta: was I- at L2
    ],
)
def test_former_rounding_band_now_consistent(score, theta):
    l1, l2, fr = _both_levels(score, theta)
    assert l1 == l2 == (score >= theta)
    # Display value is still rounded to 4 decimals.
    assert fr.ai_probability == round(score, 4)
    assert (fr.ai_probability >= theta) != (score >= theta)  # the band itself


def test_hand_built_result_defaults_decision_score():
    fr = FusionResult(ai_probability=0.72, is_ai=False, formula_name="x")
    assert fr.decision_score == 0.72
    assert _evaluate_inferential(fr, THETA_V).polarity is ComponentPolarity.INCONCLUSIVE
