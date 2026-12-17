"""
E7 harness pytest wrappers.

Two flavours:

* ``test_e7_policy_scenarios_pass_offline`` — runs only the
  simulated-policy scenarios (no TrustMark encode/decode, no
  filesystem hash-registry roundtrip). Fast; always on.
* ``test_e7_full_scenarios_pass`` — runs the whole matrix including
  the real-asset watermark embeddings. Marked ``integration`` so it
  only runs under ``pytest -m integration``.
"""

from __future__ import annotations

import pytest

from src.genai_detection.evaluation.e7_integration_scenarios import (
    SCENARIOS,
    run_scenarios,
)


OFFLINE_SCENARIOS = [
    s for s in SCENARIOS if s.input_type == "simulated-policy"
]


def test_e7_policy_scenarios_pass_offline():
    """Every simulated-policy scenario must pass with no external
    dependencies — this is a fast regression guard for the Level-2
    policy branches."""
    records = run_scenarios(OFFLINE_SCENARIOS)
    failed = [r for r in records if not r.passed]
    assert not failed, "policy-only scenarios failed: " + ", ".join(
        f"{r.key} ({r.error or 'expected != observed'})" for r in failed
    )


@pytest.mark.integration
def test_e7_full_scenarios_pass():
    """Runs the whole E7 matrix, including real TrustMark embeddings
    and real ephemeral HashRegistry roundtrips. Opt-in with
    ``pytest -m integration``."""
    records = run_scenarios(SCENARIOS)
    failed = [r for r in records if not r.passed]
    assert not failed, "E7 scenarios failed: " + ", ".join(
        f"{r.key} ({r.error or 'expected != observed'})" for r in failed
    )


def test_e7_refuses_threshold_outside_fixture_scores():
    """The I+/I- fixture scores must straddle theta; a threshold that would
    silently flip a scenario's branch is refused (correction 3.1)."""
    for bad in (0.01, 0.96):
        with pytest.raises(ValueError):
            run_scenarios(OFFLINE_SCENARIOS, inferential_threshold=bad)
    assert all(r.passed for r in run_scenarios(OFFLINE_SCENARIOS, inferential_threshold=0.8790642619132996))


def test_e7_old_positive_fixture_is_now_inferential_negative():
    """0.72 (the pre-correction I+ fixture) is below theta_v = 0.879, so it
    would no longer exercise the I+ branch; the fixture is 0.95."""
    from src.genai_detection.evaluation import e7_integration_scenarios as e7
    from src.genai_detection.integration_pipeline.evidence_integration import (
        ComponentPolarity, _evaluate_inferential,
    )
    theta = 0.8790642619132996
    assert e7.I_POSITIVE_SCORE == 0.95 and e7.I_NEGATIVE_SCORE == 0.02
    assert _evaluate_inferential(e7.fusion_result(0.72), theta).polarity is ComponentPolarity.INCONCLUSIVE
    assert _evaluate_inferential(e7.fusion_result(0.95), theta).polarity is ComponentPolarity.AI_POSITIVE
    assert _evaluate_inferential(e7.fusion_result(0.02), theta).polarity is ComponentPolarity.INCONCLUSIVE


@pytest.mark.parametrize("theta", [0.02 + 1e-12, 0.8790642619132996, 0.95])
def test_e7_policy_conformance_at_threshold_boundaries(theta):
    """Every policy scenario still conforms anywhere in the admissible range,
    including the inclusive upper edge theta == I_POSITIVE_SCORE."""
    records = run_scenarios(OFFLINE_SCENARIOS, inferential_threshold=theta)
    assert all(r.passed for r in records)


@pytest.mark.parametrize("theta", [0.02, 0.95 + 1e-9])
def test_e7_refuses_boundary_thresholds(theta):
    with pytest.raises(ValueError):
        run_scenarios(OFFLINE_SCENARIOS, inferential_threshold=theta)
