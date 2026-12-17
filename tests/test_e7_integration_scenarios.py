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
