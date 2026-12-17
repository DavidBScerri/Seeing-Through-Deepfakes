"""Checks that the threshold-investigation helpers match the original
calibration code (visual_threshold_calibration_validation) exactly."""

import numpy as np

from src.genai_detection.dataset_integrity.threshold_reproducibility import (
    balanced_indices,
    confusion,
    j_curve,
    select_youden,
)


def _original_select(labels, scores):
    # Verbatim logic of _select_theta_youden (no torch import needed).
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    best = None
    for t in sorted(set(scores.tolist()) | {0.0, 1.0}):
        preds = scores >= t
        tp = int((preds & (labels == 1)).sum()); fp = int((preds & (labels == 0)).sum())
        fn = int((~preds & (labels == 1)).sum()); tn = int((~preds & (labels == 0)).sum())
        j = tp / (tp + fn) - fp / (fp + tn)
        if best is None or j >= best[1]:
            best = (t, j)
    return best


def test_select_youden_matches_original_rule():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(20, 300))
        y = rng.integers(0, 2, n); y[0], y[1] = 0, 1
        # Rounded scores force many exact ties.
        s = np.round(np.clip(rng.normal(0.3 + 0.3 * y, 0.25), 0, 1), 2)
        got = select_youden(y, s)
        t, j = _original_select(y, s)
        assert got["threshold"] == t
        assert got["youden_j"] == j


def test_confusion_arithmetic_and_direction():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.05, 0.01, 0.04, 0.02, 0.5, 0.0])
    c = confusion(y, s, 0.03)  # predict AI when score >= threshold
    assert (c["tp"], c["fp"], c["tn"], c["fn"]) == (2, 2, 2, 1)
    assert c["n"] == 7
    assert np.isclose(c["sensitivity"], 2 / 3) and np.isclose(c["specificity"], 0.5)
    assert np.isclose(c["fpr"] + c["specificity"], 1)
    assert np.isclose(c["fnr"] + c["sensitivity"], 1)
    assert np.isclose(c["youden_j"], 2 / 3 + 0.5 - 1)
    assert np.isclose(c["balanced_accuracy"], (2 / 3 + 0.5) / 2)


def test_j_curve_agrees_with_confusion():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400); s = rng.random(400)
    grid = np.linspace(0, 1, 101)
    curve = j_curve(y, s, grid)
    for g, j in zip(grid[::10], curve[::10]):
        assert np.isclose(j, confusion(y, s, g)["youden_j"])


def test_balanced_indices_matches_original_sampler():
    pairs = [(i, int(i % 3 == 0)) for i in range(3000)]
    reals = [i for i, l in pairs if l == 0]; ais = [i for i, l in pairs if l == 1]
    rng = np.random.default_rng(42)
    expected = set(rng.choice(reals, 500, replace=False).tolist()
                   + rng.choice(ais, 500, replace=False).tolist())
    assert balanced_indices(pairs, 500, 42) == expected
    assert len(expected) == 1000


def test_paired_bootstrap_identical_scores_give_zero_difference():
    import pandas as pd
    from scripts.correction_3_1.face_max_ablation import paired_bootstrap
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300); s = rng.random(300)
    df = pd.DataFrame({"label": y, "effective_prob": s, "whole_prob": s})
    res = paired_bootstrap(df, {"face_aware_max": 0.5, "whole_image_only": 0.5}, 50, 0)
    for k in ("auc", "sensitivity", "specificity", "youden_j"):
        assert res[k]["point"] == 0 and res[k]["ci95"] == [0.0, 0.0]


def test_delong_matches_naive_structural_components():
    from sklearn.metrics import roc_auc_score
    from scripts.correction_3_1.auc_confidence_intervals import delong_auc_ci
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 120); s = np.round(rng.random(120) + 0.3 * y, 2)  # ties
    pos, neg = s[y == 1], s[y == 0]
    psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    v10, v01 = psi.mean(axis=1), psi.mean(axis=0)
    var = v10.var(ddof=1) / len(pos) + v01.var(ddof=1) / len(neg)
    auc, se, ci = delong_auc_ci(y, s)
    assert np.isclose(auc, roc_auc_score(y, s)) and np.isclose(se, np.sqrt(var))
    assert ci[0] < auc < ci[1]
