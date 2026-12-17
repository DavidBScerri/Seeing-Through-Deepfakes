"""Correction 5.1 ablation: face-aware max(P_v, P_v_face) vs whole-image P_v alone.

For each score variant the threshold is selected on the revised validation
partition only (Youden's J, higher threshold on tie) and then applied once to
the revised test partition. Uses stored full-precision scores; no model runs.

Paired bootstrap: each resample (stratified by label, same images for both
variants) recomputes AUC, and sensitivity, specificity and Youden's J at each
variant's frozen threshold. Reported intervals are percentile 95% CIs of the
difference (face-aware minus whole-image), plus a two-sided bootstrap p-value
(twice the smaller tail share around zero). Thresholds are NOT re-selected.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.genai_detection.dataset_integrity.threshold_reproducibility import (
    auc, confusion, select_youden,
)


def _metrics(y, s, t):
    p = s >= t
    pos, neg = y == 1, y == 0
    sens = (p & pos).sum(axis=-1) / pos.sum(axis=-1)
    spec = (~p & neg).sum(axis=-1) / neg.sum(axis=-1)
    return {"sensitivity": sens, "specificity": spec, "youden_j": sens + spec - 1}


def paired_bootstrap(df, thresholds, n_boot, seed):
    y = df["label"].to_numpy(int)
    face, whole = df["effective_prob"].to_numpy(float), df["whole_prob"].to_numpy(float)
    rng = np.random.default_rng(seed)
    pos_idx, neg_idx = np.where(y == 1)[0], np.where(y == 0)[0]
    names = ("auc", "sensitivity", "specificity", "youden_j")
    diffs = {k: np.empty(n_boot) for k in names}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx)), rng.choice(neg_idx, len(neg_idx))])
        yb = y[idx]
        mf = _metrics(yb, face[idx], thresholds["face_aware_max"])
        mw = _metrics(yb, whole[idx], thresholds["whole_image_only"])
        diffs["auc"][b] = roc_auc_score(yb, face[idx]) - roc_auc_score(yb, whole[idx])
        for k in names[1:]:
            diffs[k][b] = mf[k] - mw[k]
    point_f = _metrics(y, face, thresholds["face_aware_max"])
    point_w = _metrics(y, whole, thresholds["whole_image_only"])
    point = {"auc": roc_auc_score(y, face) - roc_auc_score(y, whole),
             **{k: float(point_f[k] - point_w[k]) for k in names[1:]}}
    res = {"n": int(len(y)), "n_boot": n_boot, "seed": seed,
           "difference": "face_aware_max minus whole_image_only", "thresholds": thresholds}
    for k in names:
        d = diffs[k]
        res[k] = {"point": float(point[k]),
                  "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                  "p_two_sided": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal-scores", type=Path, required=True)
    ap.add_argument("--test-scores", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    cal = pd.read_csv(a.cal_scores, float_precision="round_trip")
    test = pd.read_csv(a.test_scores, float_precision="round_trip")
    out = {"protocol": "threshold selected on revised validation only; applied once to revised test"}
    for name, col in (("face_aware_max", "effective_prob"), ("whole_image_only", "whole_prob")):
        sel = select_youden(cal["label"], cal[col])
        out[name] = {
            "score_column": col,
            "calibration": {"threshold": sel["threshold"], "auc": auc(cal["label"], cal[col]),
                            **confusion(cal["label"], cal[col], sel["threshold"])},
            "test": {"auc": auc(test["label"], test[col]),
                     **confusion(test["label"], test[col], sel["threshold"])},
        }
    for part in ("calibration", "test"):
        n_face = int(((cal if part == "calibration" else test)["face_qualified"] == 1).sum())
        out[f"n_face_qualified_{part}"] = n_face
    thr = {k: out[k]["calibration"]["threshold"] for k in ("face_aware_max", "whole_image_only")}
    out["paired_bootstrap"] = {
        part: paired_bootstrap(df, thr, a.n_boot, a.seed)
        for part, df in (("calibration", cal), ("test", test))
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
