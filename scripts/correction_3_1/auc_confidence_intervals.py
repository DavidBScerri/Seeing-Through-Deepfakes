"""Correction 5.2: 95% confidence intervals for every AUC this branch can
recompute from stored per-image scores.

Two intervals per AUC:
* DeLong (1988) asymptotic CI, computed with the fast midrank algorithm
  (Sun & Xu, 2014), with ties handled by midranks;
* a label-stratified percentile bootstrap (default 2,000 resamples, seed 42).
Per-generator CF-cohort AUCs (Figure 8) are included where a generator has
both classes with at least --min-per-class images.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

R = Path("results/dataset_integrity/recalibration_v1")
TI = Path("results/dataset_integrity/threshold_investigation/inputs")


def delong_auc_ci(y, s, alpha=0.05):
    y = np.asarray(y, int); s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    tx = rankdata(pos); ty = rankdata(neg); tz = rankdata(np.concatenate([pos, neg]))
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v10 = (tz[:m] - tx) / n          # structural components for positives
    v01 = 1 - (tz[m:] - ty) / m      # and negatives
    var = v10.var(ddof=1) / m + v01.var(ddof=1) / n
    se = float(np.sqrt(var))
    z = norm.ppf(1 - alpha / 2)
    return float(auc), se, [float(max(0, auc - z * se)), float(min(1, auc + z * se))]


def bootstrap_auc_ci(y, s, n_boot, seed):
    y = np.asarray(y, int); s = np.asarray(s, float)
    rng = np.random.default_rng(seed)
    pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pi, len(pi)), rng.choice(ni, len(ni))])
        vals[b] = roc_auc_score(y[idx], s[idx])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarise(name, y, s, n_boot, seed, **extra):
    auc, se, dl = delong_auc_ci(y, s)
    assert abs(auc - roc_auc_score(y, s)) < 1e-12
    return {"cohort": name, "n": int(len(y)), "n_ai": int(np.sum(y)), "n_real": int(len(y) - np.sum(y)),
            "auc": auc, "delong_se": se, "delong_95ci": dl,
            "bootstrap_95ci": bootstrap_auc_ci(y, s, n_boot, seed), **extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--output", type=Path, default=Path("results/dataset_integrity/auc_confidence_intervals.json"))
    a = ap.parse_args()
    rd = lambda p: pd.read_csv(p, float_precision="round_trip")
    cohorts = [
        ("Original validation, 1,000 calibration sample (Table 5, historical)", TI / "original_calibration_detailed_scores_sept2026.csv", "effective_prob", {}),
        ("Original test, 3,462 (Table 5, historical)", R / "scores_original_test/detailed_scores.csv", "effective_prob", {}),
        ("Original test, 3,462, whole-image (Table 4 CF-384 row, historical)", R / "scores_original_test/detailed_scores.csv", "whole_prob", {}),
        ("Revised validation, 2,498, face-aware", R / "visual_threshold_calibration_validation/detailed_scores.csv", "effective_prob", {}),
        ("Revised validation, 2,498, whole-image", R / "visual_threshold_calibration_validation/detailed_scores.csv", "whole_prob", {}),
        ("Revised test, 2,498, face-aware", R / "scores_revised_test/detailed_scores.csv", "effective_prob", {}),
        ("Revised test, 2,498, whole-image", R / "scores_revised_test/detailed_scores.csv", "whole_prob", {}),
        ("Community Forensics cohort, 1,577, face-aware (Table 4 / Fig. 8 pooled)", R / "cf_eval_frozen/per_image_results.csv", "p_v_effective", {}),
        ("Community Forensics cohort, 1,577, whole-image", R / "cf_eval_frozen/per_image_results.csv", "p_v_whole", {}),
    ]
    out = {"method": {"delong": "DeLong 1988, fast midrank (Sun & Xu 2014)",
                      "bootstrap": f"label-stratified percentile, {a.n_boot} resamples, seed {a.seed}"},
           "cohorts": [], "cf_per_generator": []}
    for name, path, col, extra in cohorts:
        df = rd(path)
        out["cohorts"].append(summarise(name, df["label"], df[col], a.n_boot, a.seed, file=str(path), score_column=col))
    cf = rd(R / "cf_eval_frozen/per_image_results.csv")
    for g, d in cf.groupby("generator"):
        if min((d.label == 1).sum(), (d.label == 0).sum()) >= a.min_per_class:
            out["cf_per_generator"].append(summarise(g, d["label"], d["p_v_effective"], a.n_boot, a.seed))
        else:
            out["cf_per_generator"].append({"cohort": g, "n": int(len(d)), "n_ai": int((d.label == 1).sum()),
                                            "n_real": int((d.label == 0).sum()), "auc": None,
                                            "note": f"fewer than {a.min_per_class} images in a class; AUC CI not reported"})
    D = Path("results/dataset_integrity/downstream_v1")
    e1 = D / "e1_visual_robustness/detailed_results.csv"
    if e1.exists():
        df = rd(e1)
        out["e1_per_transformation"] = [
            summarise(t, d["ground_truth"], d["transformed_ai_prob"], a.n_boot, a.seed,
                      note="E1 rerun, 200 images from the revised test partition, whole-image score")
            for t, d in df.groupby("transformation", sort=False)]
    e4 = D / "e4_landmark_calibration/detailed_results.csv"
    if e4.exists():
        df = rd(e4)
        out["e4_landmark"] = summarise(
            "E4 known-landmark (positive) vs non-landmark (negative), revised controls",
            (df["cohort"] == "known_landmark").astype(int), df["mean_cosine"], a.n_boot, a.seed)
    a.output.write_text(json.dumps(out, indent=2))
    for c in out["cohorts"]:
        print(f"{c['cohort']}: AUC {c['auc']:.3f} DeLong [{c['delong_95ci'][0]:.3f}, {c['delong_95ci'][1]:.3f}] boot [{c['bootstrap_95ci'][0]:.3f}, {c['bootstrap_95ci'][1]:.3f}]")
    for c in out.get("e1_per_transformation", []) + ([out["e4_landmark"]] if "e4_landmark" in out else []):
        print(f"{c['cohort']}: AUC {c['auc']:.3f} DeLong [{c['delong_95ci'][0]:.3f}, {c['delong_95ci'][1]:.3f}]")
    for c in out["cf_per_generator"]:
        print(c["cohort"], c["n"], c["n_ai"], c["n_real"], None if c["auc"] is None else (round(c["auc"], 3), [round(x, 3) for x in c["delong_95ci"]]))


if __name__ == "__main__":
    main()
