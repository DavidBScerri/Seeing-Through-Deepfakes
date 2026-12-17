"""
Bootstrap uncertainty of the recalibrated Level 1 threshold (correction 3.1).

Resamples the stored revised-validation scores with replacement, within each
class, and reapplies the calibration rule (argmax Youden's J over the distinct
scores plus {0, 1}; higher threshold on an exact tie). No model is run and no
test data are read. The result describes the uncertainty of the threshold; it
is not used to choose a different one.

    python scripts/correction_3_1/bootstrap_threshold.py \
        --scores outputs_dedup_v1/visual_threshold_calibration_validation/detailed_scores.csv \
        --output results/dataset_integrity/recalibration_v1/bootstrap_threshold.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def youden(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    grid = np.unique(np.concatenate([pos, neg, [0.0, 1.0]]))
    tpr = (len(pos) - np.searchsorted(np.sort(pos), grid)) / len(pos)
    fpr = (len(neg) - np.searchsorted(np.sort(neg), grid)) / len(neg)
    j = tpr - fpr
    k = np.flatnonzero(j == j.max())[-1]
    return float(grid[k]), float(j[k])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--resamples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.scores, float_precision="round_trip")
    pos = df.loc[df["label"] == 1, "effective_prob"].to_numpy()
    neg = df.loc[df["label"] == 0, "effective_prob"].to_numpy()
    theta, j = youden(pos, neg)

    rng = np.random.default_rng(args.seed)
    thetas = np.array([youden(rng.choice(pos, len(pos)), rng.choice(neg, len(neg)))[0]
                       for _ in range(args.resamples)])
    grid = [0.0317340120673, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    out = {
        "scores_file": args.scores.name,
        "scores_sha256": hashlib.sha256(args.scores.read_bytes()).hexdigest(),
        "n_real": len(neg), "n_ai": len(pos),
        "rule": "argmax Youden J over distinct scores plus {0, 1}; higher threshold on tie",
        "resampling": "with replacement, stratified by class",
        "resamples": args.resamples, "seed": args.seed,
        "point_estimate": {"threshold": theta, "youden_j": j},
        "bootstrap_threshold_percentiles": {
            str(p): float(np.percentile(thetas, p)) for p in (2.5, 25, 50, 75, 97.5)},
        "youden_j_at_fixed_thresholds": {
            str(t): float((pos >= t).mean() - (neg >= t).mean()) for t in grid},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
