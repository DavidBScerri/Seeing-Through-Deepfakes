"""
Why did the Level 1 threshold move? (correction 3.1; stored scores only)

1. Replicates the original calibration design (500 real + 500 AI, seed 42,
   same sampling function) on the revised validation partition.
2. Repeats that 1,000-image draw with other seeds.
3. Breaks down the original 1,000-image sample by duplicated images.

Runs no model and reads no test scores. Run with the project root as the
working directory.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.genai_detection.evaluation.visual_threshold_calibration_validation import _balanced_indices

GRID = [0.03173401206731796, 0.1, 0.3, 0.5, 0.7, 0.8790642619132996]


def at(df, t):
    p = df["effective_prob"] >= t
    tpr, fpr = float(p[df["label"] == 1].mean()), float(p[df["label"] == 0].mean())
    return {"threshold": t, "j": tpr - fpr, "tpr": tpr, "fpr": fpr}


def theta(df):
    """argmax J over distinct scores plus {0, 1}; higher threshold on tie."""
    pos = np.sort(df.loc[df["label"] == 1, "effective_prob"].to_numpy())
    neg = np.sort(df.loc[df["label"] == 0, "effective_prob"].to_numpy())
    g = np.unique(np.concatenate([pos, neg, [0.0, 1.0]]))
    # integer-scaled J keeps ties exact
    j = (len(pos) - np.searchsorted(pos, g)) * len(neg) - (len(neg) - np.searchsorted(neg, g)) * len(pos)
    return float(g[np.flatnonzero(j == j.max())[-1]])


def describe(df):
    return {"n_real": int((df["label"] == 0).sum()), "n_ai": int((df["label"] == 1).sum()),
            "selected": at(df, theta(df)),
            "roc_auc": float(roc_auc_score(df["label"], df["effective_prob"])),
            "fixed_thresholds": [at(df, t) for t in GRID]}


def main():
    ap = argparse.ArgumentParser()
    for a in ("validation-dir", "revised-scores", "historical-scores", "original-manifest", "output"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    a = ap.parse_args()
    rev = pd.read_csv(a.revised_scores, float_precision="round_trip")
    old = pd.read_csv(a.historical_scores, float_precision="round_trip")
    man = pd.read_csv(a.original_manifest)
    val = man[man["split"] == "validation"].set_index("split_row_index")["sha256"]
    old["sha256"] = old["index"].map(val)
    old["copies"] = old["sha256"].map(man["sha256"].value_counts())
    repeated = old["copies"] >= 20

    def draw(seed):
        idx = _balanced_indices(a.validation_dir, per_class=500, seed=seed)
        s = rev[rev["index"].isin(idx)]
        assert len(s) == 1000
        return s

    seeds = list(range(1, 201))
    ts = np.array([theta(draw(s)) for s in seeds])
    out = {
        "replicated_design_seed_42_on_revised_validation": describe(draw(42)),
        "full_revised_validation": describe(rev),
        "other_seeds_same_design": {
            "n_seeds": len(seeds), "seeds": "1-200",
            "threshold_percentiles": {str(p): float(np.percentile(ts, p)) for p in (2.5, 25, 50, 75, 97.5)},
            "min": float(ts.min()), "max": float(ts.max()),
            "n_at_or_below_0.05": int((ts <= 0.05).sum())},
        "historical_sample": {
            "all_rows": describe(old),
            "one_row_per_image": describe(old.drop_duplicates("sha256")),
            "only_images_repeated_20x_or_more_in_corpus": describe(old[repeated]),
            "without_images_repeated_20x_or_more": describe(old[~repeated])},
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
