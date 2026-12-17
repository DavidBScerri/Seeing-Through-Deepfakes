"""Correction 5.1 ablation: face-aware max(P_v, P_v_face) vs whole-image P_v alone.

For each score variant the threshold is selected on the revised validation
partition only (Youden's J, higher threshold on tie) and then applied once to
the revised test partition. Uses stored full-precision scores; no model runs.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.genai_detection.dataset_integrity.threshold_reproducibility import (
    auc, confusion, select_youden,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal-scores", type=Path, required=True)
    ap.add_argument("--test-scores", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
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
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
