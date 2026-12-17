"""Check that deciding on the unrounded Level 1 score (the rounding fix)
changes no historical or revised decision.

For every cohort with stored full-precision scores, compare the old Level 2
rule (round(score, 4) >= theta) with the new one (score >= theta) at the
threshold that cohort was run with. Any row where they differ is reported.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HIST = 0.03173401206731796
NEW = 0.8790642619132996
R = Path("results/dataset_integrity/recalibration_v1")
TI = Path("results/dataset_integrity/threshold_investigation/inputs")

COHORTS = [
    ("original calibration sample (Sept 2026)", TI / "original_calibration_detailed_scores_sept2026.csv", "effective_prob", HIST),
    ("original test (Table 5)", R / "scores_original_test/detailed_scores.csv", "effective_prob", HIST),
    ("revised validation", R / "visual_threshold_calibration_validation/detailed_scores.csv", "effective_prob", NEW),
    ("revised test", R / "scores_revised_test/detailed_scores.csv", "effective_prob", NEW),
    ("CF cohort, current run", R / "cf_eval_frozen/per_image_results.csv", "p_v_effective", NEW),
    ("revised test, full pipeline", R / "full_test_pipeline_evaluation/per_image_results.csv", "p_v_effective", NEW),
]


def main() -> int:
    out = []
    for name, path, col, theta in COHORTS:
        df = pd.read_csv(path, float_precision="round_trip")
        rows = []
        for t in sorted({theta, HIST, NEW}):
            s = df[col].astype(float)
            diff = int(((s.round(4) >= t) != (s >= t)).sum())
            rows.append({"theta": t, "rows_changed_by_fix": diff})
        out.append({"cohort": name, "file": str(path), "n": len(df), "score_column": col,
                    "theta_used_in_run": theta, "by_threshold": rows})
    # The full-pipeline CSV stores p_v_effective at 6 d.p.; a 6-d.p. value can
    # only hide a band crossing if it lies within 5e-7 of theta.
    print(json.dumps(out, indent=2))
    Path("results/dataset_integrity/rounding_fix_verification.json").write_text(json.dumps(out, indent=2))
    return 0 if all(r["rows_changed_by_fix"] == 0 for c in out for r in c["by_threshold"]) else 1


if __name__ == "__main__":
    sys.exit(main())
