"""
Compare the rerun of the original calibration with the stored September run,
and sanity-check the full-precision test scores (corrections 3.1 / 5.1).

Compares stored files only. Fixed thresholds are applied to test scores to
confirm known confusion matrices; no threshold is selected on test data.
"""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd


def read(p):
    return pd.read_csv(p, float_precision="round_trip")


def confusion(df, t):
    p, ai = df["effective_prob"] >= t, df["label"] == 1
    return {"tp": int((p & ai).sum()), "fp": int((p & ~ai).sum()),
            "tn": int((~p & ~ai).sum()), "fn": int((~p & ai).sum())}


def environment():
    import torch
    hub = Path.home() / ".cache/huggingface/hub/models--OwensLab--commfor-model-384"
    refs = {r.name: r.read_text().strip() for r in (hub / "refs").glob("*")} if (hub / "refs").exists() else {}
    files = {}
    for f in sorted((hub / "snapshots").glob("*/*")) if (hub / "snapshots").exists() else []:
        files[f"{f.parent.name}/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
    return {"python": platform.python_version(), "platform": platform.platform(),
            **{k: version(k) for k in ("torch", "torchvision", "timm", "transformers", "numpy", "datasets")},
            "opencv": __import__("cv2").__version__,
            "mps_available": torch.backends.mps.is_available(),
            "model_repo": "OwensLab/commfor-model-384", "model_revision": refs,
            "model_file_sha256": files}


def main():
    ap = argparse.ArgumentParser()
    for a in ("original-dir", "repro-dir", "scores-original-test", "scores-revised-test",
              "revised-frozen-json", "output"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--device", required=True, help="Device reported by the classifier.")
    a = ap.parse_args()
    o, n = read(a.original_dir / "detailed_scores.csv"), read(a.repro_dir / "detailed_scores.csv")
    so = json.loads((a.original_dir / "summary_results.json").read_text())
    sn = json.loads((a.repro_dir / "summary_results.json").read_text())
    same_idx = set(o["index"]) == set(n["index"]) and len(o) == len(n)
    m = o.merge(n, on="index", suffixes=("_o", "_n"))
    cal = {"n_original": len(o), "n_reproduced": len(n), "same_indices": same_idx,
           "labels_identical": bool((m["label_o"] == m["label_n"]).all()),
           "face_qualified_agreement": int((m["face_qualified_o"] == m["face_qualified_n"]).sum()),
           "max_abs_diff": {c: float((m[f"{c}_o"] - m[f"{c}_n"]).abs().max())
                            for c in ("whole_prob", "face_prob", "effective_prob")},
           "face_prob_missing_in_one_run_only": int((m["face_prob_o"].isna() != m["face_prob_n"].isna()).sum()),
           "threshold_original": so["raw_selected_theta_v"],
           "threshold_reproduced": sn["raw_selected_theta_v"],
           "threshold_identical": so["raw_selected_theta_v"] == sn["raw_selected_theta_v"],
           "metrics_original": so["validation_metrics_at_theta_v"],
           "metrics_reproduced": sn["validation_metrics_at_theta_v"]}
    frozen = json.loads(a.revised_frozen_json.read_text())["in_distribution"]
    ot, rt = read(a.scores_original_test), read(a.scores_revised_test)
    exp_o = {"tp": 1179, "fp": 377, "tn": 1355, "fn": 551}
    got_o, got_r = confusion(ot, so["raw_selected_theta_v"]), confusion(rt, frozen["threshold"])
    out = {"calibration_reproduction": cal,
           "test_score_sanity": {
               "original_test": {"n": len(ot), "threshold": so["raw_selected_theta_v"], "got": got_o,
                                 "expected_dissertation_table_5": exp_o, "match": got_o == exp_o},
               "revised_test": {"n": len(rt), "threshold": frozen["threshold"], "got": got_r,
                                "expected_frozen_evaluation": frozen["confusion_matrix"],
                                "match": got_r == frozen["confusion_matrix"]}},
           "environment": {**environment(), "device_used": a.device}}
    a.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
