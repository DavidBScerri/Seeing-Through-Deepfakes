"""
Exact-duplicate audit of the combined dataset partitions (correction 3.1).

Reads the per-image manifest written by ``hash_manifest.py`` and reports:

1. Duplicates *within* each original partition (train / validation / test).
2. Digests shared *across* partitions, pairwise and three-way, with the
   number of rows affected in each partition.
3. Digests that carry *both* labels (label conflicts).
4. Exposure of the historical cohorts that were actually scored:

   * the 1,000-image balanced threshold-calibration sample drawn from the
     validation partition (``outputs/visual_threshold_calibration_validation/
     detailed_scores.csv``, joined on ``index`` = ``split_row_index``);
   * the 3,462-row internal test evaluation
     (``outputs/full_test_pipeline_evaluation/per_image_results.csv``, joined
     on ``row_index`` and cross-checked against its recorded SHA-256).

   For the test cohort, threshold-dependent metrics at the historical frozen
   threshold are recomputed from the *stored* per-image scores on (a) all
   rows, (b) one row per digest and (c) digests never seen in train or
   validation. No model is rerun and the threshold is not changed: these are
   sensitivity analyses of existing scores, not new results.

What this audit cannot establish
================================

SHA-256 detects *byte-identical* files only. Re-encoded, resized or cropped
copies of the same picture are not detected. It also says nothing about the
undisclosed pre-training data of external models (CF-384, dima806): overlap
between this corpus and those training sets is *unknown*, not zero.

    python -m src.genai_detection.dataset_integrity.duplicate_audit \\
        --manifest results/dataset_integrity/manifest_original.csv \\
        --calibration-scores outputs/visual_threshold_calibration_validation/detailed_scores.csv \\
        --test-results outputs/full_test_pipeline_evaluation/per_image_results.csv \\
        --theta-v 0.03173401206731796 \\
        --output-dir results/dataset_integrity
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_ORDER = ("train", "validation", "test")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"sha256": str, "split": str, "shard": str})
    missing = {"split", "split_row_index", "label", "sha256"} - set(df.columns)
    if missing:
        raise ValueError(f"manifest {path} lacks columns {sorted(missing)}")
    if (df["sha256"].fillna("") == "").any():
        raise ValueError("manifest contains rows without a digest (null images)")
    df["label"] = df["label"].astype(int)
    df["split_row_index"] = df["split_row_index"].astype(int)
    return df


# ---------------------------------------------------------------------------
# Core statistics
# ---------------------------------------------------------------------------


def within_split_stats(df: pd.DataFrame) -> dict:
    out = {}
    for split, sub in df.groupby("split", sort=False):
        sizes = sub.groupby("sha256").size()
        dup = sizes[sizes > 1]
        labels_per_digest = sub.groupby("sha256")["label"].nunique()
        out[split] = {
            "n_rows": int(len(sub)),
            "n_unique_digests": int(len(sizes)),
            "n_digests_with_duplicates": int(len(dup)),
            "n_rows_in_duplicate_groups": int(dup.sum()),
            "n_redundant_copies": int(len(sub) - len(sizes)),
            "group_size_histogram": {int(k): int(v) for k, v in sorted(Counter(dup.tolist()).items())},
            "n_label_conflict_digests": int((labels_per_digest > 1).sum()),
            "rows_per_label": {int(k): int(v) for k, v in sub["label"].value_counts().sort_index().items()},
            "unique_digests_per_label": {
                int(k): int(v)
                for k, v in sub.drop_duplicates("sha256")["label"].value_counts().sort_index().items()
            },
        }
    return out


def digest_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per digest: occurrences per split and label information."""
    counts = df.pivot_table(index="sha256", columns="split", values="label",
                            aggfunc="size", fill_value=0)
    for s in SPLIT_ORDER:
        if s not in counts.columns:
            counts[s] = 0
    counts = counts[[s for s in SPLIT_ORDER] + [c for c in counts.columns if c not in SPLIT_ORDER]]
    counts.columns = [f"n_{c}" for c in counts.columns]
    labels = df.groupby("sha256")["label"].agg(lambda s: "|".join(str(x) for x in sorted(set(s))))
    tab = counts.join(labels.rename("labels"))
    tab["n_total"] = tab[[c for c in tab.columns if c.startswith("n_") and c != "n_total"]].sum(axis=1)
    tab["n_partitions"] = (tab[[f"n_{s}" for s in SPLIT_ORDER]] > 0).sum(axis=1)
    tab["label_conflict"] = tab["labels"].str.contains(r"\|")
    return tab.reset_index()


def cross_split_overlap(df: pd.DataFrame) -> dict:
    digests = {s: set(df.loc[df["split"] == s, "sha256"]) for s in SPLIT_ORDER if (df["split"] == s).any()}
    out: dict = {"pairwise": {}, "all_three": None}
    for a, b in combinations(digests, 2):
        shared = digests[a] & digests[b]
        out["pairwise"][f"{a}&{b}"] = {
            "n_shared_digests": len(shared),
            f"n_{a}_rows_with_shared_digest": int(df[(df["split"] == a) & df["sha256"].isin(shared)].shape[0]),
            f"n_{b}_rows_with_shared_digest": int(df[(df["split"] == b) & df["sha256"].isin(shared)].shape[0]),
        }
    if len(digests) == 3:
        triple = set.intersection(*digests.values())
        out["all_three"] = {"n_shared_digests": len(triple)}
    # Rows in each split whose digest occurs in ANY other split
    out["rows_exposed_to_other_partitions"] = {}
    for s, ds in digests.items():
        others = set().union(*(v for k, v in digests.items() if k != s))
        mask = (df["split"] == s) & df["sha256"].isin(others)
        out["rows_exposed_to_other_partitions"][s] = {
            "n_rows": int(mask.sum()),
            "fraction_of_split": float(mask.mean() / (df["split"] == s).mean()) if (df["split"] == s).any() else None,
            "n_unique_digests": int(df.loc[mask, "sha256"].nunique()),
        }
    return out


# ---------------------------------------------------------------------------
# Metrics helpers (stored scores only)
# ---------------------------------------------------------------------------


def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = scores >= threshold
    tp = int((pred & (labels == 1)).sum())
    fp = int((pred & (labels == 0)).sum())
    tn = int((~pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum())
    p, n = tp + fn, fp + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / p if p else 0.0
    out = {
        "n": int(len(labels)), "n_real": n, "n_ai": p,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": (tp + tn) / (p + n) if p + n else None,
        "precision": prec, "recall": rec,
        "specificity": tn / n if n else None,
        "fpr": fp / n if n else None,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "roc_auc": None,
    }
    if p and n:
        from sklearn.metrics import roc_auc_score
        out["roc_auc"] = float(roc_auc_score(labels, scores))
    return out


def youden_threshold(labels: np.ndarray, scores: np.ndarray) -> dict:
    """Same rule as visual_threshold_calibration_validation._select_theta_youden:
    argmax J over distinct scores plus {0, 1}; higher threshold on exact tie."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    p = (labels == 1).sum()
    n = (labels == 0).sum()
    best = None
    for t in sorted(set(scores.tolist()) | {0.0, 1.0}):
        pred = scores >= t
        j = (pred & (labels == 1)).sum() / p - (pred & (labels == 0)).sum() / n
        if best is None or j > best[1] or (j == best[1] and t > best[0]):
            best = (float(t), float(j))
    return {"threshold": best[0], "youden_j": best[1]}


# ---------------------------------------------------------------------------
# Historical cohort exposure
# ---------------------------------------------------------------------------


def calibration_exposure(df: pd.DataFrame, calib: pd.DataFrame, theta_v: float) -> dict:
    val = df[df["split"] == "validation"].set_index("split_row_index")
    joined = calib.join(val[["sha256", "label"]].rename(columns={"label": "manifest_label"}),
                        on="index", how="left")
    if joined["sha256"].isna().any():
        raise ValueError("calibration indices not found in the validation manifest")
    label_mismatch = int((joined["label"].astype(int) != joined["manifest_label"]).sum())
    train_d = set(df.loc[df["split"] == "train", "sha256"])
    test_d = set(df.loc[df["split"] == "test", "sha256"])
    in_train = joined["sha256"].isin(train_d)
    in_test = joined["sha256"].isin(test_d)
    clean = joined[~in_train & ~in_test].drop_duplicates("sha256")
    out = {
        "n_rows": int(len(joined)),
        "label_mismatches_vs_manifest": label_mismatch,
        "n_unique_digests": int(joined["sha256"].nunique()),
        "n_rows_digest_in_train": int(in_train.sum()),
        "n_rows_digest_in_test": int(in_test.sum()),
        "n_rows_digest_in_train_or_test": int((in_train | in_test).sum()),
        "historical_threshold": theta_v,
        "metrics_all_rows_at_historical_threshold": binary_metrics(
            joined["label"], joined["effective_prob"], theta_v),
        "sensitivity_disjoint_unique_subset": {
            "description": (
                "Calibration rows whose digest is absent from train and test, one row "
                "per digest. Youden threshold re-derived on stored scores for "
                "sensitivity only; this is NOT the revised operating threshold."
            ),
            "n": int(len(clean)),
            "youden": youden_threshold(clean["label"], clean["effective_prob"]) if len(clean) else None,
        },
    }
    return out


def test_exposure(df: pd.DataFrame, test: pd.DataFrame, theta_v: float,
                  calib_digests: set[str] | None) -> dict:
    tst = df[df["split"] == "test"].set_index("split_row_index")
    joined = test.join(tst[["sha256", "label"]].rename(columns={"label": "manifest_label",
                                                                "sha256": "manifest_sha256"}),
                       on="row_index", how="left")
    if joined["manifest_sha256"].isna().any():
        raise ValueError("test row_index values not found in the test manifest")
    digest_mismatch = int((joined["manifest_sha256"] != joined["shard_bytes_sha256"]).sum())
    label_mismatch = int((joined["label"].astype(int) != joined["manifest_label"]).sum())
    train_d = set(df.loc[df["split"] == "train", "sha256"])
    val_d = set(df.loc[df["split"] == "validation", "sha256"])
    d = joined["manifest_sha256"]
    in_train, in_val = d.isin(train_d), d.isin(val_d)
    in_cal = d.isin(calib_digests) if calib_digests is not None else pd.Series(False, index=d.index)
    y, s = joined["label"].astype(int).values, joined["p_v_effective"].astype(float).values
    uniq = joined.drop_duplicates("manifest_sha256")
    disjoint = joined[~in_train & ~in_val].drop_duplicates("manifest_sha256")

    def real_to_pd(sub: pd.DataFrame) -> dict | None:
        if "verdict_type" not in sub.columns:
            return None
        real = sub[sub["label"].astype(int) == 0]
        k = int((real["verdict_type"] == "deepfake").sum())
        return {"n_real": int(len(real)), "n_potential_deepfake": k,
                "rate": k / len(real) if len(real) else None}

    return {
        "n_rows": int(len(joined)),
        "digest_mismatches_vs_recorded_sha256": digest_mismatch,
        "label_mismatches_vs_manifest": label_mismatch,
        "n_unique_digests": int(d.nunique()),
        "n_rows_digest_in_train": int(in_train.sum()),
        "n_rows_digest_in_validation": int(in_val.sum()),
        "n_rows_digest_in_calibration_sample": int(in_cal.sum()),
        "n_rows_digest_in_train_or_validation": int((in_train | in_val).sum()),
        "historical_threshold": theta_v,
        "metrics_at_historical_threshold": {
            "all_rows": binary_metrics(y, s, theta_v),
            "one_row_per_digest": binary_metrics(uniq["label"].astype(int), uniq["p_v_effective"], theta_v),
            "unique_and_absent_from_train_and_validation": binary_metrics(
                disjoint["label"].astype(int), disjoint["p_v_effective"], theta_v),
        },
        "real_to_potential_deepfake": {
            "all_rows": real_to_pd(joined),
            "one_row_per_digest": real_to_pd(uniq),
            "unique_and_absent_from_train_and_validation": real_to_pd(disjoint),
        },
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _fmt(x, nd=4):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def render_markdown(summary: dict) -> str:
    L = ["# Exact-duplicate audit of the combined dataset (correction 3.1)", ""]
    L.append(f"* Hash: {summary['hash_definition']}")
    L.append(f"* Manifest: `{summary['manifest']}` (sha256 `{summary['manifest_sha256'][:16]}…`)")
    L.append(f"* Coverage: {summary['coverage']}")
    L.append("")
    L.append("## Within each original partition")
    L.append("")
    L.append("| Partition | Rows | Unique digests | Digests repeated | Rows in repeated groups | Redundant copies | Label-conflict digests |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for s, v in summary["within_split"].items():
        L.append(f"| {s} | {v['n_rows']} | {v['n_unique_digests']} | {v['n_digests_with_duplicates']} | "
                 f"{v['n_rows_in_duplicate_groups']} | {v['n_redundant_copies']} | {v['n_label_conflict_digests']} |")
    L.append("")
    c = summary["corpus"]
    L.append("## Whole corpus")
    L.append("")
    L.append(f"* Rows: {c['n_rows']}; unique digests: {c['n_unique_digests']}; redundant copies: {c['n_redundant_copies']}.")
    L.append(f"* Digests with conflicting labels (same bytes labelled real and AI): {c['n_label_conflict_digests']}.")
    L.append(f"* Digests present in more than one partition: {c['n_digests_in_multiple_partitions']}.")
    L.append("")
    L.append("## Across partitions")
    L.append("")
    L.append("| Pair | Shared digests | Rows affected (first) | Rows affected (second) |")
    L.append("|---|---:|---:|---:|")
    for pair, v in summary["cross_split"]["pairwise"].items():
        vals = list(v.values())
        L.append(f"| {pair} | {vals[0]} | {vals[1]} | {vals[2]} |")
    if summary["cross_split"].get("all_three"):
        L.append(f"\nDigests present in all three partitions: {summary['cross_split']['all_three']['n_shared_digests']}.")
    L.append("")
    L.append("| Partition | Rows whose bytes also occur in another partition | Share of partition |")
    L.append("|---|---:|---:|")
    for s, v in summary["cross_split"]["rows_exposed_to_other_partitions"].items():
        L.append(f"| {s} | {v['n_rows']} | {_fmt(v['fraction_of_split'], 3)} |")
    L.append("")
    if summary.get("calibration_sample"):
        cs = summary["calibration_sample"]
        L.append("## Historical threshold-calibration sample (1,000 validation images)")
        L.append("")
        L.append(f"* Unique digests: {cs['n_unique_digests']} of {cs['n_rows']} rows; label mismatches vs manifest: {cs['label_mismatches_vs_manifest']}.")
        L.append(f"* Rows whose bytes also occur in train: {cs['n_rows_digest_in_train']}; in test: {cs['n_rows_digest_in_test']}; in either: {cs['n_rows_digest_in_train_or_test']}.")
        sd = cs["sensitivity_disjoint_unique_subset"]
        if sd["youden"]:
            L.append(f"* Sensitivity only: on the {sd['n']} disjoint unique calibration images, Youden's rule on stored scores gives θ = {sd['youden']['threshold']:.6f} (J = {sd['youden']['youden_j']:.3f}). This is not the revised threshold.")
        L.append("")
    if summary.get("test_cohort"):
        tc = summary["test_cohort"]
        L.append("## Historical internal test evaluation (3,462 rows)")
        L.append("")
        L.append(f"* Digest mismatches between this manifest and the digests recorded by the evaluation run: {tc['digest_mismatches_vs_recorded_sha256']}.")
        L.append(f"* Unique digests: {tc['n_unique_digests']}. Rows whose bytes also occur in train: {tc['n_rows_digest_in_train']}; in validation: {tc['n_rows_digest_in_validation']}; in the 1,000-image calibration sample: {tc['n_rows_digest_in_calibration_sample']}.")
        L.append("")
        L.append(f"Stored scores re-thresholded at the historical θ = {tc['historical_threshold']} (no model rerun):")
        L.append("")
        L.append("| Subset | n | Acc. | Prec. | Recall | Spec. | F1 | FPR | ROC-AUC |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, m in tc["metrics_at_historical_threshold"].items():
            L.append(f"| {name.replace('_', ' ')} | {m['n']} | {_fmt(m['accuracy'],3)} | {_fmt(m['precision'],3)} | "
                     f"{_fmt(m['recall'],3)} | {_fmt(m['specificity'],3)} | {_fmt(m['f1'],3)} | {_fmt(m['fpr'],3)} | {_fmt(m['roc_auc'],3)} |")
        L.append("")
    L.append("## Limits")
    L.append("")
    for item in summary["limits"]:
        L.append(f"* {item}")
    L.append("")
    return "\n".join(L)


LIMITS = [
    "SHA-256 identifies byte-identical files only; re-encoded, resized or cropped copies of the same picture are not detected (near-duplicate analysis would need perceptual hashing).",
    "Overlap with the undisclosed or partially disclosed pre-training data of external models (CF-384 / Community Forensics training set; dima806 base model) cannot be measured from this corpus and is reported as unknown, not as zero.",
    "The Community Forensics evaluation cohort was streamed from Hugging Face and its bytes were not stored locally, so it is not part of this manifest.",
    "Metrics in this report are recomputed from stored per-image scores at the historical threshold; they are sensitivity analyses, not the revised results.",
]


def run_audit(manifest_path: Path, output_dir: Path, calibration_scores: Path | None,
              test_results: Path | None, theta_v: float | None) -> dict:
    import hashlib

    df = load_manifest(manifest_path)
    tab = digest_table(df)
    within = within_split_stats(df)
    cross = cross_split_overlap(df)
    present = [s for s in SPLIT_ORDER if s in within]
    summary: dict = {
        "hash_definition": "SHA-256 over the raw encoded bytes stored in each arrow record's image.bytes field",
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "coverage": f"partitions hashed: {', '.join(present)}" + (
            "" if len(present) == 3 else " (INCOMPLETE: cross-partition figures are lower bounds)"),
        "within_split": within,
        "corpus": {
            "n_rows": int(len(df)),
            "n_unique_digests": int(len(tab)),
            "n_redundant_copies": int(len(df) - len(tab)),
            "n_label_conflict_digests": int(tab["label_conflict"].sum()),
            "n_rows_in_label_conflict_digests": int(tab.loc[tab["label_conflict"], "n_total"].sum()),
            "n_digests_in_multiple_partitions": int((tab["n_partitions"] > 1).sum()),
        },
        "cross_split": cross,
        "limits": LIMITS,
    }
    calib_digests = None
    if calibration_scores is not None and theta_v is not None and "validation" in within:
        calib = pd.read_csv(calibration_scores, float_precision="round_trip")
        summary["calibration_sample"] = calibration_exposure(df, calib, theta_v)
        val = df[df["split"] == "validation"].set_index("split_row_index")
        calib_digests = set(val.loc[calib["index"], "sha256"])
    if test_results is not None and theta_v is not None and "test" in within:
        test = pd.read_csv(test_results, float_precision="round_trip")
        summary["test_cohort"] = test_exposure(df, test, theta_v, calib_digests)

    output_dir.mkdir(parents=True, exist_ok=True)
    tab[(tab["n_total"] > 1)].sort_values(["n_partitions", "n_total"], ascending=False).to_csv(
        output_dir / "duplicate_groups.csv", index=False)
    (output_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    (output_dir / "AUDIT.md").write_text(render_markdown(summary))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--calibration-scores", type=Path, default=None)
    ap.add_argument("--test-results", type=Path, default=None)
    ap.add_argument("--theta-v", type=float, default=None,
                    help="Historical frozen threshold, used only to re-threshold stored scores.")
    args = ap.parse_args(argv)
    s = run_audit(args.manifest, args.output_dir, args.calibration_scores,
                  args.test_results, args.theta_v)
    print(json.dumps(s["corpus"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
