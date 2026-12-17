"""
Reproducibility investigation of the Level 1 operating threshold
(examiner corrections 3.1 and 5.1).

Everything here works from stored per-image scores and the SHA-256
manifests; no model is run and no score is altered. It:

1. Reproduces the original 1,000-image calibration sample (500 real + 500
   AI, ``numpy.random.default_rng(42)``) from the validation label cache and
   re-derives θ_v = 0.03173401206731796 from the stored scores with the
   original rule (argmax Youden's J over all distinct scores plus {0, 1};
   the higher threshold on an exact tie).
2. Measures how much the repeated images influenced that selection.
3. Shows, for the repeated-image subset and the remainder, the score
   direction and the TP/FP/TN/FN counts at the compared thresholds.
4. Tabulates every compared threshold on identical data, keeping original
   and deduplicated data apart and calibration apart from test.
5. Plots Youden's J against the threshold on the clean calibration set and
   reports the near-optimal range.
6. Separates two bootstrap questions: variability of the *selected
   threshold* (resample, reselect) and uncertainty of *performance at a fixed
   threshold* (resample, re-measure), plus paired differences in J.
7. Applies the pre-specified selection rule to calibration data only and
   reports the single evaluation of that threshold on the revised test set.

Test-set rows for other thresholds are descriptive sensitivity analyses
reported after the selection; they are never used to choose a threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORIGINAL_THETA = 0.03173401206731796


# ---------------------------------------------------------------------------
# Selection rule and metrics (identical to visual_threshold_calibration_validation)
# ---------------------------------------------------------------------------


def select_youden(labels, scores) -> dict:
    """argmax J over distinct scores ∪ {0, 1}; higher threshold on exact tie."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    cands = np.array(sorted(set(s.tolist()) | {0.0, 1.0}))
    pos, neg = (y == 1).sum(), (y == 0).sum()
    # vectorised: predictions are s >= t
    tp = pos - np.searchsorted(np.sort(s[y == 1]), cands, side="left")
    fp = neg - np.searchsorted(np.sort(s[y == 0]), cands, side="left")
    j = tp / pos - fp / neg
    best = j.max()
    idx = np.where(j == best)[0].max()  # higher threshold on exact tie
    return {"threshold": float(cands[idx]), "youden_j": float(best),
            "n_tied_at_max": int((j == best).sum())}


def confusion(labels, scores, t) -> dict:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    p = s >= t
    tp = int((p & (y == 1)).sum()); fp = int((p & (y == 0)).sum())
    tn = int((~p & (y == 0)).sum()); fn = int((~p & (y == 1)).sum())
    P, N = tp + fn, fp + tn
    sens = tp / P if P else float("nan")
    spec = tn / N if N else float("nan")
    return {"n": P + N, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "sensitivity": sens, "specificity": spec,
            "fpr": 1 - spec if N else float("nan"), "fnr": 1 - sens if P else float("nan"),
            "youden_j": sens + spec - 1 if P and N else float("nan"),
            "balanced_accuracy": (sens + spec) / 2 if P and N else float("nan")}


def auc(labels, scores):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(labels, dtype=int)
    return float(roc_auc_score(y, scores)) if len(set(y.tolist())) == 2 else None


def j_curve(labels, scores, grid) -> np.ndarray:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos_s, neg_s = np.sort(s[y == 1]), np.sort(s[y == 0])
    tpr = 1 - np.searchsorted(pos_s, grid, side="left") / len(pos_s)
    fpr = 1 - np.searchsorted(neg_s, grid, side="left") / len(neg_s)
    return tpr - fpr


# ---------------------------------------------------------------------------
# Sample reproduction
# ---------------------------------------------------------------------------


def balanced_indices(index_label_pairs, per_class: int, seed: int) -> set[int]:
    """Exact re-implementation of visual_threshold_calibration_validation._balanced_indices."""
    reals = [i for i, l in index_label_pairs if l == 0]
    ais = [i for i, l in index_label_pairs if l == 1]
    rng = np.random.default_rng(seed)
    r = rng.choice(reals, size=per_class, replace=False)
    a = rng.choice(ais, size=per_class, replace=False)
    return set(int(x) for x in r.tolist() + a.tolist())


def _read_scores(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


# ---------------------------------------------------------------------------
# Investigation
# ---------------------------------------------------------------------------


def run(args) -> dict:
    rng_seed = args.seed
    man = pd.read_csv(args.manifest, dtype={"sha256": str})
    rev = pd.read_csv(args.revised_manifest, dtype={"sha256": str})
    group_size = man.groupby("sha256").size()
    heavy = set(group_size[group_size >= args.heavy_min_copies].index)
    out: dict = {"heavy_definition": f"digest stored >= {args.heavy_min_copies} times in the original corpus",
                 "n_heavy_digests": len(heavy)}

    # ---- 1. reproduce original sample and threshold ----------------------
    cache = json.loads(Path(args.orig_label_cache).read_text())
    pairs = [(int(i), int(l)) for i, l in cache["labels"]]
    pick = balanced_indices(pairs, 500, rng_seed)
    oc = _read_scores(args.orig_cal_scores)
    val = man[man["split"] == "validation"].set_index("split_row_index")
    oc["sha256"] = val.loc[oc["index"], "sha256"].values
    oc["heavy"] = oc["sha256"].isin(heavy)
    sel = select_youden(oc["label"], oc["effective_prob"])
    out["reproduction"] = {
        "sample_indices_identical": set(oc["index"]) == pick,
        "labels_match_manifest": bool((val.loc[oc["index"], "label"].values == oc["label"].values).all()),
        "reselected_threshold": sel["threshold"],
        "reported_threshold": ORIGINAL_THETA,
        "threshold_identical": sel["threshold"] == ORIGINAL_THETA,
        "youden_j": sel["youden_j"],
        "auc": auc(oc["label"], oc["effective_prob"]),
    }
    if args.repro_cal_scores and Path(args.repro_cal_scores).exists():
        rc = _read_scores(args.repro_cal_scores).set_index("index").loc[oc["index"]]
        out["reproduction"]["rescored_from_raw_images"] = {
            "max_abs_diff_effective_prob": float(np.abs(rc["effective_prob"].values - oc["effective_prob"].values).max()),
            "face_qualified_agreement": float((rc["face_qualified"].values == oc["face_qualified"].values).mean()),
            "reselected_threshold": select_youden(rc["label"], rc["effective_prob"])["threshold"],
        }

    # ---- 2/3. influence of repeated images --------------------------------
    subsets = {
        "all_1000_rows": oc,
        "one_row_per_digest": oc.drop_duplicates("sha256"),
        "repeated_images_only": oc[oc["heavy"]],
        "without_repeated_images": oc[~oc["heavy"]],
    }
    infl = {}
    for name, d in subsets.items():
        s = select_youden(d["label"], d["effective_prob"])
        infl[name] = {"n_rows": int(len(d)), "n_unique": int(d["sha256"].nunique()),
                      "n_real": int((d["label"] == 0).sum()), "n_ai": int((d["label"] == 1).sum()),
                      "selected_threshold": s["threshold"], "youden_j_at_selected": s["youden_j"],
                      "auc": auc(d["label"], d["effective_prob"])}
    out["influence_on_selection"] = infl

    def score_profile(d):
        q = lambda x: {k: float(v) for k, v in x.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).items()}
        return {"real": q(d.loc[d["label"] == 0, "effective_prob"]),
                "ai": q(d.loc[d["label"] == 1, "effective_prob"])}

    out["score_direction"] = {
        "note": "Score = CF-384 face-aware P(AI). Predicted AI iff score >= threshold; higher = more AI-like.",
        "repeated_images_quantiles": score_profile(subsets["repeated_images_only"]),
        "remainder_quantiles": score_profile(subsets["without_repeated_images"]),
    }

    # ---- revised calibration (full + replicated 1,000 sample) ---------------
    rc_full = _read_scores(args.rev_cal_scores)
    rv = rev[rev["revised_split"] == "validation"].set_index("revised_row_index")
    rc_full["sha256"] = rv.loc[rc_full["index"], "sha256"].values
    rev_pairs = [(int(i), int(l)) for i, l in zip(rv.index, rv["label"])]
    rpick = balanced_indices(rev_pairs, 500, rng_seed)
    rc_1000 = rc_full[rc_full["index"].isin(rpick)]
    theta_full = select_youden(rc_full["label"], rc_full["effective_prob"])
    theta_1000 = select_youden(rc_1000["label"], rc_1000["effective_prob"])
    out["revised_calibration"] = {
        "full_partition": {"n": int(len(rc_full)), **theta_full, "auc": auc(rc_full["label"], rc_full["effective_prob"])},
        "replicated_1000_sample": {"n": int(len(rc_1000)), **theta_1000, "auc": auc(rc_1000["label"], rc_1000["effective_prob"])},
        "covers_full_partition": set(rc_full["index"]) == set(rv.index),
        "n_heavy_in_partition": int(rc_full["sha256"].isin(heavy).sum()),
    }

    thresholds = {"0.0317 (original)": ORIGINAL_THETA,
                  "0.481 (replicated sample rule, deduplicated)": theta_1000["threshold"],
                  "0.879 (full-partition rule, deduplicated)": theta_full["threshold"]}
    out["thresholds"] = thresholds

    # ---- 4. comparison table on identical data ----------------------------
    datasets = {
        ("Original", "Calibration", "Original validation, 1,000-row sample"): oc,
        ("Original", "Calibration", "Same sample, repeated images removed"): subsets["without_repeated_images"],
    }
    if args.orig_test_scores and Path(args.orig_test_scores).exists():
        ot = _read_scores(args.orig_test_scores)
        datasets[("Original", "Test", "Original test, all 3,462 rows")] = ot
    datasets[("Deduplicated", "Calibration", "Revised validation, replicated 1,000 sample")] = rc_1000
    datasets[("Deduplicated", "Calibration", "Revised validation, full 2,498")] = rc_full
    if args.rev_test_scores and Path(args.rev_test_scores).exists():
        rt = _read_scores(args.rev_test_scores)
        datasets[("Deduplicated", "Test", "Revised test, full 2,498")] = rt
    table = []
    for (data, role, desc), d in datasets.items():
        a = auc(d["label"], d["effective_prob"])
        for tname, t in thresholds.items():
            table.append({"data": data, "role": role, "dataset": desc, "threshold_name": tname,
                          "threshold": t, "auc": a, **confusion(d["label"], d["effective_prob"], t)})
    out["comparison_table"] = table

    # repeated vs remainder confusion at each threshold (original sample)
    out["repeated_vs_remainder_confusion"] = [
        {"subset": name, "threshold_name": tn, **confusion(d["label"], d["effective_prob"], t)}
        for name in ("repeated_images_only", "without_repeated_images")
        for tn, t in thresholds.items()
        for d in [subsets[name]]
    ]

    # ---- 5. J curve and near-optimal range --------------------------------
    grid = np.unique(np.concatenate([np.linspace(0, 1, 1001), np.geomspace(1e-6, 1, 400)]))
    jf = j_curve(rc_full["label"], rc_full["effective_prob"], grid)
    j1 = j_curve(rc_1000["label"], rc_1000["effective_prob"], grid)
    jo = j_curve(oc["label"], oc["effective_prob"], grid)
    jmax = theta_full["youden_j"]
    def band(tol):
        ok = grid[jf >= jmax - tol]
        return {"tolerance": tol, "min_threshold": float(ok.min()), "max_threshold": float(ok.max())}
    out["near_optimal_range_full_partition"] = [band(0.01), band(0.02)]

    # ---- 6. bootstrap: selection vs performance ---------------------------
    rng = np.random.default_rng(rng_seed)
    y = rc_full["label"].values.astype(int); s = rc_full["effective_prob"].values
    yi1, yi0 = np.where(y == 1)[0], np.where(y == 0)[0]
    sel_t, perf = [], {k: [] for k in thresholds}
    diffs = {k: [] for k in thresholds if thresholds[k] != theta_full["threshold"]}
    for _ in range(args.n_boot):
        idx = np.concatenate([rng.choice(yi1, len(yi1)), rng.choice(yi0, len(yi0))])  # stratified
        yb, sb = y[idx], s[idx]
        sel_t.append(select_youden(yb, sb)["threshold"])
        jref = confusion(yb, sb, theta_full["threshold"])["youden_j"]
        for k, t in thresholds.items():
            m = confusion(yb, sb, t)
            perf[k].append((m["sensitivity"], m["specificity"], m["youden_j"]))
            if k in diffs:
                diffs[k].append(m["youden_j"] - jref)
    pct = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out["bootstrap"] = {
        "n_resamples": args.n_boot, "scheme": "stratified by label, revised validation (full 2,498)", "seed": rng_seed,
        "selected_threshold_distribution": {"median": float(np.median(sel_t)), "p2.5_p97.5": pct(sel_t),
                                            "share_below_0.1": float(np.mean(np.array(sel_t) < 0.1))},
        "performance_at_fixed_threshold_95ci": {
            k: {"sensitivity": pct([p[0] for p in v]), "specificity": pct([p[1] for p in v]),
                "youden_j": pct([p[2] for p in v])} for k, v in perf.items()},
        "paired_difference_in_j_vs_selected_95ci": {k: pct(v) for k, v in diffs.items()},
        "interpretation": (
            "selected_threshold_distribution is the variability of the threshold that the selection rule "
            "would return on a different calibration sample (selection instability). The fixed-threshold "
            "intervals are uncertainty in performance at a given operating point. The paired differences "
            "show whether a threshold's J is distinguishable from the selected threshold's J."),
    }

    # ---- 7. final selection and the single test evaluation -----------------
    final = {"rule": "argmax Youden's J on the full revised validation partition; higher threshold on exact tie "
                     "(the dissertation's rule, applied to the whole partition because the 1,000-row cap was a "
                     "storage workaround, p. 47)",
             "threshold": theta_full["threshold"]}
    if args.rev_test_summary and Path(args.rev_test_summary).exists():
        ts = json.loads(Path(args.rev_test_summary).read_text())
        final["test_evaluation_from_frozen_runner"] = ts.get("in_distribution", ts)
    out["final_selection"] = final

    # ---- plot --------------------------------------------------------------
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, xscale in zip(axes, ("linear", "log")):
            ax.plot(grid, jf, color="#1f5aa6", lw=1.8, label=f"Deduplicated validation, full (n={len(rc_full)})")
            ax.plot(grid, j1, color="#6aa0d8", lw=1.0, label=f"Deduplicated validation, replicated 1,000")
            ax.plot(grid, jo, color="#b5523b", lw=1.0, ls="--", label="Original 1,000 sample (with repeats)")
            lo, hi = band(0.01)["min_threshold"], band(0.01)["max_threshold"]
            ax.axvspan(lo, hi, color="#1f5aa6", alpha=0.08, label="Within 0.01 of max J (full)")
            for name, t in thresholds.items():
                ax.axvline(t, color="grey", lw=0.7, ls=":")
            ax.set_xscale(xscale)
            if xscale == "log":
                ax.set_xlim(1e-5, 1)
            ax.set_xlabel("Threshold on face-aware CF-384 score" + (" (log scale)" if xscale == "log" else ""))
            ax.set_ylabel("Youden's J")
            ax.set_ylim(0, 0.6)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7.5, loc="lower center")
        fig.suptitle("Youden's J against threshold (dotted lines: 0.0317, 0.481, 0.879)")
        fig.tight_layout()
        fig.savefig(out_dir / "youden_j_curve.png", dpi=150)
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        out["plot_error"] = repr(exc)

    pd.DataFrame(table).to_csv(out_dir / "threshold_comparison.csv", index=False)
    (out_dir / "threshold_reproducibility.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--revised-manifest", type=Path, required=True)
    ap.add_argument("--orig-label-cache", type=Path, required=True)
    ap.add_argument("--orig-cal-scores", type=Path, required=True)
    ap.add_argument("--repro-cal-scores", type=Path, default=None)
    ap.add_argument("--orig-test-scores", type=Path, default=None)
    ap.add_argument("--rev-cal-scores", type=Path, required=True)
    ap.add_argument("--rev-test-scores", type=Path, default=None)
    ap.add_argument("--rev-test-summary", type=Path, default=None)
    ap.add_argument("--heavy-min-copies", type=int, default=24)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", type=Path, required=True)
    out = run(ap.parse_args(argv))
    print(json.dumps({k: out[k] for k in ("reproduction", "revised_calibration", "final_selection")}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
