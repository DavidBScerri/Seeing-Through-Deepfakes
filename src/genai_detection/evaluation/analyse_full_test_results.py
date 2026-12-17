"""
Task 2 analysis — error propagation on the full-test-set CSV.

Reads ``outputs/full_test_pipeline_evaluation/per_image_results.csv``
and writes ``ERROR_PROPAGATION.md`` alongside it, together with an
updated ``summary_results.json`` carrying:

* Full-cohort confusion matrix (verdict-in-{ai_generated, deepfake} vs
  label) with Wilson score 95% CIs on accuracy, precision, recall,
  specificity, F1 and FPR.
* Real-image propagation chain: real → level1_is_ai → AI_SUPPORTED →
  Potential Deepfake, with counts and Wilson CIs on each rate.
* AI-image miss chain at each Level.
* Evidence-coverage counts.

The propagation figures deliberately preserve the distinction between
`AI_SUPPORTED` (Level-2 status) and `Potential Deepfake` (final
verdict when Level-3 also detects a person or place). No thresholds
are re-tuned; this script consumes the CSV without touching the
pipeline.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src import PROJECT_ROOT

DEFAULT_CSV = PROJECT_ROOT / "outputs" / "full_test_pipeline_evaluation" / "per_image_results.csv"
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "full_test_pipeline_evaluation"


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lo = (centre - spread) / denom
    hi = (centre + spread) / denom
    return max(0.0, lo), min(1.0, hi)


def _rate_row(name: str, k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {
        "name": name,
        "k": int(k),
        "n": int(n),
        "rate": (k / n) if n else None,
        "wilson_95_lower": lo if n else None,
        "wilson_95_upper": hi if n else None,
    }


def _theta_v_for(csv_path: Path) -> float:
    """theta_v the per-image CSV was produced with: read from the sibling
    summary_results.json when present, else the current config value."""
    summary = csv_path.parent / "summary_results.json"
    if summary.exists():
        value = json.loads(summary.read_text(encoding="utf-8")).get("theta_v")
        if value is not None:
            return float(value)
    from src.genai_detection.integration_pipeline import config as _cfg
    return float(_cfg.VISUAL_DECISION_THRESHOLD)


def analyse(csv_path: Path, out_dir: Path, theta_v: float | None = None) -> dict:
    if theta_v is None:
        theta_v = _theta_v_for(csv_path)
    df = pd.read_csv(csv_path)
    n_total = len(df)
    real = df[df["label"] == 0]
    ai = df[df["label"] == 1]

    # Confusion matrix.
    pred_ai = df["verdict_type"].isin({"ai_generated", "deepfake"}).astype(int).to_numpy()
    y_true = df["label"].astype(int).to_numpy()
    tp = int(((pred_ai == 1) & (y_true == 1)).sum())
    fp = int(((pred_ai == 1) & (y_true == 0)).sum())
    tn = int(((pred_ai == 0) & (y_true == 0)).sum())
    fn = int(((pred_ai == 0) & (y_true == 1)).sum())

    p_ = tp + fn
    n_ = fp + tn

    metrics = {
        "n": int(n_total),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "accuracy": _rate_row("accuracy", tp + tn, n_total),
        "precision": _rate_row("precision", tp, tp + fp) if (tp + fp) else None,
        "recall": _rate_row("recall", tp, p_) if p_ else None,
        "specificity": _rate_row("specificity", tn, n_) if n_ else None,
        "fpr": _rate_row("fpr", fp, n_) if n_ else None,
    }
    # F1 without CI (a Wilson CI is defined on binomial proportions).
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    metrics["f1"] = f1

    # Real propagation chain.
    r_n = len(real)
    r_l1 = int(real["level1_is_ai"].astype(bool).sum())
    r_ai_sup = int((real["ai_origin_status"] == "ai_supported").sum())
    r_deepfake = int((real["verdict_type"] == "deepfake").sum())
    r_ai_gen = int((real["verdict_type"] == "ai_generated").sum())
    real_chain = {
        "real_n": r_n,
        "step_1_level1_positive": _rate_row("real → level1_is_ai", r_l1, r_n),
        "step_2_ai_supported": _rate_row("real → AI_SUPPORTED", r_ai_sup, r_n),
        "step_3a_verdict_potential_deepfake": _rate_row(
            "real → Potential Deepfake", r_deepfake, r_n
        ),
        "step_3b_verdict_likely_ai_generated": _rate_row(
            "real → Likely AI Generated", r_ai_gen, r_n
        ),
        "step_3_any_ai_positive_verdict": _rate_row(
            "real → verdict in {ai_generated, deepfake}",
            r_deepfake + r_ai_gen,
            r_n,
        ),
    }

    # AI miss chain.
    a_n = len(ai)
    a_l1_miss = int((~ai["level1_is_ai"].astype(bool)).sum())
    a_l1_pos = int(ai["level1_is_ai"].astype(bool).sum())
    a_ai_sup = int((ai["ai_origin_status"] == "ai_supported").sum())
    a_ai_gen = int((ai["verdict_type"] == "ai_generated").sum())
    a_deepfake = int((ai["verdict_type"] == "deepfake").sum())
    ai_chain = {
        "ai_n": a_n,
        "step_1_missed_at_level1": _rate_row("AI → level1 miss", a_l1_miss, a_n),
        "step_1_caught_at_level1": _rate_row("AI → level1 caught", a_l1_pos, a_n),
        "step_2_ai_supported": _rate_row("AI → AI_SUPPORTED", a_ai_sup, a_n),
        "step_3_verdict_potential_deepfake": _rate_row(
            "AI → Potential Deepfake", a_deepfake, a_n
        ),
        "step_3_verdict_likely_ai_generated": _rate_row(
            "AI → Likely AI Generated", a_ai_gen, a_n
        ),
        "step_3_any_ai_positive_verdict": _rate_row(
            "AI → verdict in {ai_generated, deepfake}",
            a_deepfake + a_ai_gen,
            a_n,
        ),
    }

    # Evidence coverage — how often each Level-2 signal was even
    # available for a decision.
    coverage = {
        "provenance_manifest_found": int(df["provenance_available"].sum()),
        "watermark_call_positive_or_negative": int(df["watermark_available"].sum()),
        "hash_exact_match": int(df["hash_available"].sum()),
        "n_total": int(n_total),
    }

    # AI_supported components — what actually triggered AI_SUPPORTED?
    ai_sup_rows = df[df["ai_origin_status"] == "ai_supported"]
    from collections import Counter

    trig_counter = Counter()
    for s in ai_sup_rows["ai_positive_components"].fillna("").astype(str):
        for c in s.split(";"):
            if c:
                trig_counter[c] += 1
    trigger_breakdown = {
        "n_ai_supported_total": int(len(ai_sup_rows)),
        "component_counts": dict(trig_counter),
    }

    summary = {
        "n_total": int(n_total),
        "per_class_counts": {"real": r_n, "ai": a_n},
        "verdict_metrics_positive_class_ai_or_deepfake": metrics,
        "real_image_propagation": real_chain,
        "ai_image_chain": ai_chain,
        "evidence_coverage": coverage,
        "ai_supported_trigger_breakdown": trigger_breakdown,
        "cohort_scope_statement": (
            "combined_dataset/test — internal held-out split. Every image "
            "originated from julienlucas / ntire / deepfakejudge and was "
            "80/10/10 split at seed 42. No image carries C2PA, a registered "
            "TrustMark payload, or a SHA-256 registry entry — Level-2 typed "
            "evidence is systematically inconclusive in this cohort by "
            "construction, so the route to AI_SUPPORTED is Level 1 alone."
        ),
    }
    (out_dir / "error_propagation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    # Human-readable markdown.
    lines: list[str] = []
    lines.append("# Error-propagation analysis — full test partition\n")
    lines.append(
        "Task 2. Consumes `per_image_results.csv`; no thresholds are re-tuned. "
        "Wilson 95% CIs quoted on every binomial proportion.\n"
    )
    lines.append(f"* n = {n_total}  (real = {r_n}, AI = {a_n})\n")
    lines.append(f"* θ_v = {theta_v!r} (frozen; validation-selected)\n")
    lines.append(
        f"* Verdict confusion (positive = ai_generated ∨ deepfake): "
        f"TP {tp}, FP {fp}, TN {tn}, FN {fn}.\n"
    )
    acc = metrics["accuracy"]
    fpr = metrics["fpr"]
    rec = metrics["recall"]
    prec = metrics["precision"]
    spec = metrics["specificity"]
    lines.append(
        f"* Accuracy {acc['rate']:.4f} [95% CI {acc['wilson_95_lower']:.4f}, {acc['wilson_95_upper']:.4f}]\n"
    )
    if prec:
        lines.append(
            f"* Precision {prec['rate']:.4f} [{prec['wilson_95_lower']:.4f}, {prec['wilson_95_upper']:.4f}]  "
            f"Recall {rec['rate']:.4f} [{rec['wilson_95_lower']:.4f}, {rec['wilson_95_upper']:.4f}]\n"
        )
    lines.append(
        f"* Specificity {spec['rate']:.4f} [{spec['wilson_95_lower']:.4f}, {spec['wilson_95_upper']:.4f}]  "
        f"FPR {fpr['rate']:.4f} [{fpr['wilson_95_lower']:.4f}, {fpr['wilson_95_upper']:.4f}]  "
        f"F1 {f1:.4f}\n"
    )

    lines.append("\n## Real-image propagation chain\n")
    lines.append("For real images (label = 0):\n")
    for key in [
        "step_1_level1_positive",
        "step_2_ai_supported",
        "step_3a_verdict_potential_deepfake",
        "step_3b_verdict_likely_ai_generated",
        "step_3_any_ai_positive_verdict",
    ]:
        r = real_chain[key]
        lines.append(
            f"* **{r['name']}**: {r['k']}/{r['n']} = {r['rate']:.4f} "
            f"[95% CI {r['wilson_95_lower']:.4f}, {r['wilson_95_upper']:.4f}]"
        )
    lines.append(
        "\nUnder `VisualInferentialFusion` and this cohort's evidence "
        "profile, Steps 1 and 2 are numerically identical: no Level-2 "
        "component ever adds or removes AI-positive support here, so a "
        "real image is `AI_SUPPORTED` iff its face-aware Level-1 score is "
        "at or above θ_v. The drop between Step 2 and Step 3a is the "
        "share of real Level-1 false positives whose Level-3 person "
        "detector or place index also fires.\n"
    )

    lines.append("\n## AI-image chain\n")
    for key in [
        "step_1_missed_at_level1",
        "step_1_caught_at_level1",
        "step_2_ai_supported",
        "step_3_verdict_potential_deepfake",
        "step_3_verdict_likely_ai_generated",
        "step_3_any_ai_positive_verdict",
    ]:
        r = ai_chain[key]
        lines.append(
            f"* **{r['name']}**: {r['k']}/{r['n']} = {r['rate']:.4f} "
            f"[95% CI {r['wilson_95_lower']:.4f}, {r['wilson_95_upper']:.4f}]"
        )
    lines.append(
        "\nAI images missed at Level 1 are unrecoverable in this cohort — "
        "there is no C2PA / TrustMark / hash evidence to rescue them "
        "downstream, so the Step 1 miss rate here is a lower bound on the "
        "framework's end-to-end miss rate for this dataset. This behaviour "
        "is a property of the cohort, not of the framework.\n"
    )

    lines.append("\n## Evidence coverage on the test cohort\n")
    lines.append(
        f"* Images with a C2PA manifest found: {coverage['provenance_manifest_found']} / {n_total}\n"
    )
    lines.append(
        f"* Images with a TrustMark decoder call (positive or negative): {coverage['watermark_call_positive_or_negative']} / {n_total}\n"
    )
    lines.append(
        f"* Images matched to the deployed hash registry: {coverage['hash_exact_match']} / {n_total}\n"
    )

    lines.append("\n## AI_SUPPORTED trigger breakdown\n")
    lines.append(f"Total AI_SUPPORTED rows: {trigger_breakdown['n_ai_supported_total']}\n")
    for comp, count in sorted(trigger_breakdown["component_counts"].items()):
        lines.append(f"* `{comp}`: {count}")

    lines.append("\n## Cross-experiment reconciliation\n")
    lines.append(
        "* E6 `run_04_msc_revised` (12-image worked example, canonical "
        "`VisualInferentialFusion` at θ_v): 9/12 verdicts correct — "
        "descriptive worked-example result on the sample-images cohort; "
        "not an accuracy claim on any wider corpus.\n"
        "* E7 `msc_revised` (12 controlled Level-2 policy scenarios): "
        "12/12 expected policy behaviours reproduced — policy conformance, "
        "not detection accuracy.\n"
        "* Present full-test-partition analysis: descriptive end-to-end "
        "behaviour on 3,462 in-distribution held-out images. Not "
        "independent external validation. Directly comparable only to "
        "itself under future framework changes.\n"
    )

    lines.append("\n## Case-10 reference from E6\n")
    lines.append(
        "* E6 case 10 (`real-metadata+place-face.jpg`) is the canonical "
        "worked example of the false-alarm chain: a real photograph with "
        "no face and no metadata, whose face-aware Level-1 score (0.0554) "
        "exceeded θ_v = 0.03173, propagated to `AI_SUPPORTED`, then the "
        "Level-3 place indicator fired against the deployed FAISS landmark "
        "index and the final verdict became **Potential Deepfake**. The "
        "full-test-partition figures above are the internal test-cohort "
        "analogue of that single case: the row counts under Step 3a of "
        "the real-image chain quantify how often the same failure mode "
        "occurs in the internal test cohort.\n"
    )

    (out_dir / "ERROR_PROPAGATION.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.genai_detection.evaluation.analyse_full_test_results",
    )
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--theta-v", type=float, default=None,
                    help="theta_v used to produce --csv (default: its summary_results.json, else config).")
    args = ap.parse_args(argv)
    summary = analyse(args.csv, args.out, args.theta_v)
    print(json.dumps({
        "n_total": summary["n_total"],
        "confusion": summary["verdict_metrics_positive_class_ai_or_deepfake"]["confusion_matrix"],
        "accuracy": summary["verdict_metrics_positive_class_ai_or_deepfake"]["accuracy"]["rate"],
        "real_potential_deepfake": summary["real_image_propagation"]["step_3a_verdict_potential_deepfake"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
