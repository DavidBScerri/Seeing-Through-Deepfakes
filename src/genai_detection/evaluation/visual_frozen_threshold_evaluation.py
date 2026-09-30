"""
Visual-classifier frozen-threshold evaluation — MSc-canonical corrective
pass (David, 2026-09-20).

Prerequisite
============

Run ``visual_threshold_calibration_validation.py`` first. That script writes
the validation-selected ``theta_v`` to
``outputs/visual_threshold_calibration_validation/summary_results.json``.
This runner reads ``theta_v`` from that file (or from
``config.VISUAL_DECISION_THRESHOLD`` — the caller picks) and evaluates the
face-aware effective visual score on:

1. ``combined_dataset/test`` — in-distribution held-out.
2. The 21-generator CommunityForensics-Eval external cohort — same shard
   selection ``run_07`` used, no re-selection.

Threshold selection is DELIBERATELY not performed here. The corrective pass
requires that test and external cohorts never feed back into ``theta_v``
selection.

Note on CF-Eval provenance: CF-Eval was previously used for BACKBONE
selection (see ``run_07_visual_backend_comparison_eval_results.json``). It
is not therefore a completely untouched benchmark in the model-selection
sense. Its use here for FROZEN threshold evaluation is a separate and
documented step.

Outputs
=======

Writes into ``outputs/visual_frozen_threshold_evaluation/``:

* ``in_distribution_test.json`` — combined_dataset/test metrics at theta_v.
* ``external_cf_eval.json`` — CF-Eval metrics at theta_v (both pooled and
  per-generator).
* ``confusion_matrices.json`` — labelled 2x2 counts for both cohorts.
* ``summary_results.json`` — top-level rollup.
* ``README.md`` — reproduction command.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src import PROJECT_ROOT
from src.genai_detection.integration_pipeline import config as _pipeline_config
from src.genai_detection.integration_pipeline.fusion import crop_face_region
from src.genai_detection.visual_module.evaluation import (
    COMMFOR_EVAL_REPO,
    COMMFOR_EVAL_TOTAL_SHARDS,
    commfor_eval_index,
    iter_split_images,
    per_generator_metrics,
    score_commfor_eval,
    score_split,
    select_commfor_eval_shards,
    metrics_at,
)
from src.genai_detection.visual_module.visual_classifier import (
    COMMFOR_MODEL_384,
    CommunityForensicsClassifier,
)

DEFAULT_TEST_SPLIT_DIR = PROJECT_ROOT / "data" / "visual" / "combined_dataset" / "test"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "visual_frozen_threshold_evaluation"
DEFAULT_CALIBRATION_JSON = (
    PROJECT_ROOT / "outputs" / "visual_threshold_calibration_validation" / "summary_results.json"
)


def _load_theta_v(calibration_json: Path) -> float:
    if not calibration_json.exists():
        raise FileNotFoundError(
            f"Calibration summary not found at {calibration_json}. Run "
            "visual_threshold_calibration_validation.py first."
        )
    data = json.loads(calibration_json.read_text())
    raw = data.get("raw_selected_theta_v")
    if raw is None:
        raise ValueError(
            f"{calibration_json} does not carry a raw_selected_theta_v field."
        )
    return float(raw)


def _confusion(labels: np.ndarray, preds: np.ndarray) -> dict:
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _metrics_full(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import roc_auc_score

    preds = (probs >= threshold).astype(int)
    cm = _confusion(labels, preds)
    p = cm["tp"] + cm["fn"]
    n = cm["fp"] + cm["tn"]
    tpr = cm["tp"] / p if p else 0.0
    fpr = cm["fp"] / n if n else 0.0
    specificity = cm["tn"] / n if n else 0.0
    precision = cm["tp"] / (cm["tp"] + cm["fp"]) if (cm["tp"] + cm["fp"]) else 0.0
    recall = tpr
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (cm["tp"] + cm["tn"]) / (p + n) if (p + n) else 0.0
    both = len(set(labels.tolist())) > 1
    return {
        "n": int(len(labels)),
        "threshold": float(threshold),
        "confusion_matrix": cm,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "tpr": tpr,
        "fpr": fpr,
        "roc_auc": float(roc_auc_score(labels, probs)) if both else None,
    }


# ---------------------------------------------------------------------------
# Face-aware scoring — mirrors the deployment path exactly.
# ---------------------------------------------------------------------------


def _make_yunet():
    from src.genai_detection.evaluation.visual_threshold_calibration_validation import _make_yunet as _m
    return _m()


def _detect_face_bbox(yunet, pil_image):
    from src.genai_detection.evaluation.visual_threshold_calibration_validation import _detect_face_bbox as _d
    return _d(yunet, pil_image)


def _score_face_aware(classifier: CommunityForensicsClassifier, yunet, images) -> list[float]:
    """Return effective P(AI) per image: max(whole, face-crop) if face qualifies."""
    from src.genai_detection.integration_pipeline.config import FACE_PADDING
    out = []
    for img in images:
        pil = img if img.mode == "RGB" else img.convert("RGB")
        whole = float(classifier.ai_probabilities([pil])[0])
        bbox, _ = _detect_face_bbox(yunet, pil)
        if bbox is not None:
            crop = crop_face_region(pil, bbox, padding=FACE_PADDING)
            face_p = float(classifier.ai_probabilities([crop])[0])
            out.append(max(whole, face_p))
        else:
            out.append(whole)
    return out


def _iter_split_face_aware(classifier, yunet, split_dir: Path, limit: int | None):
    """Stream (probs, labels) using face-aware scoring on a combined_dataset split."""
    probs, labels = [], []
    for i, (img, label) in enumerate(iter_split_images(str(split_dir))):
        if limit is not None and i >= limit:
            break
        probs.append(_score_face_aware(classifier, yunet, [img])[0])
        labels.append(int(label))
        if (i + 1) % 200 == 0:
            print(f"    scored {i + 1}...", flush=True)
    return np.asarray(probs, dtype=float), np.asarray(labels, dtype=int)


def _iter_cf_eval_face_aware(classifier, yunet, shard_ids, index, max_images_per_shard):
    """Face-aware scoring over the selected CF-Eval shards."""
    from src.genai_detection.visual_module.evaluation import iter_commfor_eval

    probs, labels, generators = [], [], []
    for i, (img, lab, gen) in enumerate(iter_commfor_eval(
        shard_ids,
        max_images_per_shard=max_images_per_shard,
        index=index,
        progress=True,
    )):
        probs.append(_score_face_aware(classifier, yunet, [img])[0])
        labels.append(int(lab))
        generators.append(gen)
        if (i + 1) % 200 == 0:
            print(f"    scored {i + 1}...", flush=True)
    return (
        np.asarray(probs, dtype=float),
        np.asarray(labels, dtype=int),
        np.asarray(generators, dtype=object),
    )


README_TEMPLATE = """# Frozen-threshold evaluation

Reads the validation-selected `theta_v` from the calibration run and
evaluates the face-aware effective visual score on both the
`combined_dataset/test` in-distribution split and the CommunityForensics-Eval
external cohort. Threshold selection is DELIBERATELY not performed here.

## Reproduction

```bash
python -m src.genai_detection.evaluation.visual_threshold_calibration_validation
python -m src.genai_detection.evaluation.visual_frozen_threshold_evaluation
```

CF-Eval was previously used for backbone selection (`run_07`); its use for
frozen-threshold evaluation is documented and does not include any threshold
re-tuning.
"""


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.genai_detection.evaluation.visual_frozen_threshold_evaluation",
        description=(
            "Frozen-threshold evaluation on combined_dataset/test and on the "
            "CF-Eval external cohort. theta_v is read from the validation-only "
            "calibration summary."
        ),
    )
    p.add_argument("--calibration-json", type=Path, default=DEFAULT_CALIBRATION_JSON)
    p.add_argument("--test-split-dir", type=Path, default=DEFAULT_TEST_SPLIT_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--model-id", type=str, default=COMMFOR_MODEL_384)
    p.add_argument(
        "--test-limit", type=int, default=None,
        help="Cap the in-distribution test cohort (default: full split).",
    )
    p.add_argument(
        "--skip-cf-eval", action="store_true",
        help="Skip the external CF-eval cohort (useful when the CF shards are not accessible).",
    )
    p.add_argument(
        "--cf-eval-max-per-shard", type=int, default=64,
        help="Cap images per CF-Eval shard (matches run_07's selection budget).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    theta_v = _load_theta_v(args.calibration_json)
    print(f"theta_v (from validation calibration) = {theta_v}")

    print(f"Loading visual classifier: {args.model_id}")
    classifier = CommunityForensicsClassifier(repo_id=args.model_id)
    yunet = _make_yunet()

    # ---- In-distribution test split (face-aware scoring) ----
    print(f"Scoring in-distribution test split: {args.test_split_dir}")
    t0 = time.perf_counter()
    id_probs, id_labels = _iter_split_face_aware(
        classifier, yunet, args.test_split_dir, args.test_limit
    )
    id_secs = time.perf_counter() - t0
    print(f"  scored {len(id_labels)} test images in {id_secs:.0f}s")
    id_metrics = _metrics_full(id_probs, id_labels, theta_v)
    (args.output_dir / "in_distribution_test.json").write_text(
        json.dumps({
            "cohort": "combined_dataset/test",
            "n": int(len(id_labels)),
            "n_real": int((id_labels == 0).sum()),
            "n_ai": int((id_labels == 1).sum()),
            "scoring_rule": "face-aware effective P(AI): max(whole, face_crop) at YuNet >= 0.75",
            "backbone_id": args.model_id,
            "theta_v": theta_v,
            "metrics": id_metrics,
            "scoring_seconds": id_secs,
        }, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    # ---- External CF-Eval cohort (face-aware scoring) ----
    ext_summary: dict | None = None
    if not args.skip_cf_eval:
        print("Loading CF-Eval shard index...")
        try:
            index = commfor_eval_index()
            shard_ids, _plan = select_commfor_eval_shards(
                index, min_per_class=24, max_shard_bytes=256 * 1024**2,
            )
            print(f"  {len(shard_ids)} shards selected (same policy as run_07).")
            t1 = time.perf_counter()
            ext_probs, ext_labels, ext_gens = _iter_cf_eval_face_aware(
                classifier, yunet, shard_ids, index,
                max_images_per_shard=args.cf_eval_max_per_shard,
            )
            ext_secs = time.perf_counter() - t1
            pooled = _metrics_full(ext_probs, ext_labels, theta_v)
            per_gen = per_generator_metrics(
                ext_probs, ext_labels, ext_gens, threshold=theta_v, min_per_class=24
            )
            ext_summary = {
                "cohort": "CommunityForensics-Eval (external, 21 generators)",
                "n": int(len(ext_labels)),
                "n_real": int((ext_labels == 0).sum()),
                "n_ai": int((ext_labels == 1).sum()),
                "scoring_rule": "face-aware effective P(AI): max(whole, face_crop) at YuNet >= 0.75",
                "backbone_id": args.model_id,
                "theta_v": theta_v,
                "pooled": pooled,
                "per_generator_summary": {
                    "n_generators": per_gen["n_generators"],
                    "n_generators_scored": per_gen["n_generators_scored"],
                    "n_generators_balanced": per_gen["n_generators_balanced"],
                    "mAP": per_gen["mAP"],
                    "mAcc": per_gen["mAcc"],
                    "mAP_balanced": per_gen["mAP_balanced"],
                    "mAcc_balanced": per_gen["mAcc_balanced"],
                },
                "per_generator": per_gen["per_generator"],
                "scoring_seconds": ext_secs,
                "provenance_note": (
                    "CF-Eval was previously used for backbone selection (run_07). It "
                    "is used here ONLY for evaluation at the validation-selected "
                    "theta_v — theta_v itself was not tuned on this cohort."
                ),
            }
            (args.output_dir / "external_cf_eval.json").write_text(
                json.dumps(ext_summary, indent=2, sort_keys=True), encoding="utf-8"
            )
        except Exception as exc:
            traceback = __import__("traceback")
            traceback.print_exc()
            print(f"CF-Eval scoring skipped: {type(exc).__name__}: {exc}", file=sys.stderr)
            (args.output_dir / "external_cf_eval.json").write_text(
                json.dumps({
                    "cohort": "CommunityForensics-Eval",
                    "status": "unavailable",
                    "error": f"{type(exc).__name__}: {exc}",
                }, indent=2, sort_keys=True), encoding="utf-8",
            )
    else:
        print("CF-Eval external cohort skipped by --skip-cf-eval.")

    (args.output_dir / "summary_results.json").write_text(
        json.dumps({
            "theta_v": theta_v,
            "calibration_source": str(args.calibration_json),
            "backbone_id": args.model_id,
            "scoring_rule": "face-aware effective P(AI): max(whole, face_crop) at YuNet >= 0.75",
            "in_distribution": id_metrics,
            "external_cf_eval": (
                {
                    "pooled": ext_summary["pooled"] if ext_summary else None,
                    "per_generator_summary": ext_summary["per_generator_summary"] if ext_summary else None,
                }
                if ext_summary
                else {"status": "unavailable_or_skipped"}
            ),
            "provenance_statement": (
                "theta_v was selected on combined_dataset/validation only "
                "(see calibration_source). Neither the test split nor CF-Eval "
                "was consulted for threshold selection. CF-Eval was previously "
                "used for backbone selection, which is a separate step."
            ),
        }, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (args.output_dir / "README.md").write_text(README_TEMPLATE, encoding="utf-8")

    print(f"\ntheta_v = {theta_v}")
    print(f"in-distribution acc {id_metrics['accuracy']:.4f} / F1 {id_metrics['f1']:.4f} / AUC {id_metrics['roc_auc']}")
    print(f"outputs -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
