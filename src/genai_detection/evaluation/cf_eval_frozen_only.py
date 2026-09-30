"""
Face-aware Level-1 frozen-threshold evaluation on the ORIGINALLY
SPECIFIED Community Forensics evaluation cohort.

Task 3 of the 2026-09-25 dissertation revision. Runs the specified
shard-selection policy from ``run_07`` (``min_per_class=24``,
``max_shard_bytes=512 MiB``, ``max_images_per_shard=64``) and applies
the face-aware effective visual score
(``max(P(AI)_v(whole), P(AI)_v(face_crop))`` when a YuNet face
qualifies at score ≥ 0.75) at the frozen
``theta_v = 0.03173401206731796``. Threshold selection is NOT
performed here; theta_v is loaded from the validation-only calibration
summary.

Writes per-image scores AND per-generator metrics. Does NOT re-run the
in-distribution partition (that lives in ``full_test_pipeline_evaluation``
under a different scope statement).

Overlap disclosure — CommFor-384 vs. CommunityForensics-Eval
============================================================

``OwensLab/commfor-model-384`` was trained by Owens et al. on the
Community Forensics *training* split. ``OwensLab/CommunityForensics-Eval``
is the *held-out evaluation split* published by the same authors and
curated by them to be disjoint from the training split.

This project has NOT independently verified image-identity disjointness
between the model's training data and the evaluation cohort — that
verification would require access to the training manifest, which is
not distributed alongside the model. The CF-Eval cohort therefore is:

* External to ``combined_dataset`` (the pipeline's own training and
  evaluation corpus);
* Author-curated to be disjoint from the CF-384 training split;
* NOT independently verified in this project.

The result should be reported as "cross-corpus generalisation against
the vendor's held-out evaluation split" rather than as "against an
independently-verified external cohort". CF-Eval was previously used
for BACKBONE selection (``run_07`` in
``src/genai_detection/visual_module/outputs/run_07_visual_backend_comparison_eval_results.json``);
its use here for FROZEN threshold evaluation is a separate and
documented step, and no threshold re-tuning is performed on it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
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
    per_generator_metrics,
    select_commfor_eval_shards,
)
from src.genai_detection.visual_module.visual_classifier import (
    COMMFOR_MODEL_384,
    CommunityForensicsClassifier,
)
from src.genai_detection.evaluation.visual_threshold_calibration_validation import (
    _detect_face_bbox,
    _make_yunet,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cf_eval_frozen_msc_revised"
DEFAULT_CALIBRATION_JSON = (
    PROJECT_ROOT
    / "outputs"
    / "visual_threshold_calibration_validation"
    / "summary_results.json"
)


def _iter_commfor_eval_with_ids(
    shard_ids,
    index,
    max_images_per_shard: int | None = None,
    repo_id: str = COMMFOR_EVAL_REPO,
):
    """Yield (image, label, generator, shard_id, in_shard_row) for CF-Eval.

    Mirrors ``iter_commfor_eval`` verbatim, but exposes the shard ID
    and the in-shard row index of every image so that each per-image
    row in the CSV has a usable identifier.
    """
    import time
    from io import BytesIO
    from PIL import Image
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    for n, shard in enumerate(shard_ids, 1):
        rec = index.get(shard, {})
        size = f"{rec.get('bytes', 0) / 1024**2:.0f} MB"
        label = f" {rec.get('generator')}" if "generator" in rec else ""
        print(f"  [{n}/{len(shard_ids)}] shard {shard}{label} ({size})...",
              end="", flush=True)
        started = time.time()

        path = hf_hub_download(
            repo_id,
            f"data/CompEval-{shard:05d}-of-{COMMFOR_EVAL_TOTAL_SHARDS:05d}.parquet",
            repo_type="dataset",
        )
        parquet = pq.ParquetFile(path)

        wanted = None
        if max_images_per_shard:
            labels = parquet.read(columns=["label"]).to_pydict()["label"]
            per_class = max(max_images_per_shard // 2, 1)
            wanted = set()
            for target in (0, 1):
                rows = [i for i, lab in enumerate(labels) if lab == target]
                if len(rows) > per_class:
                    step = len(rows) / per_class
                    rows = [rows[int(k * step)] for k in range(per_class)]
                wanted.update(rows)

        emitted, row = 0, 0
        for batch in parquet.iter_batches(
            batch_size=8, columns=["image_data", "label", "model_name"]
        ):
            rows_batch = batch.to_pydict()
            for blob, lab, generator in zip(
                rows_batch["image_data"], rows_batch["label"], rows_batch["model_name"]
            ):
                if wanted is None or row in wanted:
                    emitted += 1
                    yield (
                        Image.open(BytesIO(blob)),
                        int(lab),
                        generator,
                        int(shard),
                        int(row),
                    )
                row += 1
        print(f" {emitted} images in {time.time() - started:.0f}s", flush=True)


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


def _score_face_aware_one(classifier, yunet, pil_image):
    pil = pil_image if pil_image.mode == "RGB" else pil_image.convert("RGB")
    whole = float(classifier.ai_probabilities([pil])[0])
    bbox, face_score = _detect_face_bbox(yunet, pil)
    face_prob = None
    if bbox is not None:
        crop = crop_face_region(pil, bbox, padding=_pipeline_config.FACE_PADDING)
        face_prob = float(classifier.ai_probabilities([crop])[0])
    effective = max(whole, face_prob) if face_prob is not None else whole
    return whole, face_prob, effective, face_score


def _metrics(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import roc_auc_score

    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    p = tp + fn
    n_ = fp + tn
    tpr = tp / p if p else 0.0
    fpr = fp / n_ if n_ else 0.0
    both_classes = len(set(labels.tolist())) > 1
    return {
        "n": int(len(labels)),
        "threshold": float(threshold),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "accuracy": (tp + tn) / (p + n_) if (p + n_) else None,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "recall": tpr,
        "specificity": tn / n_ if n_ else None,
        "f1": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
        "tpr": tpr,
        "fpr": fpr,
        "roc_auc": float(roc_auc_score(labels, probs)) if both_classes else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.genai_detection.evaluation.cf_eval_frozen_only",
        description=(
            "Face-aware Level-1 frozen-threshold evaluation on the "
            "originally specified Community Forensics evaluation cohort."
        ),
    )
    ap.add_argument("--calibration-json", type=Path, default=DEFAULT_CALIBRATION_JSON)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--model-id", type=str, default=COMMFOR_MODEL_384)
    ap.add_argument("--min-per-class", type=int, default=24)
    ap.add_argument("--max-shard-mib", type=int, default=512,
                    help="Match historical run_07 (max_shard_mb=512).")
    ap.add_argument("--max-images-per-shard", type=int, default=64)
    args = ap.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    theta_v = _load_theta_v(args.calibration_json)
    print(f"theta_v = {theta_v}")
    print(f"backbone = {args.model_id}")

    print("Loading CF-Eval shard index...")
    index = commfor_eval_index()
    shard_ids, plan = select_commfor_eval_shards(
        index,
        min_per_class=args.min_per_class,
        max_shard_bytes=args.max_shard_mib * 1024 ** 2,
    )
    total_shard_bytes = sum(index[s]["bytes"] for s in shard_ids)
    print(
        f"Selected {len(shard_ids)} shards / {total_shard_bytes / 1024**3:.2f} GiB "
        f"across {len(plan['generators'])} generators "
        f"(skipped: {[s['generator'] for s in plan['skipped']]})."
    )

    classifier = CommunityForensicsClassifier(repo_id=args.model_id)
    yunet = _make_yunet()

    csv_path = args.output_dir / "per_image_results.csv"
    all_probs, all_labels, all_generators = [], [], []

    started = time.perf_counter()
    n_written = 0
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "image_id",             # <shard_id>_<in_shard_row>
            "shard_id",
            "in_shard_row_index",
            "generator",
            "label",
            "p_v_whole",
            "p_v_face",
            "p_v_effective",
            "face_detected",
            "face_score",
            "level1_is_ai",
        ])
        for i, (image, lab, gen, shard_id, row_idx) in enumerate(
            _iter_commfor_eval_with_ids(
                shard_ids,
                index=index,
                max_images_per_shard=args.max_images_per_shard,
            )
        ):
            whole, face_prob, effective, face_score = _score_face_aware_one(
                classifier, yunet, image
            )
            writer.writerow([
                f"{shard_id:05d}_{row_idx:06d}",
                int(shard_id),
                int(row_idx),
                gen,
                int(lab),
                round(whole, 6),
                round(face_prob, 6) if face_prob is not None else "",
                round(effective, 6),
                face_prob is not None,
                round(float(face_score or 0.0), 4),
                bool(effective >= theta_v),
            ])
            all_probs.append(effective)
            all_labels.append(int(lab))
            all_generators.append(gen)
            n_written += 1
            if n_written % 100 == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"    scored {n_written} rows in {elapsed:.0f}s "
                    f"({n_written / max(elapsed, 1e-6):.2f} img/s)",
                    flush=True,
                )
            fh.flush()

    wall = time.perf_counter() - started
    probs = np.asarray(all_probs, dtype=float)
    labels = np.asarray(all_labels, dtype=int)
    generators = np.asarray(all_generators, dtype=object)

    pooled = _metrics(probs, labels, theta_v)
    per_gen = per_generator_metrics(
        probs, labels, generators, threshold=theta_v, min_per_class=args.min_per_class,
    )

    summary = {
        "run_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cohort": (
            "CommunityForensics-Eval (previously consulted, author-held-out; "
            "21 generators at max_shard_mib >= 512)"
        ),
        "shard_ids": [int(s) for s in shard_ids],
        "n_shards": len(shard_ids),
        "selected_shard_bytes": int(total_shard_bytes),
        "skipped_generators": [
            {"generator": s["generator"], "reason": s["reason"]}
            for s in plan["skipped"]
        ],
        "policy": {
            "min_per_class": args.min_per_class,
            "max_shard_bytes": args.max_shard_mib * 1024 ** 2,
            "max_images_per_shard": args.max_images_per_shard,
            "identical_to": "run_07 backbone-selection policy",
        },
        "backbone_id": args.model_id,
        "theta_v": theta_v,
        "scoring_rule": (
            "face-aware effective P(AI): max(whole, face_crop) at YuNet >= 0.75, "
            "FACE_PADDING = 0.30"
        ),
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
        "n_scored": int(n_written),
        "wall_seconds": round(wall, 1),
        "overlap_disclosure": (
            "CommFor-384 was trained on the Community Forensics *train* split by "
            "Owens et al.; CF-Eval is their held-out evaluation split, curated by "
            "the same authors to be disjoint from the train split. This project "
            "has NOT independently verified image-identity disjointness; the "
            "training manifest is not distributed with the model. Interpret as "
            "cross-corpus generalisation against the vendor's held-out cohort, "
            "not against an independently-verified external cohort."
        ),
    }
    (args.output_dir / "summary_results.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output_dir / "README.md").write_text(
        "# CF-Eval frozen-threshold evaluation (task 3)\n\n"
        "See `summary_results.json` for pooled and per-generator metrics at "
        "the frozen validation-selected threshold. `per_image_results.csv` "
        "carries every per-image score. Threshold selection is NOT performed "
        "here.\n\n"
        "```bash\n"
        "python -m src.genai_detection.evaluation.cf_eval_frozen_only\n"
        "```\n",
        encoding="utf-8",
    )

    print(f"\nDONE. rows={n_written} wall={wall:.1f}s")
    print(f"CSV -> {csv_path}")
    print(f"summary -> {args.output_dir / 'summary_results.json'}")
    print(
        f"pooled: acc {pooled['accuracy']:.4f} F1 {pooled['f1']:.4f} "
        f"FPR {pooled['fpr']:.4f} AUC {pooled['roc_auc']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
