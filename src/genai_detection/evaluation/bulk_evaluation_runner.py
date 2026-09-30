"""
E6 bulk-evaluation runner — runs the DEPLOYED analysis pipeline over the 12
sample images and writes a CSV + summary JSON in the same format the
historical ``run_03_commfor384_thr016`` files use.

Purpose
=======

The pipeline changed on 2026-09-20: the MSc-canonical Level-1 strategy is
now :class:`~src.genai_detection.integration_pipeline.fusion
.VisualInferentialFusion` (face-aware visual-only inferential score,
validation-selected theta_v). The corrective pass explicitly requires E6 to
be rerun through the ACTUAL final application pipeline — not a reduced
notebook cell — so every downstream behaviour (Level 2 assessment,
conditional deepfake stage, verdict promotion) is exercised end-to-end.

Historical outputs at ``bulk_evaluation_results_run_03_commfor384_thr016.*``
are preserved as period evidence.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

from PIL import Image

from src import PROJECT_ROOT
from src.genai_detection.integration_pipeline import config as _pipeline_config
from src.genai_detection.integration_pipeline.app import run_analysis_pipeline
from src.genai_detection.visual_module.visual_classifier import (
    COMMFOR_MODEL_384,
    CommunityForensicsClassifier,
)
from src.deepfake_detection.deepfake_classifier import DeepfakeClassifier
from src.genai_detection.watermark_module import (
    TrustMarkDetector,
    load_ai_origin_watermark_registry,
)
from src.genai_detection.hash_module import load_registry as load_hash_registry, HashRegistry


DEFAULT_SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_images"
DEFAULT_OUTPUT_CSV = (
    PROJECT_ROOT
    / "src"
    / "genai_detection"
    / "integration_pipeline"
    / "outputs"
    / "bulk_evaluation_results_run_04_msc_revised.csv"
)
DEFAULT_SUMMARY_JSON = DEFAULT_OUTPUT_CSV.with_name(
    "bulk_evaluation_results_run_04_msc_revised_summary.json"
)


def _infer_expected(filename: str) -> tuple[str, str]:
    """Filename prefix → (expected_class, expected_verdict_type).

    Real / camera images are expected to yield an INCONCLUSIVE verdict —
    absence of AI evidence is inconclusive, never proof of camera origin.
    """
    name = filename.lower()
    if name.startswith("deepfake"):
        return "deepfake", "deepfake"
    if name.startswith("ai"):
        return "ai", "ai_generated"
    if name.startswith("real"):
        return "real", "inconclusive"
    return "unknown", "inconclusive"


CSV_COLS = [
    "filename",
    "expected_class",
    "expected_verdict_type",
    "visual_ai_prob",
    "visual_prediction",
    "cropped_visual_ai_prob",
    "meta_ai_prob",
    "meta_decision",
    "provenance_status",
    "provenance_origin_claim",
    "watermark_status",
    "hash_status",
    "hash_sha256",
    "level1_ai_prob",         # was fused_ai_prob under WeightedAverage — same slot, new semantics
    "level1_is_ai",           # was fused_is_ai
    "level1_strategy",        # was fused_strategy
    "ai_origin_status",
    "trigger_basis",
    "has_face",
    "has_place",
    "verdict_type",
    "verdict",
    "verdict_correct",
]


def _load_models(model_id: str, deepfake_index: Path, deepfake_meta: Path):
    print(f"Loading visual classifier: {model_id}")
    visual = CommunityForensicsClassifier(repo_id=model_id)
    print("Loading deepfake classifier...")
    deepfake = DeepfakeClassifier(
        index_path=str(deepfake_index),
        metadata_path=str(deepfake_meta),
    )
    print("Loading TrustMark detector (lazy)...")
    watermark = TrustMarkDetector()
    print("Loading AI-origin watermark registry...")
    registry = load_ai_origin_watermark_registry()

    hash_registry = load_hash_registry()
    if isinstance(hash_registry, HashRegistry):
        print(f"Hash registry loaded: {hash_registry.path} ({len(hash_registry)} records).")
    else:
        print(
            f"Hash registry unavailable → {hash_registry.status.value}: "
            f"{hash_registry.error_details}"
        )

    return visual, deepfake, watermark, registry, hash_registry


def _score_image(image_path: Path, visual, deepfake, watermark, ai_registry, hash_registry) -> dict:
    with image_path.open("rb") as f:
        file_data = f.read()

    result = run_analysis_pipeline(
        file_data,
        params={},
        visual_classifier=visual,
        deepfake_classifier=deepfake,
        filename=image_path.name,
        watermark_detector=watermark,
        hash_registry=hash_registry,
        ai_watermark_registry=ai_registry,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m src.genai_detection.evaluation.bulk_evaluation_runner",
        description="Run the deployed pipeline over every image in a folder (E6).",
    )
    p.add_argument("--sample-dir", type=Path, default=DEFAULT_SAMPLE_DIR)
    p.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    p.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    p.add_argument("--model-id", type=str, default=COMMFOR_MODEL_384)
    p.add_argument("--run-name", type=str, default="run_04_msc_revised")
    args = p.parse_args(argv)

    sample_dir: Path = args.sample_dir
    if not sample_dir.exists():
        print(f"Sample directory not found: {sample_dir}", file=sys.stderr)
        return 2

    deepfake_index = PROJECT_ROOT / "src" / "deepfake_detection" / "models" / "landmarks_index.faiss"
    deepfake_meta = PROJECT_ROOT / "src" / "deepfake_detection" / "models" / "landmarks_metadata.json"
    visual, deepfake, watermark, registry, hash_registry = _load_models(
        args.model_id, deepfake_index, deepfake_meta
    )

    images = sorted(
        [f for f in sample_dir.iterdir() if f.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif",
        } and not f.name.startswith(".")]
    )
    if not images:
        print(f"No images found in {sample_dir}", file=sys.stderr)
        return 2

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    started = time.perf_counter()
    for i, img in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img.name}")
        expected_class, expected_verdict_type = _infer_expected(img.name)
        try:
            result = _score_image(img, visual, deepfake, watermark, registry, hash_registry)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            rows.append({
                "filename": img.name,
                "expected_class": expected_class,
                "expected_verdict_type": expected_verdict_type,
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue

        visual_ai_prob = result["visual"].get("probability")
        cropped_visual = result.get("cropped_visual") or {}
        cropped_visual_ai_prob = cropped_visual.get("probability")

        meta = result["metadata"]
        provenance = result["provenance"]
        wm = result["watermark"]
        hp = result["hash"]
        fusion = result["fusion"]
        assessment = result["ai_origin_assessment"]

        deepfake_data = result.get("deepfake") or {}
        has_face = None
        has_place = None
        if isinstance(deepfake_data, dict) and deepfake_data.get("assessment_triggered"):
            has_face = bool(deepfake_data.get("has_face"))
            has_place = bool(deepfake_data.get("has_place"))

        verdict = result.get("verdict")
        verdict_type = result.get("verdict_type")
        verdict_correct = verdict_type == expected_verdict_type

        rows.append({
            "filename": img.name,
            "expected_class": expected_class,
            "expected_verdict_type": expected_verdict_type,
            "visual_ai_prob": visual_ai_prob,
            "visual_prediction": result["visual"].get("prediction"),
            "cropped_visual_ai_prob": cropped_visual_ai_prob,
            "meta_ai_prob": meta.get("probability"),
            "meta_decision": meta.get("decision"),
            "provenance_status": provenance.get("status"),
            "provenance_origin_claim": provenance.get("origin_claim"),
            "watermark_status": wm.get("status"),
            "hash_status": hp.get("status"),
            "hash_sha256": hp.get("sha256"),
            "level1_ai_prob": fusion.get("probability"),
            "level1_is_ai": fusion.get("is_ai"),
            "level1_strategy": fusion.get("strategy_name"),
            "ai_origin_status": assessment.get("status"),
            "trigger_basis": assessment.get("trigger_basis"),
            "has_face": has_face,
            "has_place": has_place,
            "verdict_type": verdict_type,
            "verdict": verdict,
            "verdict_correct": verdict_correct,
        })

    wall = time.perf_counter() - started

    with args.output_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    labelled = [r for r in rows if r.get("expected_class") not in {None, "unknown"}]
    def _rate(items, key="verdict_correct"):
        if not items:
            return None
        return round(sum(1 for r in items if r.get(key)) / len(items), 4)

    per_class = {}
    for cls in ["real", "ai", "deepfake"]:
        subset = [r for r in labelled if r.get("expected_class") == cls]
        per_class[cls] = {
            "n": len(subset),
            "verdict_correct_rate": _rate(subset),
        }

    verdict_type_counts: dict[str, int] = {}
    for r in rows:
        vt = r.get("verdict_type") or "error"
        verdict_type_counts[vt] = verdict_type_counts.get(vt, 0) + 1

    summary = {
        "run_name": args.run_name,
        "run_date": time.strftime("%Y-%m-%d"),
        "sample_dir": str(sample_dir),
        "n_samples": len(rows),
        "canonical_config": {
            "FUSION_STRATEGY": _pipeline_config.FUSION_STRATEGY,
            "VISUAL_DECISION_THRESHOLD": _pipeline_config.VISUAL_DECISION_THRESHOLD,
            "FACE_PADDING": _pipeline_config.FACE_PADDING,
            "visual_model": args.model_id,
            # Historical constants — retained for reproducibility with the
            # legacy WeightedAverageFusion; unused on the MSc-canonical path.
            "W_META_legacy": _pipeline_config.W_META,
            "W_VISUAL_legacy": _pipeline_config.W_VISUAL,
            "META_ACCURACY_legacy": _pipeline_config.META_ACCURACY,
            "VISUAL_ACCURACY_legacy": _pipeline_config.VISUAL_ACCURACY,
            "WA_DECISION_THRESHOLD_legacy": _pipeline_config.WA_DECISION_THRESHOLD,
        },
        "verdict_correct_rate": {
            "overall": _rate(labelled),
            **{cls: v["verdict_correct_rate"] for cls, v in per_class.items()},
        },
        "verdict_type_counts": verdict_type_counts,
        "per_class_counts": {cls: v["n"] for cls, v in per_class.items()},
        "wall_clock_seconds": round(wall, 1),
    }
    args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(f"\nWrote {args.output_csv}")
    print(f"Wrote {args.summary_json}")
    print(f"Overall verdict-correct rate: {summary['verdict_correct_rate']['overall']}")
    print(f"Verdict type counts: {verdict_type_counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
