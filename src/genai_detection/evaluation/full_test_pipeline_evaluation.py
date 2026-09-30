"""
Full deployed-pipeline evaluation on ``combined_dataset/test``.

Task 1 of the MSc dissertation supervisor's revision (2026-09-25).

Runs the frozen face-aware Level-1 rule at
``VISUAL_DECISION_THRESHOLD = 0.03173401206731796`` together with the
complete Level-2 evidence-integration policy and (where triggered) the
conditional Level-3 deepfake-relevant stage over the entire held-out
``combined_dataset/test`` partition (n = 3,462). Per-image ground truth,
Level-1 whole-image and face-crop probabilities, Level-2 typed evidence
statuses, Level-3 person/place indicators, final verdict and per-signal
availability are written to a wide CSV.

This is a *descriptive end-to-end analysis of the internal test cohort*,
not an independent external validation. Every image in ``combined_dataset``
was produced by shuffling three source datasets (``julienlucas``,
``ntire``, ``deepfakejudge``) and 80/10/10 splitting them at seed 42
(``build_combined_dataset.py``); no C2PA manifest, TrustMark payload or
SHA-256 registry membership was ever attached to those images, so the
provenance / watermark / hash streams will overwhelmingly be inconclusive
by construction. That evidence-coverage limit is what makes Level 2's
behaviour on the test partition informative: the only signal that ever
routes an image to ``AI_SUPPORTED`` here is the Level-1 inferential
score.

The UI-facing occlusion saliency maps produced by
``run_analysis_pipeline`` are skipped for bulk evaluation; every decision
step is otherwise mirrored exactly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from src import PROJECT_ROOT
from src.genai_detection.integration_pipeline import config as _pipeline_config
from src.genai_detection.integration_pipeline.app import (
    _compute_hash_result,
    _run_watermark_detector,
    _temp_suffix_for,
)
from src.genai_detection.integration_pipeline.evidence_integration import (
    AIOriginStatus,
    assess_ai_origin,
)
from src.genai_detection.integration_pipeline.fusion import (
    crop_face_region,
    extract_visual_ai_probability,
    get_fusion_strategy,
)
from src.genai_detection.metadata_module.metadata_extraction import analyse_image
from src.genai_detection.visual_module.evaluation import iter_split_images
from src.genai_detection.visual_module.visual_classifier import (
    COMMFOR_MODEL_384,
    CommunityForensicsClassifier,
)
from src.deepfake_detection.deepfake_classifier import DeepfakeClassifier
from src.genai_detection.watermark_module import (
    TrustMarkDetector,
    load_ai_origin_watermark_registry,
)
from src.genai_detection.hash_module import load_registry as load_hash_registry


DEFAULT_TEST_SPLIT_DIR = PROJECT_ROOT / "data" / "visual" / "combined_dataset" / "test"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "full_test_pipeline_evaluation"


CSV_FIELDS = [
    "row_index",
    "shard_bytes_sha256",
    "label",            # ground-truth: 0 = real, 1 = AI-generated
    "label_name",
    # Level 1 — visual inferential
    "p_v_whole",
    "face_detected",
    "face_score",
    "p_v_face",
    "p_v_effective",    # max(whole, face) if face qualifies, else whole
    "level1_is_ai",     # p_v_effective >= theta_v
    # Metadata (contextual only)
    "meta_ai_prob",
    "meta_decision",
    # Level 2 — typed evidence & assessment
    "provenance_status",
    "provenance_origin_claim",
    "watermark_status",
    "watermark_ai_origin_registered",
    "hash_status",
    "hash_origin_label",
    "ai_origin_status",
    "ai_positive_components",
    "contradictory_components",
    "trigger_basis",
    # Level 3 — conditional deepfake indicators
    "level3_triggered",
    "face_indicator",
    "place_indicator",
    "landmark_similarity",
    # Verdict
    "verdict_type",
    "verdict",
    # Evidence-coverage flags (analysis of "unavailable" signal states)
    "provenance_available",
    "watermark_available",
    "hash_available",
    # Diagnostic
    "score_seconds",
]


def _score_image(
    file_bytes: bytes,
    filename_hint: str,
    visual_classifier: CommunityForensicsClassifier,
    deepfake_classifier: DeepfakeClassifier,
    watermark_detector,
    ai_watermark_registry,
    hash_registry,
    inferential_threshold: float,
) -> dict:
    """Run every step of run_analysis_pipeline() that carries a decision.

    Skips the base64 saliency heatmaps produced for the UI. Returns a flat
    dict populating CSV_FIELDS.
    """
    t0 = time.perf_counter()

    # SHA-256 on the ORIGINAL bytes, exactly as the deployment path does.
    hash_result = _compute_hash_result(hash_registry, file_bytes)

    pil_image = Image.open(io.BytesIO(file_bytes))
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # Metadata analysis — writes a real temp file so exiftool can run.
    with tempfile.NamedTemporaryFile(
        suffix=_temp_suffix_for(filename_hint), delete=False
    ) as tmp:
        tmp.write(file_bytes)
        tmp.flush()
        tmp_path = tmp.name
    try:
        meta_result = analyse_image(tmp_path)
    finally:
        os.unlink(tmp_path)

    # Visual classifier — whole image.
    visual_result = visual_classifier.predict(pil_image)
    p_v_whole = float(extract_visual_ai_probability(visual_result))

    # Face-aware refinement.
    face_res = deepfake_classifier.predict_face(pil_image)
    bbox = face_res.get("bbox")
    face_score = float(face_res.get("confidence", 0.0) or 0.0)
    p_v_face = None
    if bbox is not None:
        cropped_face = crop_face_region(pil_image, bbox, padding=_pipeline_config.FACE_PADDING)
        p_v_face = float(extract_visual_ai_probability(visual_classifier.predict(cropped_face)))

    if p_v_face is not None:
        p_v_effective = max(p_v_whole, p_v_face)
    else:
        p_v_effective = p_v_whole
    level1_is_ai = p_v_effective >= inferential_threshold

    # Level-1 fusion (VisualInferentialFusion — canonical).
    strategy = get_fusion_strategy(
        "visual_inferential",
        decision_threshold=inferential_threshold,
    )
    fusion_result = strategy.fuse(
        metadata_ai_prob=meta_result.ai_probability,
        visual_ai_prob=p_v_whole,
        cropped_visual_ai_prob=p_v_face,
    )

    # Watermark (Adobe TrustMark, scheme-specific).
    watermark_result = _run_watermark_detector(watermark_detector, file_bytes)

    # Level 2.
    ai_origin_assessment = assess_ai_origin(
        fusion_result=fusion_result,
        provenance=meta_result.provenance,
        watermark=watermark_result,
        hash_lookup=hash_result,
        ai_watermark_registry=ai_watermark_registry,
        inferential_threshold=inferential_threshold,
    )

    # Level 3 — only when AI_SUPPORTED.
    level3_triggered = False
    face_indicator = False
    place_indicator = False
    landmark_similarity: float | None = None
    if ai_origin_assessment.status is AIOriginStatus.AI_SUPPORTED:
        level3_triggered = True
        deepfake_result = deepfake_classifier.predict(pil_image)
        da = deepfake_result.get("deepfake_analysis") or {}
        face_indicator = bool(da.get("has_face", False))
        place_indicator = bool(da.get("has_place", False))
        la = da.get("landmark_analysis") or {}
        cs = la.get("cosine_similarity")
        if cs is not None:
            landmark_similarity = float(cs)

    # Verdict — same rule as run_analysis_pipeline.
    if ai_origin_assessment.status is AIOriginStatus.INCONCLUSIVE:
        verdict_type = "inconclusive"
        verdict = "Inconclusive"
    elif ai_origin_assessment.status is AIOriginStatus.CONFLICTING_EVIDENCE:
        verdict_type = "conflicting_evidence"
        verdict = "Conflicting Evidence"
    elif face_indicator or place_indicator:
        verdict_type = "deepfake"
        verdict = "Potential Deepfake"
    else:
        verdict_type = "ai_generated"
        verdict = "Likely AI Generated"

    # Watermark registry membership check for the CSV column.
    wm_payload = getattr(watermark_result, "payload", None)
    wm_registered = False
    if wm_payload:
        try:
            wm_registered = bool(ai_watermark_registry.is_registered(wm_payload))
        except Exception:
            wm_registered = False

    hash_record = getattr(hash_result, "record", None)
    hash_origin = getattr(hash_record, "origin_label", None)

    return {
        "shard_bytes_sha256": hash_result.sha256,
        "p_v_whole": round(p_v_whole, 6),
        "face_detected": bbox is not None,
        "face_score": round(face_score, 4),
        "p_v_face": round(p_v_face, 6) if p_v_face is not None else "",
        "p_v_effective": round(p_v_effective, 6),
        "level1_is_ai": level1_is_ai,
        "meta_ai_prob": round(float(meta_result.ai_probability), 4),
        "meta_decision": str(meta_result.decision),
        "provenance_status": meta_result.provenance.status.value,
        "provenance_origin_claim": meta_result.provenance.origin_claim.value,
        "watermark_status": getattr(watermark_result, "status", None) and watermark_result.status.value,
        "watermark_ai_origin_registered": wm_registered,
        "hash_status": hash_result.status.value,
        "hash_origin_label": hash_origin or "",
        "ai_origin_status": ai_origin_assessment.status.value,
        "ai_positive_components": ";".join(ai_origin_assessment.ai_positive_components),
        "contradictory_components": ";".join(ai_origin_assessment.contradictory_components),
        "trigger_basis": ";".join(ai_origin_assessment.ai_positive_components) or "",
        "level3_triggered": level3_triggered,
        "face_indicator": face_indicator,
        "place_indicator": place_indicator,
        "landmark_similarity": round(landmark_similarity, 4) if landmark_similarity is not None else "",
        "verdict_type": verdict_type,
        "verdict": verdict,
        # Evidence coverage — "was this signal even available for this image?"
        # A HF-decoded arrow image has never carried a C2PA manifest, an
        # embedded TrustMark payload registered here, or a SHA-256 that
        # matches the deployed registry — but we record the runtime state
        # rather than short-circuiting so the coverage picture is
        # reproducible.
        "provenance_available": meta_result.provenance.manifest_found,
        "watermark_available": watermark_result.status.value not in {
            "detector_unavailable",
            "not_detected",
            "error",
        },
        "hash_available": hash_result.status.value == "exact_match",
        "score_seconds": round(time.perf_counter() - t0, 3),
    }


def _extract_bytes_and_label(shard_iter):
    """Yield (bytes, label, filename_hint) from a combined_dataset split.

    Re-implements iter_split_images(), but returns the RAW image bytes so
    metadata / hash / watermark stages all see the same bytes.
    """
    import pyarrow as pa

    for shard_path, batch_bytes, label in shard_iter:
        yield batch_bytes, label, shard_path


def _iter_test_bytes(split_dir: Path):
    """Stream (bytes, label, filename_hint) rows from a combined_dataset split.

    Reads .arrow shards directly (same pattern as
    ``visual_module.evaluation.iter_split_images``) but returns the raw
    bytes from the ``image`` record rather than a decoded PIL.Image.
    """
    import pyarrow as pa

    state_path = split_dir / "state.json"
    if state_path.exists():
        shards = [
            entry["filename"]
            for entry in json.loads(state_path.read_text())["_data_files"]
        ]
    else:
        shards = sorted(
            f for f in os.listdir(split_dir)
            if f.endswith(".arrow") and not f.startswith("cache-")
        )

    for shard in shards:
        with pa.memory_map(str(split_dir / shard)) as src:
            reader = pa.ipc.open_stream(src)
            for batch in reader:
                images = batch.column("image").to_pylist()
                labels = batch.column("label").to_pylist()
                for record, label in zip(images, labels):
                    b = record["bytes"]
                    hint = record.get("path") or f"{shard}.bin"
                    yield b, int(label), hint


LABEL_NAMES = {0: "real", 1: "ai"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.genai_detection.evaluation.full_test_pipeline_evaluation",
        description=(
            "Full deployed pipeline evaluation over combined_dataset/test at "
            "the frozen validation-selected theta_v. Descriptive; NOT an "
            "external validation."
        ),
    )
    ap.add_argument("--test-split-dir", type=Path, default=DEFAULT_TEST_SPLIT_DIR)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--limit", type=int, default=None, help="Cap number of images (debug).")
    ap.add_argument("--model-id", type=str, default=COMMFOR_MODEL_384)
    ap.add_argument(
        "--theta-v",
        type=float,
        default=float(_pipeline_config.VISUAL_DECISION_THRESHOLD),
        help="Frozen inferential threshold (default: config.VISUAL_DECISION_THRESHOLD).",
    )
    ap.add_argument("--progress-every", type=int, default=25)
    args = ap.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "per_image_results.csv"
    summary_path = args.output_dir / "summary_results.json"

    print(f"theta_v = {args.theta_v}")
    print(f"visual backbone = {args.model_id}")
    print(f"test split = {args.test_split_dir}")

    visual_classifier = CommunityForensicsClassifier(repo_id=args.model_id)
    _landmark_models_dir = PROJECT_ROOT / "src" / "deepfake_detection" / "models"
    deepfake_classifier = DeepfakeClassifier(
        index_path=str(_landmark_models_dir / "landmarks_index.faiss"),
        metadata_path=str(_landmark_models_dir / "landmarks_metadata.json"),
    )
    watermark_detector = TrustMarkDetector()
    ai_watermark_registry = load_ai_origin_watermark_registry()
    try:
        hash_registry = load_hash_registry()
    except Exception as exc:
        print(f"Hash registry unavailable: {exc}", file=sys.stderr)
        hash_registry = None

    started = time.perf_counter()
    n_written = 0
    n_error = 0
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for row_index, (file_bytes, label, hint) in enumerate(
            _iter_test_bytes(args.test_split_dir)
        ):
            if args.limit is not None and row_index >= args.limit:
                break
            try:
                row = _score_image(
                    file_bytes=file_bytes,
                    filename_hint=hint,
                    visual_classifier=visual_classifier,
                    deepfake_classifier=deepfake_classifier,
                    watermark_detector=watermark_detector,
                    ai_watermark_registry=ai_watermark_registry,
                    hash_registry=hash_registry,
                    inferential_threshold=args.theta_v,
                )
            except Exception as exc:
                n_error += 1
                traceback.print_exc()
                print(f"row {row_index} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            row["row_index"] = row_index
            row["label"] = label
            row["label_name"] = LABEL_NAMES.get(label, str(label))
            writer.writerow(row)
            n_written += 1
            if n_written % args.progress_every == 0:
                elapsed = time.perf_counter() - started
                rate = n_written / max(elapsed, 1e-6)
                print(
                    f"    scored {n_written} rows in {elapsed:.0f}s "
                    f"({rate:.2f} img/s)",
                    flush=True,
                )
            fh.flush()

    wall_seconds = time.perf_counter() - started

    # Post-hoc summary.
    import pandas as pd

    df = pd.read_csv(csv_path)
    summary: dict = {
        "run_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backbone_id": args.model_id,
        "theta_v": args.theta_v,
        "fusion_strategy": "visual_inferential (face-aware max, metadata contextual only)",
        "split_dir": str(args.test_split_dir),
        "n_written": int(n_written),
        "n_error": int(n_error),
        "wall_seconds": round(wall_seconds, 2),
        "per_class_counts": {
            "real": int((df["label"] == 0).sum()),
            "ai":   int((df["label"] == 1).sum()),
        },
        "evidence_coverage_note": (
            "Every image in combined_dataset/test was drawn from julienlucas / "
            "ntire / deepfakejudge and re-encoded during dataset construction. "
            "None carries a C2PA manifest, a registered TrustMark payload or a "
            "SHA-256 record in the deployed registry. Level-2 typed evidence is "
            "therefore expected to be near-uniformly inconclusive; the only "
            "route to AI_SUPPORTED in this cohort is the Level-1 inferential "
            "score. That is a descriptive property of this test set, not a "
            "property of the framework."
        ),
    }

    # Confusion matrix (verdict-type against label).
    def _verdict_flags(row) -> tuple[str, str]:
        # 1 = predicted AI (verdict_type in {ai_generated, deepfake}); other
        # verdict types (inconclusive, conflicting_evidence) do NOT count as
        # a positive AI prediction under the framework.
        pred_ai = row["verdict_type"] in {"ai_generated", "deepfake"}
        return pred_ai

    y_pred = df["verdict_type"].isin({"ai_generated", "deepfake"}).astype(int)
    y_true = df["label"].astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    n = tp + fp + tn + fn
    p_ = tp + fn
    n_ = fp + tn
    summary["verdict_confusion"] = {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "positive_class": "verdict in {ai_generated, deepfake}",
        "accuracy": (tp + tn) / n if n else None,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "recall": tp / p_ if p_ else None,
        "specificity": tn / n_ if n_ else None,
        "f1": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
        "fpr": fp / n_ if n_ else None,
    }

    # Error-propagation for REAL images:
    real = df[df["label"] == 0]
    ai = df[df["label"] == 1]
    summary["real_image_propagation"] = {
        "n_real": int(len(real)),
        "n_level1_ai_positive": int(real["level1_is_ai"].sum()),
        "n_ai_supported": int((real["ai_origin_status"] == "ai_supported").sum()),
        "n_potential_deepfake": int((real["verdict_type"] == "deepfake").sum()),
        "n_likely_ai_generated": int((real["verdict_type"] == "ai_generated").sum()),
        "false_ai_positive_rate_level1": float(real["level1_is_ai"].mean()),
        "note": (
            "The chain to inspect is real -> level1_is_ai -> ai_supported "
            "-> deepfake. Under VisualInferentialFusion the second step is "
            "identical to the first for this cohort (no other AI-positive "
            "component ever fires here); the drop at the third step is the "
            "fraction of Level-1 false positives that also produced a face "
            "or place indicator."
        ),
    }
    summary["ai_image_missed"] = {
        "n_ai": int(len(ai)),
        "n_missed_at_level1": int((~ai["level1_is_ai"]).sum()),
        "n_ai_supported": int((ai["ai_origin_status"] == "ai_supported").sum()),
        "n_verdict_ai_generated_or_deepfake": int(
            ai["verdict_type"].isin({"ai_generated", "deepfake"}).sum()
        ),
    }

    # Coverage — how often was each Level-2 signal actually available?
    summary["evidence_coverage"] = {
        "provenance_manifest_found": int(df["provenance_available"].sum()),
        "watermark_positive_or_negative_call": int(df["watermark_available"].sum()),
        "hash_exact_match": int(df["hash_available"].sum()),
    }

    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    # Human-readable README with reproduction command.
    (args.output_dir / "README.md").write_text(
        "# Full deployed-pipeline evaluation on combined_dataset/test\n\n"
        "Descriptive end-to-end analysis of the frozen face-aware Level-1 "
        "rule at `theta_v = 0.03173401206731796` together with Level-2 "
        "evidence integration and the conditional Level-3 deepfake stage, "
        "on the entire held-out `combined_dataset/test` partition.\n\n"
        "This is NOT an external validation. Every image in this cohort "
        "was drawn from `julienlucas`, `ntire` or `deepfakejudge` and "
        "80/10/10 split at seed 42 by `build_combined_dataset.py`; C2PA / "
        "TrustMark / SHA-256 evidence is expected to be near-uniformly "
        "inconclusive here by construction.\n\n"
        "## Reproduction\n\n"
        "```bash\n"
        "python -m src.genai_detection.evaluation.full_test_pipeline_evaluation\n"
        "```\n\n"
        "Adjust `--limit` for a quick smoke run.\n",
        encoding="utf-8",
    )

    print(f"\nDONE. rows={n_written} err={n_error} wall={wall_seconds:.1f}s")
    print(f"CSV -> {csv_path}")
    print(f"summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
