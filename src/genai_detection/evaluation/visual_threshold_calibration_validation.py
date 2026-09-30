"""
Visual-classifier threshold calibration on the combined_dataset VALIDATION
split — MSc-canonical corrective pass (David, 2026-09-20).

Rationale
=========

The previous canonical fused-decision threshold (``config.WA_DECISION_THRESHOLD
= 0.16``) was chosen on cohorts drawn from ``combined_dataset/test`` and from
the CommunityForensics-Eval external cohort. Test / evaluation data therefore
influenced threshold selection — a methodological weakness. This runner
corrects that: ``theta_v`` is selected on the **validation** split of
``combined_dataset`` only, then evaluated (never re-tuned) on the test split
and on the CF-Eval external cohort by
``visual_frozen_threshold_evaluation.py``.

Deployed-scoring parity
=======================

The score used for calibration is the **exact score deployed at canonical
Level 1** — the face-aware effective visual score::

    P_v*(AI) = max(P_v(whole), P_v(face_crop))

when a valid face crop exists (YuNet confidence ≥ 0.75 per
``DeepfakeClassifier.predict_face``), otherwise ``P_v*(AI) = P_v(whole)``.
Calibrating on the whole-image score alone would select a threshold that
does not match deployment; the corrective pass explicitly disallows that.

Selection rule
==============

* **Criterion:** maximise Youden's J = TPR − FPR on the validation cohort.
  Full-precision scores are used; the effective score is NOT rounded before
  the sweep.
* **Grid:** every distinct effective-score value observed in the cohort,
  plus 0.0 and 1.0 as endpoints. This gives an exact ROC-optimum for the
  finite sample (any coarser grid throws away information).
* **Tie-break:** on an exact tie in maximum J, pick the HIGHER threshold.
  Higher thresholds are more conservative (fewer false AI-positives) and the
  extra strictness is what the ambiguity earns.
* **Report:** Youden's J, F1 and accuracy are recorded at ``theta_v`` and
  across a coarser 0.01-spaced grid for the summary CSV, but they are NOT
  averaged into an ad-hoc multi-metric objective.

Output layout
=============

Writes into ``outputs/visual_threshold_calibration_validation/``:

* ``detailed_scores.csv`` — per-image: index, ground truth, whole-image
  score, face-crop-qualifying flag, face-crop score, effective score.
* ``threshold_grid.csv`` — 0.01-spaced grid of TPR/FPR/J/F1/accuracy for a
  human-readable audit trail.
* ``summary_results.json`` — dataset/split, cohort size, seed, model,
  scoring rule, selection criterion, tie-break, RAW selected theta_v, and
  the metrics achieved at theta_v on validation only.
* ``README.md`` — reproduction command.
* ``roc_curve.png`` — the validation ROC, threshold marker.

Test / external cohorts are DELIBERATELY not consulted here.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from src import PROJECT_ROOT
from src.genai_detection.integration_pipeline import config as _pipeline_config
from src.genai_detection.integration_pipeline.fusion import crop_face_region
from src.genai_detection.visual_module.evaluation import iter_split_images
from src.genai_detection.visual_module.visual_classifier import (
    COMMFOR_MODEL_384,
    CommunityForensicsClassifier,
)


DEFAULT_SPLIT_DIR = PROJECT_ROOT / "data" / "visual" / "combined_dataset" / "validation"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "visual_threshold_calibration_validation"

LABEL_AI = 1
LABEL_REAL = 0

# YuNet score threshold used inside DeepfakeClassifier.predict_face. Kept in
# lockstep with the deployed value so the effective score in this calibration
# uses exactly the same face-crop qualifier as the app.
YUNET_MIN_FACE_SCORE = 0.75
FACE_PADDING = 0.30  # matches config.FACE_PADDING


@dataclass
class Sample:
    """One row in the validation-cohort scoring table."""

    index: int          # streaming order in the shard iteration
    label: int          # 0 == real, 1 == AI
    whole_prob: float
    face_qualified: bool
    face_prob: float | None
    effective_prob: float


# ---------------------------------------------------------------------------
# YuNet face detection — call OpenCV's FaceDetectorYN directly rather than
# through DeepfakeClassifier to keep this runner independent of the FAISS
# landmark index (which is not needed here and takes ~60 MB / 15 s to load).
# ---------------------------------------------------------------------------


def _make_yunet():
    import cv2

    from src.deepfake_detection.deepfake_classifier import _get_yunet_model_path

    return cv2.FaceDetectorYN.create(
        model=_get_yunet_model_path(),
        config="",
        input_size=(320, 320),
        score_threshold=0.5,
        nms_threshold=0.3,
        top_k=5000,
    )


def _detect_face_bbox(yunet, pil_image: Image.Image) -> tuple[list[float] | None, float]:
    """Returns (bbox_xyxy or None, best_score). Matches DeepfakeClassifier.predict_face."""
    import cv2

    img_rgb = np.array(pil_image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    yunet.setInputSize((w, h))
    _, faces = yunet.detect(img_bgr)
    if faces is None or len(faces) == 0:
        return None, 0.0
    scores = faces[:, 14]
    idx = int(np.argmax(scores))
    best = float(np.clip(scores[idx], 0.0001, 0.9999))
    if best < YUNET_MIN_FACE_SCORE:
        return None, best
    fx, fy, fw, fh = faces[idx][:4]
    bbox = [float(fx), float(fy), float(fx + fw), float(fy + fh)]
    return bbox, best


# ---------------------------------------------------------------------------
# Cohort scoring
# ---------------------------------------------------------------------------


def _iter_validation(split_dir: Path, max_images: int | None = None):
    """Yield (index, pil_image, label) from the validation split."""
    for i, (img, label) in enumerate(iter_split_images(str(split_dir))):
        if max_images is not None and i >= max_images:
            return
        yield i, img, int(label)


def _iter_split_labels_fast(split_dir: Path):
    """Yield (streaming_index, label) reading ONLY the label column.

    Avoids decoding every image blob just to know the class — 100x faster
    than ``iter_split_images`` and enough for cohort selection.
    """
    import json as _json
    import os as _os
    import pyarrow as _pa

    state_path = _os.path.join(str(split_dir), "state.json")
    if _os.path.exists(state_path):
        with open(state_path) as fh:
            shards = [entry["filename"] for entry in _json.load(fh)["_data_files"]]
    else:
        shards = sorted(
            f for f in _os.listdir(str(split_dir))
            if f.endswith(".arrow") and not f.startswith("cache-")
        )
    idx = 0
    for shard in shards:
        with _pa.memory_map(_os.path.join(str(split_dir), shard)) as src:
            reader = _pa.ipc.open_stream(src)
            for batch in reader:
                for label in batch.column("label").to_pylist():
                    yield idx, int(label)
                    idx += 1


def _split_labels_with_cache(split_dir: Path) -> list[tuple[int, int]]:
    """Return [(index, label), ...] using a JSON cache next to the split.

    The label pass over the arrow shards costs single-digit minutes on this
    iCloud-backed disk (paging in ~4.5 GB of shards batch-by-batch), so we
    cache the answer after the first run. The cache is invalidated by any
    change to the shard filenames or their sizes.
    """
    cache_path = split_dir / ".labels_cache.json"
    signature = {}
    for shard in sorted(split_dir.glob("data-*.arrow")):
        signature[shard.name] = shard.stat().st_size

    if cache_path.exists():
        try:
            existing = json.loads(cache_path.read_text())
            if existing.get("signature") == signature:
                return [(int(i), int(l)) for i, l in existing["labels"]]
        except Exception:
            pass  # rebuild

    print(
        f"  no valid label cache at {cache_path}; scanning shards "
        f"(first pass will page in ~{sum(signature.values()) // 1024 // 1024} MB)..."
    )
    labels: list[tuple[int, int]] = []
    started = time.perf_counter()
    for i, label in _iter_split_labels_fast(split_dir):
        labels.append((i, label))
        if len(labels) % 500 == 0:
            print(f"    scanned {len(labels)} labels ({time.perf_counter() - started:.0f}s)")
    print(f"  scanned {len(labels)} labels in {time.perf_counter() - started:.0f}s")

    try:
        cache_path.write_text(json.dumps({"signature": signature, "labels": labels}))
        print(f"  cached labels to {cache_path}")
    except Exception as exc:
        print(f"  could not write label cache ({exc}); will rescan next time")
    return labels


def _balanced_indices(split_dir: Path, per_class: int, seed: int) -> set[int]:
    """Return a deterministic balanced index-set for the validation split.

    Reads only the label column (cheap on cached shards) and picks a
    deterministic seed-shuffled per-class subset. Used when the caller
    requests a capped cohort rather than the full validation split.
    """
    reals: list[int] = []
    ais: list[int] = []
    for i, label in _split_labels_with_cache(split_dir):
        (ais if label == LABEL_AI else reals).append(i)
    if len(reals) < per_class or len(ais) < per_class:
        raise RuntimeError(
            f"Not enough validation images for balanced sample: reals={len(reals)}, "
            f"ai={len(ais)}, need {per_class} each."
        )
    rng = np.random.default_rng(seed)
    reals_pick = rng.choice(reals, size=per_class, replace=False)
    ais_pick = rng.choice(ais, size=per_class, replace=False)
    return set(int(x) for x in reals_pick.tolist() + ais_pick.tolist())


def _score_cohort(
    classifier: CommunityForensicsClassifier,
    yunet,
    split_dir: Path,
    keep_indices: set[int] | None,
    progress_every: int = 100,
) -> list[Sample]:
    """Iterate the validation split; score every image (or only kept indices)
    on the whole image and on any qualifying face crop; record per-image row.
    """
    samples: list[Sample] = []
    started = time.perf_counter()
    scanned = 0
    for i, img, label in _iter_validation(split_dir):
        if keep_indices is not None and i not in keep_indices:
            continue
        pil = img if img.mode == "RGB" else img.convert("RGB")
        whole = float(classifier.ai_probabilities([pil])[0])

        bbox, _face_score = _detect_face_bbox(yunet, pil)
        face_qualified = bbox is not None
        face_prob: float | None = None
        if face_qualified:
            cropped = crop_face_region(pil, bbox, padding=FACE_PADDING)
            face_prob = float(classifier.ai_probabilities([cropped])[0])
            effective = max(whole, face_prob)
        else:
            effective = whole

        samples.append(
            Sample(
                index=i,
                label=label,
                whole_prob=whole,
                face_qualified=face_qualified,
                face_prob=face_prob,
                effective_prob=effective,
            )
        )
        scanned += 1
        if progress_every and scanned % progress_every == 0:
            elapsed = time.perf_counter() - started
            rate = scanned / elapsed if elapsed else 0
            print(
                f"  scored {scanned} (rate {rate:.1f}/s, elapsed {elapsed:.0f}s)",
                flush=True,
            )

    return samples


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------


def _select_theta_youden(samples: list[Sample]) -> dict:
    """Sweep every distinct effective-score value + endpoints; pick argmax J.

    On an exact J-tie, take the HIGHER threshold. Returns a summary dict.
    """
    from sklearn.metrics import roc_auc_score

    scores = np.asarray([s.effective_prob for s in samples], dtype=float)
    labels = np.asarray([s.label for s in samples], dtype=int)

    # Distinct thresholds — sorted ASC. Include 0.0 / 1.0 endpoints so the
    # ROC is well-defined even if the observed range is narrow.
    candidates = sorted(set(scores.tolist()) | {0.0, 1.0})

    def metrics_at(t: float) -> dict:
        preds = (scores >= t).astype(int)
        tp = int(((preds == 1) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum())
        p, n = tp + fn, fp + tn
        tpr = tp / p if p else 0.0
        fpr = fp / n if n else 0.0
        specificity = tn / n if n else 0.0
        acc = (tp + tn) / (p + n) if (p + n) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tpr
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return {
            "threshold": float(t),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "tpr": tpr, "fpr": fpr,
            "specificity": specificity,
            "accuracy": acc, "precision": precision, "recall": recall,
            "f1": f1,
            "j": tpr - fpr,
        }

    per_candidate = [metrics_at(t) for t in candidates]
    best_j = max(m["j"] for m in per_candidate)
    # HIGHER threshold on tie.
    ties = [m for m in per_candidate if m["j"] == best_j]
    chosen = max(ties, key=lambda m: m["threshold"])

    return {
        "candidates_scanned": len(candidates),
        "auc": (
            float(roc_auc_score(labels, scores))
            if len(set(labels.tolist())) > 1
            else None
        ),
        "chosen": chosen,
        "tie_count": len(ties),
        "per_candidate_at_max_j": ties,
    }


def _threshold_grid(samples: list[Sample], step: float = 0.01) -> list[dict]:
    """Compute per-threshold metrics on a fixed 0.01-spaced grid for a
    human-readable audit trail; unrelated to the raw ROC selection above.
    """
    scores = np.asarray([s.effective_prob for s in samples], dtype=float)
    labels = np.asarray([s.label for s in samples], dtype=int)

    rows = []
    for i in range(int(1.0 / step) + 1):
        t = round(i * step, 6)
        preds = (scores >= t).astype(int)
        tp = int(((preds == 1) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum())
        p, n = tp + fn, fp + tn
        tpr = tp / p if p else 0.0
        fpr = fp / n if n else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tpr
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        rows.append({
            "threshold": t, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "tpr": tpr, "fpr": fpr, "accuracy": (tp + tn) / (p + n) if (p + n) else 0.0,
            "precision": precision, "recall": recall, "f1": f1, "j": tpr - fpr,
        })
    return rows


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def _write_scores_csv(samples: list[Sample], path: Path) -> None:
    cols = ["index", "label", "whole_prob", "face_qualified", "face_prob", "effective_prob"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for s in samples:
            w.writerow({
                "index": s.index,
                "label": s.label,
                "whole_prob": s.whole_prob,
                "face_qualified": int(s.face_qualified),
                "face_prob": "" if s.face_prob is None else s.face_prob,
                "effective_prob": s.effective_prob,
            })


def _write_grid_csv(rows: list[dict], path: Path) -> None:
    cols = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _plot_roc(samples: list[Sample], theta_v: float, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve, roc_auc_score
    except Exception as exc:  # pragma: no cover
        print(f"  [plot] failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return

    scores = np.asarray([s.effective_prob for s in samples], dtype=float)
    labels = np.asarray([s.label for s in samples], dtype=int)
    if len(set(labels.tolist())) < 2:
        return
    fpr, tpr, _ = roc_curve(labels, scores)
    auc = roc_auc_score(labels, scores)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, label=f"CF-384 face-aware effective (AUC {auc:.3f})", color="#4c72b0")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Chance")

    # Mark theta_v
    preds = (scores >= theta_v).astype(int)
    tp = ((preds == 1) & (labels == 1)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    tn = ((preds == 0) & (labels == 0)).sum()
    tpr_at = tp / (tp + fn) if (tp + fn) else 0.0
    fpr_at = fp / (fp + tn) if (fp + tn) else 0.0
    ax.plot([fpr_at], [tpr_at], "o", color="#c44e52", markersize=8,
            label=f"θ_v = {theta_v:.4f} (TPR {tpr_at:.3f}, FPR {fpr_at:.3f})")

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Validation ROC — face-aware visual inferential score")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


README_TEMPLATE = """# Visual threshold calibration — validation-only

Selects the MSc-canonical Level-1 threshold `theta_v` used by
`VisualInferentialFusion`, on the `combined_dataset/validation` split only.

## Reproduction

```bash
python -m src.genai_detection.evaluation.visual_threshold_calibration_validation \\
    --split-dir data/visual/combined_dataset/validation \\
    --output-dir outputs/visual_threshold_calibration_validation \\
    --seed 42
```

## Scoring rule

For every validation image the runner records:

* whole-image CF-384 score,
* YuNet face detection (≥ 0.75 confidence gate — matches the deployed
  `DeepfakeClassifier.predict_face`),
* 30% padded face crop where applicable,
* face-crop CF-384 score if applicable,
* `effective_prob = max(whole, face_crop)` if a crop was scored, else
  `effective_prob = whole`.

## Selection rule

`theta_v` = argmax over distinct effective-score values of Youden's J
= TPR − FPR. Ties are broken by taking the HIGHER threshold.

**Test and CF-Eval external cohorts are DELIBERATELY not consulted for
threshold selection.** They are evaluated (never re-tuned) by
`visual_frozen_threshold_evaluation.py` afterwards.
"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.genai_detection.evaluation.visual_threshold_calibration_validation",
        description=(
            "Validation-only calibration of the MSc-canonical visual "
            "inferential decision threshold theta_v."
        ),
    )
    p.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--model-id", type=str, default=COMMFOR_MODEL_384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help=(
            "Cap the per-class sample size (deterministic balanced pick with the "
            "given seed). Omit for the full validation split — the corrective "
            "pass prefers that when feasible; this is the engineering-limitation "
            "fallback."
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading visual classifier: {args.model_id}")
    classifier = CommunityForensicsClassifier(repo_id=args.model_id)
    yunet = _make_yunet()

    keep = None
    if args.max_per_class is not None:
        print(
            f"Selecting deterministic balanced cohort ({args.max_per_class} per class, "
            f"seed {args.seed})..."
        )
        keep = _balanced_indices(args.split_dir, args.max_per_class, args.seed)
        print(f"  cohort size (both classes combined): {len(keep)}")

    print(f"Scoring {args.split_dir} on {args.model_id} (CF-384 + YuNet face crop)...")
    t0 = time.perf_counter()
    samples = _score_cohort(classifier, yunet, args.split_dir, keep)
    scoring_seconds = time.perf_counter() - t0

    n_real = sum(1 for s in samples if s.label == LABEL_REAL)
    n_ai = sum(1 for s in samples if s.label == LABEL_AI)
    n_face = sum(1 for s in samples if s.face_qualified)
    print(
        f"  scored {len(samples)} images "
        f"({n_real} real / {n_ai} AI, {n_face} with qualifying face crop) "
        f"in {scoring_seconds:.0f}s"
    )
    if n_real == 0 or n_ai == 0:
        print("ERROR: validation cohort must contain both classes.", file=sys.stderr)
        return 2

    print("Selecting theta_v (Youden's J, tie-break: higher threshold)...")
    selection = _select_theta_youden(samples)
    theta_v = selection["chosen"]["threshold"]
    print(f"  theta_v = {theta_v}")
    print(
        f"  metrics @ theta_v: acc {selection['chosen']['accuracy']:.4f}, "
        f"prec {selection['chosen']['precision']:.4f}, rec {selection['chosen']['recall']:.4f}, "
        f"F1 {selection['chosen']['f1']:.4f}, TPR {selection['chosen']['tpr']:.4f}, "
        f"FPR {selection['chosen']['fpr']:.4f}, J {selection['chosen']['j']:.4f}"
    )

    print("Computing 0.01-grid audit trail...")
    grid = _threshold_grid(samples, step=0.01)

    print("Writing outputs...")
    _write_scores_csv(samples, args.output_dir / "detailed_scores.csv")
    _write_grid_csv(grid, args.output_dir / "threshold_grid.csv")
    _plot_roc(samples, theta_v, args.output_dir / "roc_curve.png")

    summary = {
        "dataset": "combined_dataset",
        "split": "validation",
        "split_dir": str(args.split_dir),
        "cohort": {
            "n_total": len(samples),
            "n_real": n_real,
            "n_ai": n_ai,
            "n_with_face_crop": n_face,
            "max_per_class": args.max_per_class,
            "seed": args.seed,
            "sampling": (
                "full validation split (no cap applied)"
                if args.max_per_class is None
                else f"deterministic balanced stratified sample ({args.max_per_class}/class, seed {args.seed})"
            ),
        },
        "model": {
            "backbone_id": args.model_id,
            "face_detector": "OpenCV FaceDetectorYN (YuNet 2023-mar)",
            "yunet_min_face_score": YUNET_MIN_FACE_SCORE,
            "face_padding": FACE_PADDING,
        },
        "scoring_rule": (
            "face-aware effective P(AI): max(P_v(whole), P_v(face_crop)) when "
            "a face crop qualifies at YuNet >= 0.75, otherwise P_v(whole)."
        ),
        "selection_criterion": "argmax Youden's J = TPR - FPR over all distinct effective scores",
        "tie_break": "on exact J-tie, choose the HIGHER threshold",
        "raw_selected_theta_v": theta_v,
        "candidates_scanned": selection["candidates_scanned"],
        "tie_count_at_max_j": selection["tie_count"],
        "validation_metrics_at_theta_v": {
            k: selection["chosen"][k]
            for k in [
                "threshold", "tp", "fp", "tn", "fn",
                "tpr", "fpr", "specificity",
                "accuracy", "precision", "recall", "f1", "j",
            ]
        },
        "roc_auc_validation": selection["auc"],
        "scoring_seconds": scoring_seconds,
        "provenance_statement": (
            "theta_v was selected on combined_dataset/validation only. The test "
            "split and the CommunityForensics-Eval external cohort were NOT "
            "consulted for threshold selection. CommunityForensics-Eval was "
            "used earlier for backbone selection (see run_07 in "
            "src/genai_detection/visual_module/outputs/) — that is a separate, "
            "documented use."
        ),
    }
    (args.output_dir / "summary_results.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output_dir / "README.md").write_text(README_TEMPLATE, encoding="utf-8")

    print(f"\ntheta_v = {theta_v}")
    print(f"outputs -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
