#!/usr/bin/env bash
# Examiner correction 3.1 — dataset integrity and Level 1 threshold recalibration.
#
# Run from the repository root, in the project's usual Python environment
# (the one with torch / transformers / timm / opencv / datasets installed),
# on the machine that holds data/visual/combined_dataset. All three
# combined_dataset splits must be downloaded locally (in Finder: right-click
# data/visual/combined_dataset → Download Now).
#
# Nothing under data/visual/combined_dataset or the existing outputs/ folders
# is modified. New artefacts go to:
#   results/dataset_integrity/                 (committed: manifests, audit)
#   data/visual/combined_dataset_dedup_v1/     (git-ignored: revised splits)
#   outputs/*_dedup_v1/                        (git-ignored: new model runs)
#
# Steps 1–3 need no model and take minutes. Steps 4–7 run CF-384 (MPS/CUDA
# recommended) and step 7 needs Hugging Face access to the CF eval shards.
#
# Usage:  bash scripts/correction_3_1/run_all.sh [from_step]
set -euo pipefail

FROM_STEP="${1:-1}"
SEED=42
DATA=data/visual/combined_dataset
RES=results/dataset_integrity
REV=$RES/revised_split_v1
DEDUP=data/visual/combined_dataset_dedup_v1
HIST_THETA=0.03173401206731796
CAL_OUT=outputs/visual_threshold_calibration_validation_dedup_v1
FROZEN_OUT=outputs/visual_frozen_threshold_evaluation_dedup_v1
CF_OUT=outputs/cf_eval_frozen_dedup_v1
FULL_OUT=outputs/full_test_pipeline_evaluation_dedup_v1

step() { [ "$1" -ge "$FROM_STEP" ]; }

# 1. SHA-256 manifest of every stored image (resumable, read-only).
if step 1; then
  python -m src.genai_detection.dataset_integrity.hash_manifest \
    --data-root "$DATA" --splits train validation test --output-dir "$RES"
fi

# 2. Duplicate audit + exposure of the historical calibration sample and test run.
if step 2; then
  python -m src.genai_detection.dataset_integrity.duplicate_audit \
    --manifest "$RES/manifest_original.csv" \
    --calibration-scores outputs/visual_threshold_calibration_validation/detailed_scores.csv \
    --test-results outputs/full_test_pipeline_evaluation/per_image_results.csv \
    --theta-v "$HIST_THETA" \
    --output-dir "$RES"
fi

# 3. Image-disjoint stratified re-split (80/10/10, seed 42) + mapping files.
if step 3; then
  python -m src.genai_detection.dataset_integrity.resplit \
    --manifest "$RES/manifest_original.csv" --output-dir "$REV" --seed "$SEED"
fi

# 4. Materialise the revised validation and test partitions (~9 GB).
#    Add "train" only if the historical ViT comparator is to be retrained.
if step 4; then
  python -m src.genai_detection.dataset_integrity.materialise_revised_split \
    --revised-manifest "$REV/revised_split_manifest.csv" \
    --data-root "$DATA" --output-root "$DEDUP" --splits validation test
fi

# 5. Re-select theta_v on the FULL revised validation partition only
#    (same face-aware score, Youden's J, higher threshold on ties).
if step 5; then
  python -m src.genai_detection.evaluation.visual_threshold_calibration_validation \
    --split-dir "$DEDUP/validation" --output-dir "$CAL_OUT" --seed "$SEED"
fi

# 6. Evaluate once, at the frozen revised theta_v, on the revised test partition.
if step 6; then
  python -m src.genai_detection.evaluation.visual_frozen_threshold_evaluation \
    --calibration-json "$CAL_OUT/summary_results.json" \
    --test-split-dir "$DEDUP/test" --output-dir "$FROZEN_OUT" --skip-cf-eval
fi

# 7. Re-evaluate the (unchanged) Community Forensics cohort at the revised theta_v,
#    and rerun the full three-level pipeline on the revised test partition.
if step 7; then
  python -m src.genai_detection.evaluation.cf_eval_frozen_only \
    --calibration-json "$CAL_OUT/summary_results.json" --output-dir "$CF_OUT"
  NEW_THETA=$(python -c "import json;print(json.load(open('$CAL_OUT/summary_results.json'))['raw_selected_theta_v'])")
  python -m src.genai_detection.evaluation.full_test_pipeline_evaluation \
    --test-split-dir "$DEDUP/test" --theta-v "$NEW_THETA" --output-dir "$FULL_OUT"
fi

# 8. Original-vs-revised comparison tables for the dissertation.
if step 8; then
  python -m src.genai_detection.dataset_integrity.summarise_recalibration \
    --revised-manifest "$REV/revised_split_manifest.csv" \
    --historical-calibration outputs/visual_threshold_calibration_validation/summary_results.json \
    --historical-test outputs/visual_frozen_threshold_evaluation/summary_results.json \
    --historical-cf outputs/cf_eval_frozen_msc_revised/summary_results.json \
    --revised-calibration "$CAL_OUT/summary_results.json" \
    --revised-calibration-scores "$CAL_OUT/detailed_scores.csv" \
    --revised-test "$FROZEN_OUT/summary_results.json" \
    --revised-cf "$CF_OUT/summary_results.json" \
    --revised-full-pipeline "$FULL_OUT/per_image_results.csv" \
    --output "$RES/recalibration_comparison.md"
fi
