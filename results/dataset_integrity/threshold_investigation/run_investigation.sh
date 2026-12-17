#!/usr/bin/env bash
# Exact command that produced this folder (run from the repository root).
set -euo pipefail
O=results/dataset_integrity/threshold_investigation
R=results/dataset_integrity/recalibration_v1
python -m src.genai_detection.dataset_integrity.threshold_reproducibility \
  --manifest results/dataset_integrity/manifest_original.csv \
  --revised-manifest results/dataset_integrity/revised_split_v1/revised_split_manifest.csv \
  --orig-label-cache $O/inputs/original_validation_labels_cache.json \
  --orig-cal-scores $O/inputs/original_calibration_detailed_scores_sept2026.csv \
  --repro-cal-scores $R/repro_original_calibration_validation/detailed_scores.csv \
  --orig-test-scores $R/scores_original_test/detailed_scores.csv \
  --rev-cal-scores $R/visual_threshold_calibration_validation/detailed_scores.csv \
  --rev-test-scores $R/scores_revised_test/detailed_scores.csv \
  --rev-test-summary $R/visual_frozen_threshold_evaluation/summary_results.json \
  --output-dir $O
