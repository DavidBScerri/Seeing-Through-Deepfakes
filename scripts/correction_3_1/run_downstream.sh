#!/usr/bin/env bash
# Correction 3.1 / 5.1: downstream reruns at the frozen revised theta_v.
#
# theta_v = config.VISUAL_DECISION_THRESHOLD = 0.8790642619132996 (selected
# on the full revised validation partition; frozen by David 2026-12-17).
# Nothing here selects a threshold. Separate thresholds are NOT changed:
# the landmark indicator threshold (0.50, deepfake_classifier.py) and the
# legacy weighted-average WA_DECISION_THRESHOLD (0.16) stay as they are.
#
# Run from the repository root in the project's model environment
# (torch, timm, transformers, opencv, faiss, trustmark, c2pa-python).
# Writes only to new output folders; historical outputs are not touched.
set -euo pipefail
STEP="${1:-all}"
DEDUP=data/visual/combined_dataset_dedup_v1
OUT=outputs/correction_3_1_downstream
mkdir -p "$OUT"
python - <<'PY'
from src.genai_detection.integration_pipeline import config
assert config.VISUAL_DECISION_THRESHOLD == 0.8790642619132996, config.VISUAL_DECISION_THRESHOLD
print("theta_v", config.VISUAL_DECISION_THRESHOLD)
PY
run() { [[ "$STEP" == all || "$STEP" == "$1" ]]; }

# E1: whole-image CF-384 robustness, 200 balanced images (strided, seed 42)
# from the hash-disjoint revised TEST partition (was: original test, 52/200
# of which were 25x-repeated images also present in train).
if run e1; then
  python -m src.genai_detection.evaluation.visual_classifier_robustness \
    --split-dir "$DEDUP/test" --sample-size 200 --seed 42 \
    --output-dir "$OUT/e1_visual_robustness"
fi

# E4: landmark indicator. theta_v plays no part. Only the 100 non-landmark
# real controls change: drawn from the revised test partition instead of the
# original one (24/100 of the original controls were 25x-repeated images).
# The 0.50 indicator threshold is evaluated, not changed.
if run e4; then
  python -m src.deepfake_detection.landmark_calibration \
    --split-dir "$DEDUP/test" --n-known 100 --n-non-landmark 100 \
    --output-dir "$OUT/e4_landmark_calibration"
fi

# E6: 12-image worked example through the deployed pipeline (app path,
# reads config.VISUAL_DECISION_THRESHOLD).
if run e6; then
  python -m src.genai_detection.evaluation.bulk_evaluation_runner \
    --sample-dir data/sample_images --run-name run_05_correction_3_1 \
    --output-csv "$OUT/e6_bulk_evaluation/results.csv" \
    --summary-json "$OUT/e6_bulk_evaluation/summary.json"
fi

# E7: controlled Level 2 policy scenarios (I+ fixture now 0.95, I- 0.02).
if run e7; then
  python -m src.genai_detection.evaluation.e7_integration_scenarios \
    --out-dir "$OUT/e7_integration_scenarios" --fail-on-mismatch
fi
