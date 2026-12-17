# Landmark-retrieval threshold calibration — outputs

Regenerated on every run of `python -m src.deepfake_detection.landmark_calibration`.

## Files

- `detailed_results.csv` — one row per (cohort, sample, winning_label, mean_cosine, top_k).
- `summary_results.json` — distribution statistics per cohort, ROC-AUC, threshold grid, Youden's-J optimum, current-threshold report, plain-English interpretation.
- `threshold_grid.csv` — TPR/FPR/Youden's J at each of [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7].
- `score_distributions.png` — overlaid histograms of the winning-label mean cosine per cohort, with the current threshold (0.5) marked.
- `roc_landmark_vs_non_landmark.png` — ROC of the "is-landmark" binary discrimination task on this cohort.

## Cohorts

- **known_landmark** — subset of `zguo0525/google-landmarks-v2-mini` (the same dataset the committed FAISS index was built from). These images are in the index, so this cohort measures the index's ability to match a query drawn from the underlying reference distribution — an upper bound on retrieval accuracy.
- **non_landmark** — real photos from `data/visual/combined_dataset/test`. Small residual landmark-adjacency is possible (a real photo may happen to depict a Google-Landmarks class) and is reported as a false-positive count in the threshold table.

## What this experiment does NOT do

- Does not modify the 0.5 cosine threshold in `src/deepfake_detection/deepfake_classifier.py`. Any change is a deliberate decision for David and must be reported in the write-up.
- Does not claim that the landmark-retrieval score is a calibrated probability. It is a mean top-k cosine.
- Does not evaluate whether a matched landmark image is AI-generated. That is a separate question answered elsewhere in the pipeline.
