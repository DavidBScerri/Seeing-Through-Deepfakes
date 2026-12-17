# Visual-classifier robustness — outputs

Regenerated on every run of `python -m src.genai_detection.evaluation.visual_classifier_robustness`.

## Files

- `detailed_results.csv` — one row per (image, transformation). Columns: sample_id, ground_truth (0=real, 1=AI), transformation, params_json, baseline_ai_prob, transformed_ai_prob, ai_prob_delta, baseline_pred, transformed_pred, classification_changed, flip_direction, runtime_seconds.
- `summary_results.json` — per-transformation metrics: accuracy, precision, recall, F1, ROC-AUC, mean/median ΔP(AI), classification flip rate, flips_to_ai vs flips_to_real, plus the run's cohort size.
- `accuracy_and_flip_by_transformation.png` — bar chart with accuracy, F1 and classification flip rate; overlay of mean ΔP(AI).
- `delta_p_ai_boxplot.png` — per-image ΔP(AI) distribution per non-control transformation.

## Cohort

Balanced 50/50 real/AI images drawn from `data/visual/combined_dataset_dedup_v1/test` (in-distribution combined_dataset test split). Sample size and seed are recorded in `summary_results.json → run`.

## Reproduction

```bash
python -m src.genai_detection.evaluation.visual_classifier_robustness \
  --sample-size 200 --seed 42
```
