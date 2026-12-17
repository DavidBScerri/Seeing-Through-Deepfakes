# Visual threshold calibration — validation-only

Selects the MSc-canonical Level-1 threshold `theta_v` used by
`VisualInferentialFusion`, on the `combined_dataset/validation` split only.

## Reproduction

```bash
python -m src.genai_detection.evaluation.visual_threshold_calibration_validation \
    --split-dir data/visual/combined_dataset/validation \
    --output-dir outputs/visual_threshold_calibration_validation \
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
