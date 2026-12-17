# Frozen-threshold evaluation

Reads the validation-selected `theta_v` from the calibration run and
evaluates the face-aware effective visual score on both the
`combined_dataset/test` in-distribution split and the CommunityForensics-Eval
external cohort. Threshold selection is DELIBERATELY not performed here.

## Reproduction

```bash
python -m src.genai_detection.evaluation.visual_threshold_calibration_validation
python -m src.genai_detection.evaluation.visual_frozen_threshold_evaluation
```

CF-Eval was previously used for backbone selection (`run_07`); its use for
frozen-threshold evaluation is documented and does not include any threshold
re-tuning.
