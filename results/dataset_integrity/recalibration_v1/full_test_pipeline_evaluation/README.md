# Full deployed-pipeline evaluation on combined_dataset/test

Descriptive end-to-end analysis of the frozen face-aware Level-1 rule at `theta_v = 0.03173401206731796` together with Level-2 evidence integration and the conditional Level-3 deepfake stage, on the entire held-out `combined_dataset/test` partition.

This is NOT an external validation. Every image in this cohort was drawn from `julienlucas`, `ntire` or `deepfakejudge` and 80/10/10 split at seed 42 by `build_combined_dataset.py`; C2PA / TrustMark / SHA-256 evidence is expected to be near-uniformly inconclusive here by construction.

## Reproduction

```bash
python -m src.genai_detection.evaluation.full_test_pipeline_evaluation
```

Adjust `--limit` for a quick smoke run.
