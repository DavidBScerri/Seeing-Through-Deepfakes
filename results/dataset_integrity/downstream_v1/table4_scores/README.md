# Per-image scores behind Table 4

Searched the original project (read only, all result files outside `data/`) on
17 December 2026 for files with a label column and a per-image AI score.

| Table 4 row | Internal test | Community Forensics |
|---|---|---|
| Base ViT | not found | not found |
| Stage 1 fine-tuned ViT | not found | not found |
| Stage 2A fine-tuned ViT | not found | not found |
| CF-384 | `internal_test/` (3,462) | `community_forensics/` (1,577) |

For the ViT rows only aggregate metrics, plots and weights were found. Nothing
was regenerated.

The two CF-384 files are copies of later evaluation outputs (September 2026),
not files written by the original backbone comparison (`run_07`, July 2026).
Use column `p_v_whole`, the whole-image score. At the 0.55 threshold of
`run_07` it gives that run's exact confusion matrices:

| Cohort | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Internal test | 1570 | 162 | 739 | 991 |
| Community Forensics | 484 | 5 | 90 | 998 |

**Rounding:** the internal-test file stores 4 decimals, so its AUC is 0.8175
instead of 0.8218. For AUC use column `whole_prob` in
`../../recalibration_v1/scores_original_test/detailed_scores.csv` (full
precision, rescored on 17 December 2026), which gives `run_07`'s AUC exactly:
0.8217624050514624.

Not copied: `outputs/cf_eval_frozen_msc_revised.at256mib/` has CF-384 scores for
1,499 images, which is a different cohort from Table 4.
