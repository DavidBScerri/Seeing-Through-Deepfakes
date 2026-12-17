# Corrections 3.1 and 5.1: dataset integrity and threshold reproducibility

Date: 17 December 2026. Branch `claude/project-thread-diwprz`.

None of the original datasets or historical outputs were modified. Every figure
below comes from a file in `results/dataset_integrity/`, and the command that
produced it is listed in section 10.

## 1. What was read

* Dissertation, Chapter 3 (3.1 to 3.7) and Chapter 4 (4.1 to 4.6), with
  particular attention to 3.2, 3.3.1, 3.6.1, 3.7, 4.1.1 (Tables 4 and 5,
  Figure 9) and 4.6.
* The original code:
  * `build_combined_dataset.py`: DeepfakeJudge metadata records taken without
    de-duplication, then a balanced 80/10/10 split with seed 42;
  * `visual_threshold_calibration_validation.py`: 500 + 500 sample, seed 42,
    Youden's J with the higher threshold on an exact tie;
  * `visual_frozen_threshold_evaluation.py`, `cf_eval_frozen_only.py`,
    `full_test_pipeline_evaluation.py` and `training.py`.

## 2. Reproduction of the original threshold 0.0317

The reproduction is exact. Evidence is in
`recalibration_v1/repro_original_calibration_check.json` and in
`threshold_investigation/threshold_reproducibility.json` under `reproduction`.

| Check | Result |
|---|---|
| Sample selection re-run from the label cache (seed 42, reals drawn first) | Same 1,000 indices; labels agree with the hash manifest |
| Rescored from the raw images on the original machine (same model revision) | Maximum score difference 0.0; face decision agrees on 1,000 of 1,000 |
| Threshold re-selected from the stored scores and from the rescored ones | 0.03173401206731796 both times, identical to `config.py` |
| Counts at that threshold | TP 356, FP 105, TN 395, FN 144 (J 0.502) |

The original number was computed correctly from the data it was given. The
problem was the data.

## 3. Duplicates and overlap (point 3)

| Quantity | Value |
|---|---:|
| Original rows (train / validation / test) | 34,614 (27,690 / 3,462 / 3,462) |
| Unique SHA-256 digests | 24,976 |
| Rows in a duplicate group (digest stored more than once) | 10,070 |
| Redundant copies (rows minus unique digests) | 9,638 |
| Duplicate groups (digests stored more than once) | 432 |
| Of which stored 24 or 25 times ("repeated images") | 400 (9,998 rows) |
| Label conflicts | 0 |
| Digests present in more than one partition / in all three | 407 / 358 |
| Rows also present in another partition: train / val / test | 7,949 (28.7%) / 1,014 (29.3%) / 1,034 (29.9%) |

**Calibration sample (1,000 rows):**

* 906 unique digests.
* 322 rows have byte-identical copies in train and 300 in test.
* 567 test rows share bytes with the calibration sample.
* 319 rows are repeated images (225 digests). They are 1.6% of unique images
  but about 29% of stored rows, and 32% of the calibration sample.

The likely cause is DeepfakeJudge metadata records that point to the same
image, but this is inferred and not verified.

**Did the duplicates influence the threshold? Yes.** The deciding factor was
which images were present, not how many copies of them the sample held.

| Subset of the original 1,000 | n | Selected threshold | J |
|---|---:|---:|---:|
| All rows (original) | 1,000 | 0.0317 | 0.502 |
| One row per digest | 906 | 0.0265 | 0.483 |
| Repeated images only | 319 | 0.0003 | 0.771 |
| Repeated images removed | 681 | 0.4965 | 0.418 |

Removing extra copies inside the sample barely changes the threshold. Removing
the repeated images moves it to about 0.50. Duplication in the corpus made
these images 18 times more common in the sample than in the set of unique
images.

## 4. Why a low threshold looked right (point 4)

* **Score direction.** The score is the CF-384 face-aware P(AI). An image is
  predicted AI when its score is at or above θ, so higher scores mean more
  AI-like.
* **Which images decide between 0.0317 and 0.879.** Only images scoring in the
  band [0.0317, 0.879) are classified differently by the two thresholds. They
  count as positives at 0.0317 and as negatives at 0.879. In the original
  sample:

| Images scoring in [0.0317, 0.879) | Real (FP at 0.0317, TN at 0.879) | AI (TP at 0.0317, FN at 0.879) |
|---|---:|---:|
| Repeated images | 1 row (1 digest) | 30 rows (22 digests) |
| Everything else | 63 | 54 |

* **Repeated real images.** They score almost zero: the 95th percentile is
  0.009, against 0.996 for the other real images.
* **Repeated AI images.** About a quarter of them score between 0.0003 and
  0.15 (25th percentile 0.033).
* **The effect.** On the repeated images, lowering θ gains true positives at
  almost no false-positive cost:
  * at 0.0317: TP 129, FP 1, TN 147, FN 42;
  * at 0.879: TP 99, FP 0, TN 148, FN 72.

  On the other images, the same move gains 54 true positives but adds 63 false
  positives.

So the claim is correct in a narrow sense. AI images with low absolute scores
(0.03 to 0.15) did become true positives at θ 0.0317. That only paid off
because the repeated real images scored even lower, and those images are
over-represented.

## 5. Comparison of the three thresholds on identical data (points 5 and 6)

Full table: `threshold_investigation/threshold_comparison.csv`. Sensitivity
is labelled "Sens" and specificity "Spec". BA is balanced accuracy. Test rows
are **descriptive only** and were not used to choose anything (section 8).

| Data | Role | Dataset (n) | θ | TP | FP | TN | FN | Sens | Spec | FPR | FNR | J | BA |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | Calibration | Val sample (1,000) | 0.0317 | 356 | 105 | 395 | 144 | 0.712 | 0.790 | 0.210 | 0.288 | 0.502 | 0.751 |
| Original | Calibration | Val sample (1,000) | 0.481 | 297 | 58 | 442 | 203 | 0.594 | 0.884 | 0.116 | 0.406 | 0.478 | 0.739 |
| Original | Calibration | Val sample (1,000) | 0.879 | 272 | 41 | 459 | 228 | 0.544 | 0.918 | 0.082 | 0.456 | 0.462 | 0.731 |
| Original | Calibration | Same, repeats removed (681) | 0.0317 | 227 | 104 | 248 | 102 | 0.690 | 0.705 | 0.295 | 0.310 | 0.395 | 0.697 |
| Original | Calibration | Same, repeats removed (681) | 0.481 | 190 | 58 | 294 | 139 | 0.578 | 0.835 | 0.165 | 0.422 | 0.413 | 0.706 |
| Original | Calibration | Same, repeats removed (681) | 0.879 | 173 | 41 | 311 | 156 | 0.526 | 0.884 | 0.116 | 0.474 | 0.409 | 0.705 |
| Original | Test | Test (3,462) | 0.0317 | 1179 | 377 | 1355 | 551 | 0.682 | 0.782 | 0.218 | 0.318 | 0.464 | 0.732 |
| Original | Test | Test (3,462) | 0.481 | 1010 | 196 | 1536 | 720 | 0.584 | 0.887 | 0.113 | 0.416 | 0.471 | 0.735 |
| Original | Test | Test (3,462) | 0.879 | 918 | 124 | 1608 | 812 | 0.531 | 0.928 | 0.072 | 0.469 | 0.459 | 0.730 |
| Dedup | Calibration | Revised val, replicated sample (1,000) | 0.0317 | 310 | 137 | 363 | 190 | 0.620 | 0.726 | 0.274 | 0.380 | 0.346 | 0.673 |
| Dedup | Calibration | Revised val, replicated sample (1,000) | 0.481 | 271 | 71 | 429 | 229 | 0.542 | 0.858 | 0.142 | 0.458 | 0.400 | 0.700 |
| Dedup | Calibration | Revised val, replicated sample (1,000) | 0.879 | 248 | 51 | 449 | 252 | 0.496 | 0.898 | 0.102 | 0.504 | 0.394 | 0.697 |
| Dedup | Calibration | Revised val, full (2,498) | 0.0317 | 808 | 347 | 901 | 442 | 0.646 | 0.722 | 0.278 | 0.354 | 0.368 | 0.684 |
| Dedup | Calibration | Revised val, full (2,498) | 0.481 | 686 | 181 | 1067 | 564 | 0.549 | 0.855 | 0.145 | 0.451 | 0.404 | 0.702 |
| Dedup | Calibration | Revised val, full (2,498) | **0.879** | 626 | 114 | 1134 | 624 | 0.501 | 0.909 | 0.091 | 0.499 | **0.409** | 0.705 |
| Dedup | Test | Revised test (2,498) | 0.0317 | 834 | 340 | 908 | 416 | 0.667 | 0.728 | 0.272 | 0.333 | 0.395 | 0.697 |
| Dedup | Test | Revised test (2,498) | 0.481 | 692 | 175 | 1073 | 558 | 0.554 | 0.860 | 0.140 | 0.446 | 0.413 | 0.707 |
| Dedup | Test | Revised test (2,498) | 0.879 | 619 | 126 | 1122 | 631 | 0.495 | 0.899 | 0.101 | 0.505 | 0.394 | 0.697 |

AUC by dataset:

| Dataset | AUC |
|---|---:|
| Original calibration sample | 0.830 |
| Original sample, repeats removed | 0.770 |
| Original test (full precision; reproduces Table 5's 0.819) | 0.819 |
| Revised validation | 0.760 |
| Revised test | 0.774 |

## 6. Youden's J against threshold (point 7)

Plot: `threshold_investigation/youden_j_curve.png` (linear and log scales).

* On the full revised validation partition J peaks at 0.409, at θ 0.879.
* The maximum is flat. Every threshold from 0.113 to 0.922 is within 0.01 of
  it, and every threshold from 0.075 to 0.983 is within 0.02.
* Below about 0.1, J falls steadily. Real images begin to be flagged faster
  than AI images are recovered.
* The original sample's curve (dashed) has a sharp peak near 0.03. The
  deduplicated curves have no such peak.

The position of the maximum inside the plateau therefore depends on a handful
of images. The choice between 0.48 and 0.88 is a choice of operating point
(fewer false positives against more missed AI images), not a gain in
discrimination.

## 7. What the bootstrap range means (point 8)

The analysis used 1,000 label-stratified resamples of the revised validation
partition, seed 42.

* **Selection instability.** When the threshold is re-selected on each
  resample, the 95% range is 0.129 to 0.909 (median 0.690). This is uncertainty
  in *which threshold the rule picks*, not in performance. The earlier figure,
  0.127 to 0.909 from 500 resamples, measures the same thing.
* **Performance uncertainty.** Measured at a fixed threshold, the 95% CI for J
  is:

| θ | 95% CI for J |
|---|---|
| 0.0317 | 0.332 to 0.408 |
| 0.481 | 0.369 to 0.441 |
| 0.879 | 0.378 to 0.443 |

* **Paired difference in J compared with 0.879:**

| θ | 95% CI for the difference | Conclusion |
|---|---|---|
| 0.0317 | −0.070 to −0.010 | Reliably worse on clean data |
| 0.481 | −0.022 to +0.012 | Indistinguishable |

## 8. Final threshold: calibration only, one test evaluation (point 9)

* **Rule.** The dissertation's own rule: argmax Youden's J, higher threshold on
  an exact tie. It is applied to the whole revised validation partition. The
  1,000-row cap was a storage workaround (p. 47), not part of the method.
* **When the rule was fixed.** The rule was committed in `run_all.sh`
  (commit `da4fbea`, 17 Dec 2026, 12:01 UTC) before any revised-test image was
  scored.
* **Selected threshold:** **θ_v = 0.8790642619132996**, chosen on validation
  only.
* **Single test evaluation** by the frozen-threshold runner on the revised test
  partition (2,498 images):

| Metric | Value |
|---|---:|
| TP / FP / TN / FN | 619 / 126 / 1,122 / 631 |
| Sensitivity | 0.495 |
| Specificity | 0.899 |
| FPR | 0.101 |
| FNR | 0.505 |
| J | 0.394 |
| Balanced accuracy | 0.697 |
| AUC | 0.774 |

**Disclosure for the dissertation.** After that single evaluation, the revised
test partition was rescored at full precision. 0.0317 and 0.481 were then
applied to it only to fill the descriptive rows of section 5. Those rows were
not used for selection. If a different θ is ever adopted (for example from a
fixed-FPR criterion), the dissertation must state that the test partition had
already been seen at 0.879.

**Not done:** this report does not choose the threshold so as to recover the
originally reported performance.

## 9. Face-aware maximum compared with the whole image alone (part of 5.1)

Each variant's threshold was selected on revised validation and applied once
to revised test (`threshold_investigation/face_max_ablation.json`). 988 of
2,498 validation images and 963 of 2,498 test images had a qualifying face.

| Score | θ (validation) | Val J | Val AUC | Test TP / FP / TN / FN | Test Sens | Test Spec | Test J | Test AUC |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Face-aware max (current L1) | 0.879 | 0.409 | 0.760 | 619 / 126 / 1,122 / 631 | 0.495 | 0.899 | 0.394 | 0.774 |
| Whole image only | 0.879 | 0.417 | 0.763 | 612 / 109 / 1,139 / 638 | 0.490 | 0.913 | 0.402 | 0.776 |

* On the deduplicated data the face branch adds no measurable benefit. It adds
  17 false positives on test for 7 extra true positives.
* This is a finding for 5.1 to report and justify. It is not a reason to
  change the L1 formula, which would need David's sign-off.

## 10. Exact scripts and commands

| Step | Script | Output |
|---|---|---|
| Hash manifest, audit, re-split, materialise, recalibrate, frozen test, CF, full pipeline | `scripts/correction_3_1/run_all.sh` | `manifest_original.csv`, `AUDIT.md`, `revised_split_v1/`, `recalibration_v1/` |
| Original calibration rerun from raw images | `scripts/correction_3_1/check_reproduction.py` | `recalibration_v1/repro_original_calibration_check.json` |
| Full-precision test scores (no selection) | `scripts/correction_3_1/score_split.py` | `recalibration_v1/scores_*_test/` |
| Points 1 to 9 | `threshold_investigation/run_investigation.sh` → `dataset_integrity/threshold_reproducibility.py` | `threshold_investigation/` |
| Face-max ablation | `scripts/correction_3_1/face_max_ablation.py` | `threshold_investigation/face_max_ablation.json` |
| Tests | `pytest tests/test_dataset_integrity.py tests/test_threshold_reproducibility.py` | 14 pass |

**Environment for the model runs:**

* Python 3.14.7, torch 2.11.0, timm 1.0.27, transformers 5.7.0, OpenCV 4.11.0.
* Hardware: MPS on the original machine.
* Model: `OwensLab/commfor-model-384` at revision
  `6076002bf0d9dd37537f965ee2f06f826c333b61`.

**Analysis environment:** the container, with pandas, NumPy, scikit-learn and
matplotlib 3.11.2.

## 11. What could not be recovered or replicated exactly

* **Nothing in the threshold chain.** Sample, scores, threshold and confusion
  counts all reproduced exactly.
* **YuNet on one image.** YuNet is nondeterministic on a single 1 × 1 image in
  the Community Forensics cohort. One run crashed. The rerun matched all 1,577
  historical scores. At most one result could differ between runs.
* **The DeepfakeJudge explanation** for the 25-fold repeats is an inference.
* **Overlap between the Community Forensics cohort and CF-384's training
  data** is unknown. Verified byte overlap (this report) is kept separate from
  unknown pre-training exposure.

## 12. What remains

* **ViT comparator.** It was trained on the original train partition, which
  shares 7,949 rows with validation and test. Retraining on revised train needs
  a GPU, and its historical results must be marked as affected.
* **Downstream results that used θ 0.0317 or the original test partition** are
  affected: E1 (4.2.1, Table 8), the E4 landmark controls (4.3.2) and E6/E7
  (4.4.1, Table 12). They need rerunning at the revised θ or a stated caveat.
* **Remaining 5.1 work:** a written justification of the operating point (cost
  of FP against FN for the application). The face-max ablation in section 9 is
  done. Centre-crop limitations still need to be discussed.
* **5.2:** AUC confidence intervals for all cohorts and paired tests for E1.
* **Dissertation sections to update:** 3.2, 3.3.1, 3.6.1, 3.7; 4.1.1
  (Tables 4 and 5, Figure 9); 4.2.1 (Table 8); 4.3.2; 4.4.1 (Table 12); 4.5;
  4.6; 5.1.

## 13. Correction requirements addressed

| Requirement | Status |
|---|---|
| 3.1 Deduplicate by content hash, rebuild split by image, rerun threshold selection | Done (sections 3 and 8) |
| 3.1 Extent of original overlap and implications for each model and cohort; training vs model selection vs calibration | Done in `AUDIT.md`, `README.md` and section 3; ViT retraining is outstanding |
| 3.1 CF cohort and CF-384 training source; verified overlap vs unknown pre-training exposure | Framed (section 11); needs the written discussion |
| 5.1 Repeat threshold selection on the reconstructed partitions | Done (section 8) |
| 5.1 Face-aware max vs whole image alone | Done (section 9) |
| 5.1 Justify the operating threshold, including FP/FN implications | Evidence ready (sections 6 and 7); writing outstanding |
