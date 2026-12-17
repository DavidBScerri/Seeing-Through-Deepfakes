# Corrections 3.1 and 5.1: dataset integrity and threshold reproducibility

Updated 17 December 2026 with the follow-up checks David asked for (sections 9 and 11 to 15).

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
  only. David froze it on 17 Dec 2026, and it is now
  `config.VISUAL_DECISION_THRESHOLD`. The old value is kept as
  `HISTORICAL_VISUAL_DECISION_THRESHOLD_SEPT2026` so the original runs can
  still be reproduced.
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

**Paired bootstrap of the difference (face-aware minus whole-image).** The
analysis used 2,000 label-stratified resamples, seed 42. Both variants are
scored on the same resampled images, and each keeps its frozen threshold
(both 0.879; nothing is re-selected). The p-value is two-sided, with
p < 0.001 meaning no resample crossed zero.

| Metric | Validation: difference [95% CI], p | Test: difference [95% CI], p |
|---|---|---|
| AUC | −0.0028 [−0.0069, +0.0014], 0.20 | −0.0016 [−0.0058, +0.0030], 0.49 |
| Sensitivity | +0.0048 [+0.0016, +0.0088], 0.004 | +0.0056 [+0.0016, +0.0104], 0.001 |
| Specificity | −0.0128 [−0.0192, −0.0072], < 0.001 | −0.0136 [−0.0208, −0.0072], < 0.001 |
| Youden's J | −0.0080 [−0.0152, −0.0008], 0.02 | −0.0080 [−0.0160, −0.0008], 0.03 |

On the hash-disjoint test partition:

* The AUCs of the two approaches cannot be told apart.
* The face branch recovers a few more AI images (+0.6 points of sensitivity).
* It also flags more real images (−1.4 points of specificity).
* The net effect on J is small and negative (−0.008).

The validation-partition figures are reported for completeness. The shared
threshold was selected there, so the test column is the one to rely on.

**Decision (David, 17 Dec 2026).** The face-aware architecture is kept for the
current evaluation, and this ablation is reported transparently in 5.1. The
L1 formula is unchanged.

## 10. Exact scripts and commands

| Step | Script | Output |
|---|---|---|
| Hash manifest, audit, re-split, materialise, recalibrate, frozen test, CF, full pipeline | `scripts/correction_3_1/run_all.sh` | `manifest_original.csv`, `AUDIT.md`, `revised_split_v1/`, `recalibration_v1/` |
| Original calibration rerun from raw images | `scripts/correction_3_1/check_reproduction.py` | `recalibration_v1/repro_original_calibration_check.json` |
| Full-precision test scores (no selection) | `scripts/correction_3_1/score_split.py` | `recalibration_v1/scores_*_test/` |
| Points 1 to 9 | `threshold_investigation/run_investigation.sh` → `dataset_integrity/threshold_reproducibility.py` | `threshold_investigation/` |
| Face-max ablation and paired bootstrap | `scripts/correction_3_1/face_max_ablation.py --n-boot 2000 --seed 42` | `threshold_investigation/face_max_ablation.json` |
| E1 / E4 cohort exposure | `scripts/correction_3_1/downstream_cohort_exposure.py` | `downstream_cohort_exposure.json` |
| Downstream reruns E1, E4, E6, E7 | `scripts/correction_3_1/run_downstream.sh` | `outputs/correction_3_1_downstream/` (model machine) |
| Tests | `pytest tests/test_dataset_integrity.py tests/test_threshold_reproducibility.py tests/test_e7_integration_scenarios.py` | 18 pass; the full suite has 281 passing and 3 failing (the 3 fail on `main` too, because torch is not installed in the container) |

**Environment for the model runs:**

* Python 3.14.7, torch 2.11.0, timm 1.0.27, transformers 5.7.0, OpenCV 4.11.0.
* Hardware: MPS on the original machine.
* Model: `OwensLab/commfor-model-384` at revision
  `6076002bf0d9dd37537f965ee2f06f826c333b61`.

**Analysis environment:** the container, with pandas, NumPy, scikit-learn and
matplotlib 3.11.2.

## 11. What the revised test can and cannot claim (independence wording)

Suggested wording for 3.2, 4.1.1 and 4.6:

> The revised test partition is hash-disjoint from the revised training and
> validation partitions. No byte-identical image (SHA-256) appears in more
> than one revised partition, and each image appears once. This removes exact
> duplication *within the reconstructed split*. It does not establish
> independence in three respects:
>
> 1. **Historical model-selection exposure.**
>    * 2,004 of the 2,498 revised test images (80%) were in the original
>      training partition, and 278 were in the original validation partition.
>    * Any model trained or selected on the original split may have seen these
>      images: the fine-tuned ViT (trained on original train, best checkpoint
>      chosen on original validation), and the backbone and threshold choices
>      made while the original partitions were in use.
>    * CF-384 was not trained on the combined corpus. However, the original
>      threshold work and backbone comparison were run with the original
>      partitions available.
> 2. **Near-duplicates.** SHA-256 detects only exact byte copies. Re-encoded,
>    resized or cropped versions of the same picture are not detected, and no
>    perceptual-hash audit was performed.
> 3. **Unknown external pre-training.** The full training data of CF-384 and
>    of the ViT's base model are not available for inspection. Overlap between
>    their training data and any cohort used here can be neither confirmed nor
>    excluded. This uncertainty is separate from the verified overlap above,
>    and is reported as a limitation, not as overlap.

## 12. Where θ_v affects decisions (code trace)

| Location | What θ_v decides | Source of θ_v |
|---|---|---|
| `fusion.py` `VisualInferentialFusion.fuse` | Level 1 `is_ai` (I+ flag) on the unrounded face-aware score | `config.VISUAL_DECISION_THRESHOLD` (`app.py` line 587); `--theta-v` in `full_test_pipeline_evaluation` |
| `evidence_integration.py` `_evaluate_inferential` | Whether the inferential component is AI-positive in Level 2, and so the AI_SUPPORTED / INCONCLUSIVE / CONFLICTING_EVIDENCE status | Passed as `inferential_threshold` (`app.py` line 589; `full_test_pipeline_evaluation`) |
| `app.py` Level 3 gate | Level 3 runs only on AI_SUPPORTED, so θ_v decides indirectly whether "Potential Deepfake" is reachable from visual evidence alone | Indirect (via Level 2) |
| `app.py` line 611, `conservative_threshold` strategy (experimental) | Reuses θ_v for I+ | config |
| E1 `visual_classifier_robustness.py` | Accuracy, F1 and flip rate (AUC and mean delta do not depend on θ_v) | `--threshold`, default config |
| E6 `bulk_evaluation_runner.py` | Every Level 1, 2 and 3 outcome in Table 12 | config (app path) |
| E7 `e7_integration_scenarios.py` | Passed to Level 2. **The I+ fixture score 0.72 lay below 0.879**, so 5 of 12 scenarios (s01, s09, s10, s11, s12) would have changed branch. **Fixed:** the I+ fixture is now 0.95, a new `--theta-v` option is added, the summary records the threshold actually used, and the run refuses any θ outside (0.02, 0.95] | config / `--theta-v` |
| `visual_frozen_threshold_evaluation.py`, `cf_eval_frozen_only.py` | Test and CF metrics | Read from the calibration JSON |
| `full_test_pipeline_evaluation.py` README and `analyse_full_test_results.py` | Report text only. Both printed a hard-coded 0.0317. **Fixed:** they now print the θ_v actually used | Run argument / `summary_results.json` |

**Thresholds left unchanged (they are separate from θ_v):**

* The landmark indicator threshold, 0.50 (`deepfake_classifier.py`, E4).
* The YuNet face-confidence gate, 0.75, and the YuNet score threshold, 0.5.
* The legacy weighted-average fusion threshold `WA_DECISION_THRESHOLD`, 0.16.
  It is used only when `FUSION_STRATEGY = "weighted_average"`, which is not
  the canonical path.
* The experimental conservative and Bayesian thresholds.

None of these were recalibrated. Nothing in correction 3.1 independently
justifies changing them.

**Rounding inconsistency: fixed (approved by David, 17 Dec 2026).**

* **What was wrong.** `VisualInferentialFusion` computed `is_ai` on the
  unrounded score. `_evaluate_inferential` then compared the 4-decimal
  `ai_probability` with θ_v. So a score in [0.87905, 0.8790643) was I− at
  Level 1 but I+ at Level 2, and at the old θ_v the band [0.0317340, 0.03175)
  had the opposite problem.
* **The fix.**
  * `FusionResult` now carries `decision_score`, the unrounded score. Every
    strategy sets it.
  * Level 2 decides on `decision_score`.
  * `ai_probability` stays rounded, for display only.
  * A `FusionResult` built by hand defaults `decision_score` to its
    `ai_probability`.
* **Tests** (`tests/test_level1_level2_threshold_consistency.py`):
  * just below, at and just above θ_v, for both the new and the historical
    threshold;
  * the former bands (0.87906 and 0.879064 at the new θ_v; 0.0317345 at the
    old one);
  * that the frozen config values are unchanged (θ_v, the historical value
    and WA 0.16).
* **Historical results still reproduce**
  (`scripts/correction_3_1/verify_rounding_fix.py` →
  `rounding_fix_verification.json`). For every stored full-precision cohort,
  the old and new Level 2 rules give identical decisions at the threshold
  that cohort was run with:
  * original test and Table 5 at 0.0317: 0 of 3,462 rows change;
  * revised validation, revised test, CF cohort and the revised full pipeline
    at 0.879: 0 rows change in each.
* **The one difference.** A single row of the original 1,000-image
  calibration sample changes at 0.0317: the image whose score *is* θ_v
  (score = θ_v exactly, which rounds to 0.0317).
  * The calibration counts were always computed on the unrounded score (TP
    356 includes this image), and calibration never passes through Level 2.
  * So no reported figure changes.
* **E7.** E7 still reproduces 12 of 12 at both thresholds.

## 13. Downstream reruns at the corrected configuration

The runbook is `scripts/correction_3_1/run_downstream.sh`. It checks
θ_v = 0.8790642619132996 and writes only to
`outputs/correction_3_1_downstream/`.

| Experiment | What changed | Result at θ_v 0.879 (`downstream_v1/`) |
|---|---|---|
| E1 (4.2.1, Table 8, Figure 10) | **Cohort:** 200 balanced images from the revised test partition. In the original cohort, 52 of the 200 were 25×-repeated images also present in train, 27 shared bytes with the calibration sample, and 3 were duplicates within the cohort.<br>**Threshold:** 0.879 | **Baseline:** accuracy 0.740, precision 0.875, recall 0.560, F1 0.683, AUC 0.783 [0.719, 0.848].<br>**Worst case, JPEG Q50:** accuracy 0.695, recall 0.430, 8.5% of decisions changed (17 of 200, all AI to real).<br>Full table in `e1_visual_robustness/summary_results.json`; paired tests in section 20 |
| E4 (4.3.2, Table 11, Figure 12) | **Controls:** the 100 non-landmark controls now come from the revised test partition; 24 of the original 100 were repeated images.<br>θ_v plays no part. The 0.50 indicator threshold is unchanged | **At 0.50:** TPR 0.95 (95 of 100), FPR 0.09 (9 of 100).<br>**AUC:** 0.971 [0.951, 0.992].<br>**September:** 0.95, 0.10 and 0.975 |
| E6, 12 images (4.4.1, Table 12, Figure 13) | **Threshold:** 0.879. The visual scores are identical to September's | **All 12 are Inconclusive.** Expected outcomes hold for 6 of 12 (September: 9 of 12).<br>**AI images:** all 4 deepfake-style images are now missed; the 2 ordinary AI images were Inconclusive in September too.<br>**Real images:** the false alarm on image 10 is gone.<br>**Level 2:** it had no other evidence (no watermark, no registry, no valid provenance; 3 images report `invalid_or_tampered`).<br>**Next:** David decided to expand E6 to 180 images with controlled TrustMark, SHA-256 and C2PA combinations. That work is in a separate workstream; the historical 12-image results are kept for comparison |
| E7 (4.4.2, Table 13) | **I+ fixture:** raised to 0.95 | **12 of 12** on the model machine with TrustMark installed. This is a policy-conformance check, not a performance measure |
| Full pipeline (4.1.1) and the CF cohort (4.1.1, Figure 8) | Run at 0.879 (`recalibration_v1/`) | Done |

These runs used commit `8bd1509`, before the rounding fix in `16c895d`.

* Only E6 passes through the changed code.
* E6's highest Level 1 score is 0.7108, so rounding cannot change any of its decisions.
* After `16c895d`, the model machine's full test suite gave 328 passed and 1 skipped.

## 14. ViT comparator: is retraining needed, and what would it cost?

**Why the historical ViT cannot be evaluated on the revised test.**

* It was fine-tuned on the original train partition. 2,004 of the 2,498
  revised test images (80%) were in that partition.
* Its best checkpoint was chosen on the original validation partition
  (`load_best_model_at_end`, accuracy), which holds another 278 revised test
  images.
* Its internal-test rows in Table 4 are therefore affected by the verified
  overlap: about 29% of original test rows have byte copies in train.
* Its external Community Forensics results (Table 4 and Figure 8) are not
  affected by this overlap.

**What retraining would involve.** Stage 1 and Stage 2A of
`visual_classifier_finetuning.ipynb` would be repeated on the 19,980-image
revised train partition, selecting on revised validation.

* **Recorded Stage 2A settings:** base `dima806/ai_vs_real_image_detection`,
  5 epochs with early stopping (patience 2), batch size 16, learning rate
  1e-5, the first 8 encoder layers frozen, augmentation on, weight decay
  0.01.
* **Stage 2A time:** the recorded `train_runtime` was 3 h 22 min on the
  original 27,690 rows. Scaled to 19,980 rows, that is about 2 h 25 min on the
  same machine.
* **Stage 1:** its settings and runtime were not saved in the notebook (only
  `checkpoint-866` remains), so Stage 1 cannot be reproduced exactly without
  David's notes.
* **Total estimate:** about 3 to 5 hours on the Mac's GPU (MPS). The container
  has no GPU, so it cannot be done here.
* **Disk:**
  * Materialising revised train as a separate copy would need about 34 GB.
    The validation and test copies took 8.5 GB for 4,996 images, and the Mac
    has about 28 GB free.
  * Training must therefore read the original shards by row index (for
    example `concatenate_datasets(...).select(indices)` from
    `revised_split_manifest.csv`), not from a copy.
  * The original train shards must also be downloaded from iCloud.
  * Each checkpoint is about 330 MB.

**Decision (David, 17 Dec 2026): retraining is deferred.** Label for Table 4
and the 4.1.1 text:

> The fine-tuned ViT rows on the internal test partition are **affected by
> verified overlap**. The ViT was trained on the original training partition
> and selected on the original validation partition. About 29% of
> internal-test rows have byte-identical copies in the training partition, and
> 80% of the revised test images were in its training data. These rows are
> kept only as a historical record and are not comparable with CF-384's
> revised-split results. The ViT's external Community Forensics comparison is
> not affected by this overlap. It keeps its documented limitations: a single
> external cohort, CF-384 trained on the same source family, and unknown
> pre-training data for both models.

**Original recommendation.** Do not retrain for these corrections. The ViT is a
historical comparator, not part of the canonical pipeline.

* Mark its internal-test results (Table 4) as affected by the verified
  overlap.
* Keep its external Community Forensics comparison (Table 4 and Figure 8),
  which this overlap does not affect.
* Retrain only if the supervisor or examiners require a like-for-like ViT
  figure on the revised split.

## 15. Dissertation update map

Page numbers are the printed numbers.

| Section (page) | Item | Change |
|---|---|---|
| 3.2 (42–44) | Dataset description | Add the duplicate audit: 34,614 rows, 24,976 unique, 400 images stored 24–25×, about 29% cross-partition copies. Describe the hash-disjoint reconstruction (19,980 / 2,498 / 2,498) and use the section 11 wording |
| 3.3.1 (45–48) | Calibration procedure (p. 47: 1,000-row sample, 0.0317) | Calibration now uses the full revised validation partition (2,498). Keep the rule; record the historical sample and the reason it changed |
| 3.4 (55–57) | E1 design (pp. 56–57) | New cohort (revised test) and θ_v 0.879 |
| 3.5.2 (60–61) | E4 controls (p. 61) | Controls now drawn from the revised test partition |
| 3.6.1 (63) | θ_v value | 0.0317 becomes 0.8790642619; justify the operating point (5.1: FP/FN trade-off, flat J from 0.11 to 0.92). State that Level 2 decides on the unrounded score |
| 3.7 (68–70) | Evaluation criteria | Add the paired bootstrap, the selection-instability bootstrap and fixed-threshold CIs |
| 4.1.1 (71–76) | **Table 4** (p. 72) | Label the ViT internal-test rows as affected by overlap (wording in section 14); give no CI for them because no per-image scores exist. Give the CF-384 rows CIs: internal 0.822 [0.808, 0.835], CF cohort 0.994 [0.991, 0.996]. Add the CF-384 result on the revised test (0.776 whole-image) |
| 4.1.1 | **Table 5** (p. 74) | Replace with revised validation and revised test at 0.879; keep the historical values as a separate, labelled row |
| 4.1.1 | **Figure 9** (p. 75) | New confusion matrix on the revised test (TP 619, FP 126, TN 1,122, FN 631) |
| 4.1.1 | **Figure 8** (p. 73) and CF text | CF ROC-AUC unchanged; the threshold-dependent CF figures change (accuracy 0.920, 1 of 489 false positives) |
| 4.1.1 | New table or figure | Section 5 comparison table and the Youden's J curve (`youden_j_curve.png`), plus the face-max ablation with paired CIs (section 9) |
| 4.2.1 (80–83) | **Table 8** (p. 81), **Figure 10** (p. 82) | Replace with the E1 rerun (section 13). Add AUC CIs (section 19) and the paired tests (section 20). Redraw Figure 10 from `e1_visual_robustness/detailed_results.csv` |
| 4.3.2 (90–91) | **Table 11** (p. 91), **Figure 12** | E4 rerun: TPR 0.95, FPR 0.09, AUC 0.971 [0.951, 0.992]; the known-landmark cohort is unchanged |
| 4.4.1 (93–95) | **Table 12** (p. 94), **Figure 13** (p. 96), "9 of the 12" | Keep the September 12-image table as the historical comparison. Add the 0.879 rerun: all 12 Inconclusive, 6 of 12 expected. The 180-image E6 (separate workstream) then becomes the main E6 result |
| 4.4.2 (96–97) | **Table 13** (p. 97) and the "0.72 … 0.02" text | Change the I+ fixture to 0.95, state that 0.72 would now be inferential-negative, and report 12 of 12 at 0.879 as policy conformance |
| 4.5 (98–101) | Cross-experiment interpretation (pp. 100–101: case 10, 0.0554) | Rewrite: at 0.879 the false-alarm chain no longer occurs, but recall falls to about 0.50; discuss the trade-off |
| 4.6 (101–104) | Limitations (p. 101: "1,000 of 3,462 validation rows") | Replace with the section 11 wording |
| **Table 14** (p. 99) | Synthesis | Update the RQ2/RQ3 entries that quote Level 1 and E6 outcomes |
| 5.1–5.3 (105–107) | Contributions and future work | Update the Level 1 performance statements; future work (p. 106) already calls for deduplication, so change it to "done; near-duplicate audit remains" |

## 16. What could not be recovered or replicated exactly

* **Nothing in the threshold chain.** Sample, scores, threshold and confusion
  counts all reproduced exactly.
* **YuNet on one image.** YuNet is nondeterministic on a single 1 × 1 image in
  the Community Forensics cohort. One run crashed. The rerun matched all 1,577
  historical scores. At most one result could differ between runs.
* **The DeepfakeJudge explanation** for the 25-fold repeats is an inference.
* **ViT Stage 1 training settings** were not saved.

## 17. What remains

* Expanded E6 (180 images, controlled TrustMark, SHA-256 and C2PA combinations). This is in a separate workstream.
* The ViT: mark it as affected (recommended) or retrain (section 14).
* 5.2: the E6 performance measures and their uncertainty, once the expanded E6 exists. AUC CIs for the ViT rows cannot be produced without rescoring.
* Dissertation writing according to section 15.

## 18. Correction requirements addressed

| Requirement | Status |
|---|---|
| 3.1 Deduplicate by content hash, rebuild split by image, rerun threshold selection | Done (sections 3 and 8); θ_v frozen in config |
| 3.1 Extent of original overlap and implications for each model and cohort; training vs model selection vs calibration | Done (sections 3, 11 and 14; `AUDIT.md`) |
| 3.1 CF cohort and CF-384 training source; verified overlap vs unknown pre-training exposure | Wording ready (section 11); the CF-specific discussion still needs writing |
| 3.1 / 5.1 Update the respective tables | Map ready (section 15); E1/E4/E6 numbers wait for the reruns |
| 5.1 Repeat threshold selection on the reconstructed partitions | Done (section 8) |
| 5.1 Face-aware max vs whole image alone | Done, with paired bootstrap CIs (section 9) |
| 5.1 Justify the operating threshold, including FP/FN implications | Evidence ready (sections 6, 7 and 13); writing outstanding |
| 5.2 CIs for all AUC values | Done for every AUC with per-image scores (section 19); ViT rows not estimable |
| 5.2 Paired tests for each E1 transformation against baseline | Done (section 20) |
| 5.2 Performance measures and uncertainty for the revised E6 | Waits on the expanded E6 |

## 19. AUC confidence intervals (correction 5.2)

Script: `scripts/correction_3_1/auc_confidence_intervals.py`. Output: `auc_confidence_intervals.json`.

Each AUC has two 95% intervals:

* DeLong;
* a label-stratified percentile bootstrap (2,000 resamples, seed 42).

The two agree to within about 0.002 everywhere.

**Level 1 cohorts**

| Cohort | n (AI / real) | AUC | DeLong 95% CI | Bootstrap 95% CI |
|---|---|---:|---|---|
| Original validation, 1,000 calibration sample (Table 5, historical) | 1,000 (500 / 500) | 0.830 | 0.805 to 0.854 | 0.805 to 0.854 |
| Original test, 3,462 (Table 5, historical) | 3,462 (1,730 / 1,732) | 0.819 | 0.806 to 0.833 | 0.806 to 0.833 |
| Original test, 3,462, whole-image (Table 4 CF-384 row, historical) | 3,462 (1,730 / 1,732) | 0.822 | 0.808 to 0.835 | 0.808 to 0.835 |
| Revised validation, 2,498, face-aware | 2,498 (1,250 / 1,248) | 0.760 | 0.741 to 0.778 | 0.741 to 0.779 |
| Revised validation, 2,498, whole-image | 2,498 (1,250 / 1,248) | 0.763 | 0.744 to 0.781 | 0.744 to 0.782 |
| Revised test, 2,498, face-aware | 2,498 (1,250 / 1,248) | 0.774 | 0.756 to 0.792 | 0.756 to 0.791 |
| Revised test, 2,498, whole-image | 2,498 (1,250 / 1,248) | 0.776 | 0.757 to 0.794 | 0.758 to 0.793 |
| Community Forensics cohort, 1,577, face-aware (Table 4 / Fig. 8 pooled) | 1,577 (1,088 / 489) | 0.994 | 0.991 to 0.996 | 0.991 to 0.996 |
| Community Forensics cohort, 1,577, whole-image | 1,577 (1,088 / 489) | 0.994 | 0.991 to 0.996 | 0.991 to 0.996 |

**E1 rerun (Table 8)**

The cohort is 200 images (100 AI, 100 real) from the revised test partition, scored on the whole image.

| Transformation | AUC | DeLong 95% CI | Bootstrap 95% CI |
|---|---:|---|---|
| original_copy | 0.783 | 0.719 to 0.848 | 0.717 to 0.845 |
| metadata_stripped | 0.783 | 0.719 to 0.848 | 0.717 to 0.845 |
| jpeg_q90 | 0.782 | 0.718 to 0.846 | 0.716 to 0.843 |
| jpeg_q70 | 0.790 | 0.727 to 0.852 | 0.722 to 0.848 |
| jpeg_q50 | 0.766 | 0.700 to 0.833 | 0.696 to 0.829 |
| resize_75 | 0.789 | 0.726 to 0.852 | 0.724 to 0.849 |
| resize_50 | 0.758 | 0.692 to 0.824 | 0.689 to 0.822 |
| crop_5pct | 0.777 | 0.712 to 0.842 | 0.709 to 0.841 |
| crop_10pct | 0.792 | 0.730 to 0.854 | 0.728 to 0.850 |
| format_convert | 0.790 | 0.726 to 0.853 | 0.723 to 0.850 |
| screenshot_rasterise | 0.796 | 0.735 to 0.858 | 0.733 to 0.854 |
| brightness_mild | 0.787 | 0.724 to 0.851 | 0.721 to 0.850 |

**E4 rerun (Table 11)**

* Comparison: known-landmark against non-landmark, using the revised controls.
* AUC 0.971; DeLong 95% CI 0.951 to 0.992; bootstrap 95% CI 0.949 to 0.988.

**Community Forensics, per generator (Figure 8, CF-384 face-aware)**

Only generators with at least 10 images in each class are included.

Where AUC = 1.000 both intervals collapse to a single point. Report that alongside the count of misordered pairs, which is zero.

| Generator | n (AI / real) | AUC | DeLong 95% CI | Bootstrap 95% CI |
|---|---|---:|---|---|
| DFGAN | 98 (34 / 64) | 1.000 | 1.000 to 1.000 | 1.000 to 1.000 |
| Dalle2 | 77 (44 / 33) | 0.999 | 0.995 to 1.000 | 0.994 to 1.000 |
| Dalle3 | 58 (32 / 26) | 0.998 | 0.992 to 1.000 | 0.989 to 1.000 |
| FLUX-dev | 53 (32 / 21) | 1.000 | 1.000 to 1.000 | 1.000 to 1.000 |
| FLUX-schnell | 94 (45 / 49) | 1.000 | 0.998 to 1.000 | 0.997 to 1.000 |
| Firefly_Image2 | 51 (19 / 32) | 0.964 | 0.892 to 1.000 | 0.877 to 1.000 |
| Firefly_Image3 | 64 (32 / 32) | 0.985 | 0.966 to 1.000 | 0.960 to 1.000 |
| Hourglass | 64 (32 / 32) | 1.000 | 1.000 to 1.000 | 1.000 to 1.000 |
| IdeogramV1 | 64 (32 / 32) | 0.991 | 0.976 to 1.000 | 0.971 to 1.000 |
| IdeogramV2 | 64 (32 / 32) | 0.988 | 0.972 to 1.000 | 0.969 to 1.000 |
| LCM_lora_sdxl | 78 (64 / 14) | 0.988 | 0.970 to 1.000 | 0.965 to 1.000 |
| MidjourneyV5_2 | 66 (34 / 32) | 0.996 | 0.988 to 1.000 | 0.983 to 1.000 |
| MidjourneyV6_1 | 64 (32 / 32) | 0.984 | 0.961 to 1.000 | 0.953 to 1.000 |
| kvikontent_midjourney_v6 | 179 (164 / 15) | 1.000 | 1.000 to 1.000 | 1.000 to 1.000 |

Not estimable, because a class has fewer than 10 images: DeciDiffusionV2 (64/7), GALIP (96/2), Imagen3 (0/32), LCM_lora_sdv15 (64/0), LCM_lora_ssd1b (64/0), kandinsky_2_2 (78/0), stable_cascade (94/2).

**Not estimable: the ViT rows of Table 4.**

* Only summary metrics were saved for the base, Stage 1 and Stage 2A ViT. No per-image scores exist, and none were regenerated.
* The ViT AUCs are therefore reported without CIs and marked as such, in line with the deferral of ViT retraining.
* For the same reason, CF-384 cannot be compared with the ViT image by image.

## 20. E1 paired tests against baseline (correction 5.2)

Output: `downstream_v1/e1_paired_tests/` (README and `summary.json`).

* **Script:** `e1_paired_tests.py` from the corrections-code workstream, run unchanged from its shared copy. Its own 11 tests pass.
* **Design:**
  * each transformation is compared with `original_copy`, paired by image;
  * score change: Wilcoxon signed-rank test, Holm-adjusted, with the rank-biserial effect size and a bootstrap CI for the median change;
  * correctness at θ_v = 0.879: exact McNemar test, Holm-adjusted;
  * AUC change: paired, class-stratified bootstrap CI.

**Findings**

* **Score changes.** JPEG Q50, Q70 and mild brightness shift scores downward systematically:
  * Holm-adjusted p < 10⁻⁸ in every case;
  * rank-biserial effect −0.5 to −0.6;
  * but the median shift is tiny (≤ 0.0004).
* **Correctness at the threshold.** No transformation changes correctness significantly after Holm adjustment (all McNemar p ≥ 0.42).
  * JPEG Q50 flips the most: 17 of 200 decisions, all AI to real.
  * Accuracy falls from 0.740 to 0.695.
* **AUC.** No change in AUC is distinguishable from zero except format conversion: +0.006 [+0.001, +0.012].
  * Resize 50%: −0.025 [−0.052, +0.000].
  * JPEG Q50: −0.017 [−0.046, +0.012].
* **Comparison with September.** The September E1 used a different cohort (the original test partition, 52 of whose 200 images were repeated) and a different threshold, so it is not a like-for-like comparison.
