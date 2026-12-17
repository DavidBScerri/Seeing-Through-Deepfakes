# Run notes: recalibration on the revised split (correction 3.1)

Run on 17 December 2026 on the original evaluation machine, in the same
Python environment as the original evaluations. Evaluation code, the original
dataset and all historical outputs were left unchanged; new files were written
outside the project folder.

The revised threshold here (0.8790642619132996) is the output of the
calibration script on the full revised validation partition. It is a candidate,
not an accepted final value: the reproducibility investigation is still open.

## Community Forensics: one crash, then a clean run

| Attempt | Result | Time |
|---|---|---:|
| 1 | Crashed after 961 images | 1 min 19 s |
| 2 (same code and data) | Completed, 1,577 images | 1 min 48 s |

* Error: `ValueError: Coordinate 'lower' is less than 'upper'`, raised in
  `crop_face_region` (`fusion.py`), called by `cf_eval_frozen_only.py`.
* Trigger: shard 232, row 0 (generator group IdeogramV2, labelled real) is a
  single pixel (1x1).
* Cause: the YuNet face detector is not deterministic on that image. Repeated
  calls on it gave:
  * new detector each time, 200 calls: no face 178 times, a false face 22 times;
  * one detector reused, 200 calls: no face 200 times;
  * new detector after the two preceding images, 100 calls: no face 50 times, a
    false face 50 times.

  In attempt 1 it returned a non-finite box, which the crop could not use.
* Effect on results: attempt 2 found no face, as in the historical run. The
  face result for this image is arbitrary, so at most 1 of the 1,577 results
  could differ between runs.
* The partial output of attempt 1 was kept on the machine that ran it, in
  `outputs_dedup_v1/cf_eval_frozen_failed_attempt1/`.
* The smallest image side is 213 px in the revised validation partition and
  161 px in the revised test partition, so neither contains such an image.

## Consistency with the historical runs

* Community Forensics: all 1,577 stored scores and face flags are identical to
  the historical run (also true of the 961 images scored before the crash).
  Only the threshold differs.
* Calibration: 88 images were scored in both the historical and the revised
  calibration; their effective scores are identical.

## Threshold checks (stored validation scores only)

* `bootstrap_threshold.json`: 500 class-stratified resamples, seed 42. It
  describes how much the *selected threshold* varies, not how much performance
  varies.
* `faithful_1000_sample_check.json`: the original 500 + 500, seed 42 sampling
  repeated on the revised validation partition, 200 other seeds, and the
  original sample with and without heavily repeated images.

## Run times

| Step | Time |
|---|---:|
| Hash all 34,614 images (mostly iCloud download) | 1 h 43 min |
| Build revised validation and test partitions | 1 min 52 s |
| Calibration on revised validation (2,498) | 3 min 54 s |
| Frozen threshold on revised test (2,498) | 4 min 7 s |
| Community Forensics, attempt 2 (1,577) | 1 min 48 s |
| Full pipeline on revised test (2,498, 0 errors) | 17 min 57 s |

## Reproduction of the original calibration

`repro_original_calibration_check.json` (made by
`scripts/correction_3_1/check_reproduction.py`) compares a rerun from the
original images with the stored September 2026 run: 500 + 500 images, seed 42.

* Same 1,000 indices and labels; whole-image, face and effective scores differ
  by 0.0 everywhere; face decisions agree on all 1,000.
* Selected threshold: 0.03173401206731796 in both.
* Counts at that threshold in both: TP 356, FP 105, TN 395, FN 144.

`scores_original_test/` and `scores_revised_test/` hold full-precision scores
(`scripts/correction_3_1/score_split.py`). No threshold was selected on them.
At the already fixed thresholds they reproduce the stored confusion matrices.

| Step | Time |
|---|---:|
| Reproduce original calibration (1,000) | 1 min 24 s |
| Score original test partition (3,462) | 5 min 43 s |
| Score revised test partition (2,498) | 4 min 35 s |
