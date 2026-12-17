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
