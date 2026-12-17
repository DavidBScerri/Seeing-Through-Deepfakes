# Exact-duplicate audit of the combined dataset (correction 3.1)

* Hash: SHA-256 over the raw encoded bytes stored in each arrow record's image.bytes field
* Manifest: `results/dataset_integrity/manifest_original.csv` (sha256 `ac626a2276ab6de0…`)
* Coverage: partitions hashed: train, validation, test

## Within each original partition

| Partition | Rows | Unique digests | Digests repeated | Rows in repeated groups | Redundant copies | Label-conflict digests |
|---|---:|---:|---:|---:|---:|---:|
| train | 27690 | 20100 | 426 | 8016 | 7590 | 0 |
| validation | 3462 | 2830 | 303 | 935 | 632 | 0 |
| test | 3462 | 2811 | 309 | 960 | 651 | 0 |

## Whole corpus

* Rows: 34614; unique digests: 24976; redundant copies: 9638.
* Digests with conflicting labels (same bytes labelled real and AI): 0.
* Digests present in more than one partition: 407.

## Across partitions

| Pair | Shared digests | Rows affected (first) | Rows affected (second) |
|---|---:|---:|---:|
| train&validation | 382 | 7460 | 1014 |
| train&test | 383 | 7480 | 1034 |
| validation&test | 358 | 950 | 968 |

Digests present in all three partitions: 358.

| Partition | Rows whose bytes also occur in another partition | Share of partition |
|---|---:|---:|
| train | 7949 | 0.287 |
| validation | 1014 | 0.293 |
| test | 1034 | 0.299 |

## Historical threshold-calibration sample (1,000 validation images)

* Unique digests: 906 of 1000 rows; label mismatches vs manifest: 0.
* Rows whose bytes also occur in train: 322; in test: 300; in either: 322.
* Sensitivity only: on the 678 disjoint unique calibration images, Youden's rule on stored scores gives θ = 0.496520 (J = 0.420). This is not the revised threshold.

## Historical internal test evaluation (3,462 rows)

* Digest mismatches between this manifest and the digests recorded by the evaluation run: 0.
* Unique digests: 2811. Rows whose bytes also occur in train: 1034; in validation: 968; in the 1,000-image calibration sample: 567.

Stored scores re-thresholded at the historical θ = 0.03173401206731796 (no model rerun):

| Subset | n | Acc. | Prec. | Recall | Spec. | F1 | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all rows | 3462 | 0.732 | 0.758 | 0.682 | 0.782 | 0.718 | 0.218 | 0.816 |
| one row per digest | 2811 | 0.699 | 0.711 | 0.660 | 0.737 | 0.685 | 0.263 | 0.780 |
| unique and absent from train and validation | 2428 | 0.674 | 0.678 | 0.648 | 0.700 | 0.662 | 0.300 | 0.753 |

## Limits

* SHA-256 identifies byte-identical files only; re-encoded, resized or cropped copies of the same picture are not detected (near-duplicate analysis would need perceptual hashing).
* Overlap with the undisclosed or partially disclosed pre-training data of external models (CF-384 / Community Forensics training set; dima806 base model) cannot be measured from this corpus and is reported as unknown, not as zero.
* The Community Forensics evaluation cohort was streamed from Hugging Face and its bytes were not stored locally, so it is not part of this manifest.
* Metrics in this report are recomputed from stored per-image scores at the historical threshold; they are sensitivity analyses, not the revised results.
