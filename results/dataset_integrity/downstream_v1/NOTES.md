# Downstream reruns at the frozen visual threshold (corrections 3.1 and 5.1)

Run on 17 December 2026 with `scripts/correction_3_1/run_downstream.sh`, one
step at a time, at theta_v = 0.8790642619132996. All four steps exited with
code 0. No threshold was selected here.

**Code version.** All runs used commit `8bd1509`, before the unrounded-score fix
in `16c895d`. E6 goes through the changed code, but its highest Level 1 score is
0.7108, far from the threshold, so rounding to 4 decimals cannot change any of
its decisions.

**Comparing with the September runs.** E1 and E4 use different images from the
September runs (revised test partition), and E1 also uses a different threshold.
Differences therefore mix both causes and are not like-for-like.

| Step | Result | Time |
|---|---|---:|
| E1 visual robustness (200 images x 12) | completed | 3 min 11 s |
| E4 landmark indicator (100 + 100) | completed | 20 s |
| E6 worked example (12 images) | completed | 13 min 0 s |
| E7 policy scenarios | 12 of 12 passed | 7 s |

## E6

All 12 images end as Inconclusive. The September run gave 5 Potential Deepfake
and 7 Inconclusive. Every visual score is unchanged; the five differences come
only from the higher threshold (four deepfakes no longer flagged, one real image
no longer wrongly flagged). As in September, no SHA-256 registry was
configured, no watermark was detected, and no valid provenance was found, so
Level 2 had no other evidence. Three images report `invalid_or_tampered`
provenance.

E6 is slow because the pipeline draws a face-occlusion map that re-runs the
face detector many times on full-size photos. The September run took 15 min 34 s.

## E4

The 100 known-landmark images and their scores are identical to the September
held-out run. Only the 100 non-landmark controls changed. The 0.50 threshold
was evaluated, not changed.

## E7

E7 checks policy conformance with partly simulated inputs; it is not a
performance measurement. Its inferential-positive fixture was raised from 0.72
to 0.95 in `8bd1509`, because 0.72 is now below the threshold.

## Setup

* `data/visual/combined_dataset_dedup_v1` links to the de-duplicated copy kept
  outside the repository.
* The landmark index, its metadata and the YuNet face detector were copied from
  the original project and checked byte for byte.
* Evaluation code was not modified.
