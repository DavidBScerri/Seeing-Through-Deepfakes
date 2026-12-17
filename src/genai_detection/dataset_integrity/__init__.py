"""Dataset-integrity tools for examiner correction 3.1.

* ``hash_manifest``  — per-image SHA-256 manifest of the combined dataset.
* ``duplicate_audit`` — within/cross-partition duplicate audit and exposure
  of the historical calibration and test cohorts.
* ``resplit`` — image-disjoint, stratified re-split (fixed seed) with an
  original-to-revised mapping.
* ``materialise_revised_split`` — writes the revised partitions as new
  ``save_to_disk`` splits (digest-verified, originals untouched).

See ``results/dataset_integrity/README.md`` for the workflow.
"""
