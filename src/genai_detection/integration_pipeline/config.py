"""
Live configuration for the integration pipeline (web app / demo).

MSc-canonical configuration (David, 2026-09-20)
================================================

The MSc-canonical Level-1 strategy is a **face-aware visual-only inferential
AI-origin score** — :class:`~src.genai_detection.integration_pipeline.fusion
.VisualInferentialFusion`. Conventional (unauthenticated) metadata is still
extracted and displayed as parallel contextual evidence but has zero effect
on the canonical Level-1 score and cannot independently trigger
:attr:`AIOriginStatus.AI_SUPPORTED`. This corrects two methodological
problems with the placement-report ``WeightedAverageFusion`` strategy:

1. Neutral / missing metadata is defined as ``P(AI)_m ≈ 0.50``, but under
   ``WeightedAverageFusion`` (w_m=0.30, w_v=0.70, a_m=0.70, a_v=0.9311) and
   the historical ``0.16`` threshold, ``meta=0.50, visual=0`` alone yields
   a fused score of ``≈ 0.122`` — a tiny visual signal crosses the boundary.
   That contradicts the intended meaning of ``0.50`` = "uncertain".
2. The ``0.16`` threshold was selected on cohorts drawn from
   ``combined_dataset/test`` and CommunityForensics-Eval, so test /
   evaluation data influenced threshold selection.

The corrected canonical threshold ``theta_v`` (VISUAL_DECISION_THRESHOLD) is
selected on the **validation** split of ``combined_dataset`` only, by
maximising Youden's J on the deployed effective score
``max(P_v(whole), P_v(face_crop))`` — see
``outputs/visual_threshold_calibration_validation/summary_results.json`` for
the full record. Once frozen, ``theta_v`` is evaluated (but never re-tuned)
on the test split and on the CF-eval external cohort — outputs live under
``outputs/visual_frozen_threshold_evaluation/``.

Canonical visual backbone (David, 2026-08-12; unchanged)
--------------------------------------------------------
* Visual model = ``OwensLab/commfor-model-384`` (official Community
  Forensics weights, Park & Owens arXiv:2411.04125), used out of the box.
* CommunityForensics-Eval was used for **backbone selection** (see
  ``run_07_visual_backend_comparison_eval_results.json``) but not for
  ``theta_v`` selection. The frozen-threshold evaluation reports pooled CF
  metrics at ``theta_v`` — those numbers therefore reflect deployment
  behaviour, not a threshold that was tuned to CF.

Historical / superseded constants (retained for reproducibility)
----------------------------------------------------------------
``W_META``, ``W_VISUAL``, ``META_ACCURACY``, ``VISUAL_ACCURACY``, and
``WA_DECISION_THRESHOLD = 0.16`` remain here so
:class:`~src.genai_detection.integration_pipeline.fusion.WeightedAverageFusion`
still reproduces the placement-report numbers, the E1@0.16 archive, the
2026-09-06 threshold-sweep evidence at
``outputs/visual_classifier_threshold_sweep/``, and the E6
``run_03_commfor384_thr016`` bulk-evaluation results **exactly**. Nothing
consumes these on the canonical MSc code path.

Any change to any of these constants remains a fusion-formula change and
requires David's explicit sign-off — evolutions must stay interpretable
weighted-evidence combinations, and every change must be reported, not
silently applied.
"""

# --- Fusion strategy selection -------------------------------------------
# MSc-canonical (David, 2026-09-20). The pipeline dispatches on this.
FUSION_STRATEGY = "visual_inferential"  # "visual_inferential" | "weighted_average" | "conservative_threshold" | "bayesian"

# --- Visual inferential fusion (MSc-canonical, 2026-09-20) ---------------
# theta_v — visual inferential AI-origin threshold. Selected on
# combined_dataset/validation ONLY by maximising Youden's J on the deployed
# effective score (max(whole-image, face-crop)). Tie-break: pick the HIGHER
# threshold on an exact J-tie. See
# outputs/visual_threshold_calibration_validation/summary_results.json for
# the selected value, cohort size, seed, model and metrics at theta_v.
#
# The calibration script (visual_threshold_calibration_validation.py) writes
# the raw selected value to that summary_results.json and this constant is
# then updated by hand to the same value at documented precision (do NOT
# round to make downstream results look better — record both raw and
# deployed values in the summary).
VISUAL_DECISION_THRESHOLD = 0.03173401206731796  # validation-selected θ_v (David, 2026-09-20; see outputs/visual_threshold_calibration_validation/summary_results.json — n=1000 balanced stratified sample from combined_dataset/validation, seed 42; Youden's J 0.502, tie-break higher threshold; TPR 0.712, FPR 0.21, F1 0.741, acc 0.751 on validation)

# --- Weighted-average fusion (HISTORICAL / SUPERSEDED) -------------------
# These constants are used ONLY by the reproduction code paths that still
# exercise WeightedAverageFusion (the legacy tests pinning the placement
# report's Annex-II fusion numbers, and the historical E1/E6 archives).
# The MSc-canonical Level-1 strategy does not read them.
W_META = 0.30            # w_m — importance of the metadata stream (historical)
W_VISUAL = 0.70          # w_v — importance of the visual stream (historical)
META_ACCURACY = 0.70     # a_m — reliability scalar for metadata (historical)
VISUAL_ACCURACY = 0.9311  # a_v — commfor-384 mAcc, run_07 CF eval (historical)
# HISTORICAL — dual-cohort optimum from the 2026-09-06 fine 0.10→0.20 sweep
# (in-distribution combined_dataset/test n=200 + external CF-eval n=200).
# Retained here only so WeightedAverageFusion can reproduce the E1@0.16 and
# E6 run_03 archives exactly. NOT the MSc-canonical decision threshold —
# see VISUAL_DECISION_THRESHOLD above.
WA_DECISION_THRESHOLD = 0.16

# --- Conservative threshold fusion (experimental AND-gate) ---------------
CT_META_THRESHOLD = 0.70
CT_VISUAL_THRESHOLD = 0.65

# --- Bayesian fusion (experimental) --------------------------------------
BAYES_PRIOR = 0.50
BAYES_THRESHOLD = 0.55

# --- Face crop -----------------------------------------------------------
FACE_PADDING = 0.30  # relative padding around the YuNet bbox before reclassification

# --- Web server ----------------------------------------------------------
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # reject larger uploads instead of reading them into memory
