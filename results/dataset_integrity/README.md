# Dataset integrity and partition reconstruction (examiner correction 3.1)

This folder holds the committed, reproducible artefacts for correction 3.1:
the SHA-256 manifest of the combined dataset, the exact-duplicate audit, the
image-disjoint re-split and the original-to-revised mapping. The large image
data and new model outputs stay out of git (`data/`, `outputs/`).

Code: `src/genai_detection/dataset_integrity/`. Tests:
`tests/test_dataset_integrity.py`. One-command runbook:
`scripts/correction_3_1/run_all.sh`.

## Roles of the data in the original study

| Role | Data | Used for |
|---|---|---|
| Model training | `combined_dataset/train` (27,690 rows) | Stage 1 and Stage 2A fine-tuning of the dima806 ViT comparator. CF-384 was **not** trained on it. |
| Model selection | `combined_dataset/validation` (3,462 rows) | ViT checkpoint selection (`load_best_model_at_end`, early stopping on accuracy). |
| Model selection | `combined_dataset/test` + Community Forensics eval cohort (1,577 images, 21 generators) | Backbone comparison (Table 4, run_07) that led to choosing CF-384. |
| Threshold calibration | 1,000-image balanced sample (seed 42) of `combined_dataset/validation` | θ_v = 0.03173 (Youden's J, face-aware score). Earlier exploratory thresholds (0.05 on 256 validation images; fused 0.16 chosen with test/CF data) are superseded. |
| Internal evaluation | `combined_dataset/test` (3,462 rows) | Table 5, Figure 9, full-pipeline outcomes. |
| External evaluation | Community Forensics eval cohort | Table 5 at the frozen θ_v; previously consulted during backbone selection. |

## Files

| File | Content |
|---|---|
| `manifest_original.csv` | One row per stored image: original split, row index, shard, label, SHA-256, byte size. |
| `manifest_original.meta.json` | Row counts and the manifest's own SHA-256. |
| `audit_summary.json`, `AUDIT.md` | Within- and cross-partition duplicates, label conflicts, and exposure of the historical calibration sample and test run. |
| `duplicate_groups.csv` | Every digest that occurs more than once, with counts per partition. |
| `revised_split_v1/revised_split_manifest.csv` | One row per kept digest with its revised partition and representative source row. |
| `revised_split_v1/row_assignment.csv` | Every original row → status (`kept`, `duplicate_copy`, `excluded_label_conflict`) and revised partition. |
| `revised_split_v1/transition_matrix.csv` | Original × revised partition counts. |
| `revised_split_v1/resplit_summary.json` | Seed, fractions, counts and the disjointness verification. |
| `recalibration_comparison.md` | Historical vs revised Level 1 operating point (written by step 8 once the model runs exist). |

## Definitions and limits

* **Duplicate** means byte-identical encoded image (`sha256(image.bytes)`),
  the same definition as the earlier partial audit. Re-encoded or resized
  copies are not detected.
* **Verified overlap** is overlap measured between partitions of this corpus.
  **Unknown exposure** is possible overlap with the pre-training data of
  external models (CF-384's Community Forensics training set, the dima806
  base model), which cannot be measured because those training sets are not
  available image by image. It is reported as unknown, never as zero.
* The re-split keeps one copy per digest, drops digests whose copies carry
  different labels, and assigns digests (not rows) to partitions, stratified
  by label, 80/10/10, seed 42.

## Reproduction

```bash
# needs data/visual/combined_dataset fully downloaded locally
bash scripts/correction_3_1/run_all.sh        # steps 1-8
bash scripts/correction_3_1/run_all.sh 4      # resume from step 4
```
