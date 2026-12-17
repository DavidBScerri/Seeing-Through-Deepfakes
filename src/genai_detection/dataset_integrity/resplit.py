"""
Rebuild the combined-dataset partitions by image content (correction 3.1).

Input: the per-image manifest from ``hash_manifest.py``. Output: a revised
assignment in which **every distinct SHA-256 digest belongs to exactly one
partition**, so byte-identical images can no longer appear in more than one
of train / validation / test.

Procedure
=========

1. Group all rows of the original train, validation and test partitions by
   digest (the "accessible combined corpus").
2. Digests whose copies carry *different* labels are excluded and listed:
   identical bytes cannot be both real and AI-generated, so at least one
   label is wrong and neither can be trusted.
3. Each remaining digest is kept once. Its *representative* is the first
   occurrence in (train, validation, test) order, by ``split_row_index``;
   every other copy is recorded as a redundant duplicate. The bytes are
   identical, so the choice only determines which shard the image is read
   from later.
4. Digests are assigned to partitions by stratified random sampling within
   each label: digests are sorted (so the result does not depend on input
   row order), shuffled with ``numpy.random.default_rng(seed)``, and cut at
   the requested fractions (default 80/10/10, seed 42, as in the original
   design). Class proportions are therefore the same in every partition.
5. ``--balance`` optionally downsamples the majority class *within each
   partition* to an exact 50/50 split; dropped digests are recorded with
   status ``excluded_balance``. Off by default: Youden-based threshold
   selection and ROC-AUC do not depend on class prevalence, and discarding
   unique images reduces the evaluation sample.

Roles of the revised partitions
===============================

* ``train`` — fine-tuning only (the historical dima806 ViT comparator).
  CF-384 is not trained on this corpus.
* ``validation`` — model selection for any fine-tuned comparator and
  threshold calibration for the Level 1 score. Nothing else.
* ``test`` — final internal evaluation at the frozen threshold, consulted
  once, after calibration.

Outputs (``--output-dir``)
==========================

* ``revised_split_manifest.csv`` — one row per kept digest: revised split,
  label and the representative's original location
  (``orig_split``, ``orig_split_row_index``, ``orig_shard``,
  ``orig_row_in_shard``), plus how often and where the digest occurred.
* ``row_assignment.csv`` — every original row with its revised split and
  status (``kept`` / ``duplicate_copy`` / ``excluded_label_conflict`` /
  ``excluded_balance``): the original-to-revised mapping.
* ``transition_matrix.csv`` — original partition × revised partition counts
  of representatives.
* ``resplit_summary.json`` — parameters, counts and verification checks.

The original dataset files are not read or modified by this step.

    python -m src.genai_detection.dataset_integrity.resplit \\
        --manifest results/dataset_integrity/manifest_original.csv \\
        --output-dir results/dataset_integrity/revised_split_v1 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .duplicate_audit import SPLIT_ORDER, load_manifest

DEFAULT_FRACTIONS = (0.8, 0.1, 0.1)
REVISED_SPLITS = ("train", "validation", "test")


def _cut(n: int, fractions: tuple[float, float, float]) -> list[int]:
    """Partition sizes for n items; rounding remainder goes to train."""
    val = int(round(n * fractions[1]))
    test = int(round(n * fractions[2]))
    return [n - val - test, val, test]


def build_revised_split(df: pd.DataFrame, seed: int = 42,
                        fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
                        balance: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    order = {s: i for i, s in enumerate(SPLIT_ORDER)}
    rows = df.copy()
    rows["_split_order"] = rows["split"].map(order)
    if rows["_split_order"].isna().any():
        raise ValueError(f"unexpected split names: {sorted(set(rows['split']) - set(order))}")
    rows = rows.sort_values(["_split_order", "split_row_index"], kind="mergesort").reset_index(drop=True)

    n_labels = rows.groupby("sha256")["label"].nunique()
    conflict = set(n_labels[n_labels > 1].index)

    first = rows.drop_duplicates("sha256", keep="first")
    occ = rows.groupby("sha256").agg(
        n_occurrences=("split", "size"),
        orig_partitions=("split", lambda s: "|".join(sorted(set(s), key=order.get))),
    )
    for s in SPLIT_ORDER:
        occ[f"n_in_orig_{s}"] = rows[rows["split"] == s].groupby("sha256").size()
    occ = occ.fillna(0)
    for s in SPLIT_ORDER:
        occ[f"n_in_orig_{s}"] = occ[f"n_in_orig_{s}"].astype(int)

    kept = first[~first["sha256"].isin(conflict)].copy()
    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    balance_excluded: set[str] = set()
    per_label_sizes = {}
    for label in sorted(kept["label"].unique()):
        digests = np.array(sorted(kept.loc[kept["label"] == label, "sha256"]))
        perm = digests[rng.permutation(len(digests))]
        sizes = _cut(len(perm), fractions)
        per_label_sizes[int(label)] = dict(zip(REVISED_SPLITS, sizes))
        start = 0
        for split, size in zip(REVISED_SPLITS, sizes):
            for d in perm[start:start + size]:
                assignment[d] = split
            start += size

    if balance:
        label_of = dict(zip(kept["sha256"], kept["label"].astype(int)))
        for split in REVISED_SPLITS:
            by_label = {lab: sorted(d for d, s in assignment.items()
                                    if s == split and label_of[d] == lab)
                        for lab in sorted(set(label_of.values()))}
            target = min(len(v) for v in by_label.values())
            for lab, ds in by_label.items():
                if len(ds) > target:
                    arr = np.array(ds)
                    drop = arr[rng.permutation(len(arr))[: len(ds) - target]]
                    balance_excluded.update(drop.tolist())
        for d in balance_excluded:
            assignment.pop(d)

    revised = kept[kept["sha256"].isin(assignment)].copy()
    revised["revised_split"] = revised["sha256"].map(assignment)
    revised = revised.rename(columns={
        "split": "orig_split", "split_row_index": "orig_split_row_index",
        "shard": "orig_shard", "row_in_shard": "orig_row_in_shard",
    })
    revised = revised.join(occ, on="sha256")
    # Row order inside each revised partition follows the storage order of the
    # representatives (original split, then original row), so the partition
    # can be streamed shard by shard without buffering.
    revised["_rs"] = revised["revised_split"].map({s: i for i, s in enumerate(REVISED_SPLITS)})
    revised["_os"] = revised["orig_split"].map(order)
    revised = revised.sort_values(["_rs", "_os", "orig_split_row_index"]).drop(
        columns=["_rs", "_os"]).reset_index(drop=True)
    revised["revised_row_index"] = revised.groupby("revised_split").cumcount()
    cols = ["revised_split", "revised_row_index", "sha256", "label", "orig_split",
            "orig_split_row_index", "orig_shard", "orig_row_in_shard", "n_bytes",
            "n_occurrences", "orig_partitions"] + [f"n_in_orig_{s}" for s in SPLIT_ORDER]
    revised = revised[[c for c in cols if c in revised.columns]]

    # Row-level mapping for every original row
    rep_key = set(zip(first["split"], first["split_row_index"]))
    ra = rows.drop(columns=["_split_order"]).copy()
    ra["revised_split"] = ra["sha256"].map(assignment).fillna("")
    is_rep = [(s, i) in rep_key for s, i in zip(ra["split"], ra["split_row_index"])]
    status = np.where(ra["sha256"].isin(conflict), "excluded_label_conflict",
                      np.where(ra["sha256"].isin(balance_excluded), "excluded_balance",
                               np.where(is_rep, "kept", "duplicate_copy")))
    ra["status"] = status
    ra = ra.rename(columns={"split": "orig_split", "split_row_index": "orig_split_row_index"})
    ra = ra[["orig_split", "orig_split_row_index", "label", "sha256", "status", "revised_split"]]

    summary = summarise(rows, revised, ra, conflict, balance_excluded, seed, fractions,
                        balance, per_label_sizes)
    return revised, ra, summary


def verify(revised: pd.DataFrame) -> dict:
    per_digest = revised.groupby("sha256")["revised_split"].nunique()
    checks = {
        "each_digest_in_exactly_one_partition": bool((per_digest == 1).all()),
        "no_duplicate_digest_rows": bool(revised["sha256"].is_unique),
        "pairwise_partition_intersections": {},
    }
    sets = {s: set(revised.loc[revised["revised_split"] == s, "sha256"]) for s in REVISED_SPLITS}
    for i, a in enumerate(REVISED_SPLITS):
        for b in REVISED_SPLITS[i + 1:]:
            checks["pairwise_partition_intersections"][f"{a}&{b}"] = len(sets[a] & sets[b])
    checks["passed"] = (checks["each_digest_in_exactly_one_partition"]
                        and checks["no_duplicate_digest_rows"]
                        and all(v == 0 for v in checks["pairwise_partition_intersections"].values()))
    return checks


def summarise(rows, revised, ra, conflict, balance_excluded, seed, fractions, balance,
              per_label_sizes) -> dict:
    counts = (revised.groupby(["revised_split", "label"]).size().unstack(fill_value=0)
              .reindex(REVISED_SPLITS).fillna(0).astype(int))
    return {
        "seed": seed,
        "fractions": dict(zip(REVISED_SPLITS, fractions)),
        "stratified_by": "label",
        "balance_within_partition": balance,
        "unit_of_assignment": "distinct SHA-256 digest of the encoded image bytes",
        "representative_rule": "first occurrence in (train, validation, test) order by split_row_index",
        "input_rows": int(len(rows)),
        "input_rows_per_original_split": {k: int(v) for k, v in rows["split"].value_counts().items()},
        "distinct_digests": int(rows["sha256"].nunique()),
        "label_conflict_digests_excluded": len(conflict),
        "balance_digests_excluded": len(balance_excluded),
        "row_status_counts": {k: int(v) for k, v in ra["status"].value_counts().items()},
        "revised_counts": {
            s: {"total": int(counts.loc[s].sum()),
                **{("real" if int(k) == 0 else "ai"): int(v) for k, v in counts.loc[s].items()}}
            for s in REVISED_SPLITS
        },
        "per_label_partition_sizes_before_balance": per_label_sizes,
        "verification": verify(revised),
    }


def transition_matrix(revised: pd.DataFrame) -> pd.DataFrame:
    return (pd.crosstab(revised["orig_split"], revised["revised_split"], margins=True)
            .reindex(index=list(SPLIT_ORDER) + ["All"], columns=list(REVISED_SPLITS) + ["All"])
            .fillna(0).astype(int))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fractions", type=float, nargs=3, default=list(DEFAULT_FRACTIONS),
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--balance", action="store_true",
                    help="Downsample the majority class within each revised partition to 50/50.")
    args = ap.parse_args(argv)

    df = load_manifest(args.manifest)
    missing = set(SPLIT_ORDER) - set(df["split"])
    if missing:
        raise SystemExit(f"manifest lacks partitions {sorted(missing)}: the re-split needs the whole corpus")
    revised, ra, summary = build_revised_split(df, args.seed, tuple(args.fractions), args.balance)
    if not summary["verification"]["passed"]:
        raise SystemExit(f"verification failed: {summary['verification']}")
    summary["input_manifest"] = str(args.manifest)
    summary["input_manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    revised.to_csv(out / "revised_split_manifest.csv", index=False)
    ra.to_csv(out / "row_assignment.csv", index=False)
    transition_matrix(revised).to_csv(out / "transition_matrix.csv")
    summary["revised_manifest_sha256"] = hashlib.sha256(
        (out / "revised_split_manifest.csv").read_bytes()).hexdigest()
    (out / "resplit_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("revised_counts", "row_status_counts", "verification")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
