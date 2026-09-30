"""
Supervisor-requested audit of the internal full-pipeline results.

Version 2 — CSV-first. The main audit uses the columns already in
``per_image_results.csv`` (which the runner populated from the same
byte buffer every downstream analyser consumed), so it does not
require re-reading the arrow shards. Cross-split overlap and byte-size
tables need the raw shards, so those are executed conditionally under
``--full-rescan``.

Investigates:
  1. What bytes went into the SHA-256; sizes and labels of repeated-
     digest groups; a small number of sample pairs.
  2. Overlap of test-set digests against train / validation
     (``--full-rescan`` only; each split needs its shards materialised).
  3. Metrics on unique images (vs. on all rows).
  4. Note on Wilson interval independence.
  5. Payload frequency and registered/unregistered status of the
     TrustMark detections on the internal cohort. Runs the decoder
     again on those rows only (~100 images).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src import PROJECT_ROOT
from src.genai_detection.integration_pipeline.app import _run_watermark_detector
from src.genai_detection.watermark_module import (
    TrustMarkDetector,
    load_ai_origin_watermark_registry,
)

DEFAULT_CSV = PROJECT_ROOT / "outputs" / "full_test_pipeline_evaluation" / "per_image_results.csv"
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "full_test_pipeline_evaluation"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "visual" / "combined_dataset"


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - spread) / denom), min(1.0, (centre + spread) / denom)


def _iter_split_bytes(split_dir: Path):
    import pyarrow as pa
    state = json.loads((split_dir / "state.json").read_text())
    shards = [entry["filename"] for entry in state["_data_files"]]
    for shard in shards:
        with pa.memory_map(str(split_dir / shard)) as src:
            reader = pa.ipc.open_stream(src)
            for batch in reader:
                imgs = batch.column("image").to_pylist()
                lbls = batch.column("label").to_pylist()
                for record, lab in zip(imgs, lbls):
                    yield record["bytes"], int(lab), record.get("path"), shard


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.genai_detection.evaluation.audit_full_test_results")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--full-rescan", action="store_true",
                    help="Re-hash train/val/test shards for cross-split overlap "
                         "and byte-size tables. Requires shards to be materialised.")
    ap.add_argument("--bounded-cross-split", action="store_true",
                    help="Cross-split overlap on already-materialised shards only. "
                         "Never triggers iCloud download; skips 0-byte stubs and "
                         "records exactly which shards were scanned vs. skipped.")
    ap.add_argument("--skip-trustmark", action="store_true",
                    help="Skip re-running the TrustMark decoder on the detections.")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.csv)

    audit: dict = {}
    audit["hash_scope"] = (
        "SHA-256 is computed over the raw bytes stored in the "
        "HuggingFace arrow record's `image.bytes` field. That is the "
        "same byte buffer passed to metadata analysis, the TrustMark "
        "decoder and the visual classifier. It is NOT a hash of a "
        "pixel array or a canonicalised image."
    )

    # --- Duplicate digest analysis on the internal test cohort -------
    n = len(df)
    dup_groups = df.groupby("shard_bytes_sha256")
    group_sizes = dup_groups.size()
    repeats = group_sizes[group_sizes > 1]
    audit["test_split"] = {
        "n_rows": int(n),
        "n_unique_digests": int(group_sizes.shape[0]),
        "n_digests_with_duplicates": int(repeats.shape[0]),
        "n_rows_in_duplicate_groups": int(repeats.sum()),
        "group_size_histogram": {int(k): int(v) for k, v in Counter(repeats.tolist()).items()},
    }
    # Within-label vs cross-label groups
    within_label = 0
    cross_label = 0
    cross_label_examples: list[dict] = []
    for digest, sub in dup_groups:
        if len(sub) <= 1:
            continue
        labs = set(sub["label"].astype(int).tolist())
        if len(labs) == 1:
            within_label += 1
        else:
            cross_label += 1
            if len(cross_label_examples) < 10:
                cross_label_examples.append({
                    "digest": digest,
                    "n_rows": int(len(sub)),
                    "labels": sub["label"].astype(int).tolist(),
                    "verdict_types": sub["verdict_type"].tolist(),
                    "p_v_effective": sub["p_v_effective"].astype(float).tolist(),
                    "level1_is_ai": sub["level1_is_ai"].astype(bool).tolist(),
                    "face_indicator": sub["face_indicator"].astype(bool).tolist(),
                    "place_indicator": sub["place_indicator"].astype(bool).tolist(),
                    "row_indices": sub["row_index"].astype(int).tolist(),
                })
    audit["test_split"]["duplicate_groups_within_label"] = within_label
    audit["test_split"]["duplicate_groups_cross_label"] = cross_label
    audit["test_split"]["duplicate_groups_cross_label_examples"] = cross_label_examples

    # Sample groups (any 10 duplicate groups) for eyeball
    sample_pairs = []
    seen = 0
    for digest, sub in dup_groups:
        if len(sub) <= 1:
            continue
        sample_pairs.append({
            "digest": digest,
            "n_rows": int(len(sub)),
            "labels": sub["label"].astype(int).tolist(),
            "row_indices": sub["row_index"].astype(int).tolist(),
            "p_v_effective": sub["p_v_effective"].astype(float).tolist(),
        })
        seen += 1
        if seen >= 10:
            break
    audit["test_split"]["sample_duplicate_groups"] = sample_pairs

    # Consistency check — an image's downstream verdict is a
    # deterministic function of its bytes. Within a duplicate group,
    # p_v_effective and level1_is_ai should be identical row-by-row.
    inconsistent = 0
    for digest, sub in dup_groups:
        if len(sub) <= 1:
            continue
        if sub["p_v_effective"].nunique() > 1 or sub["level1_is_ai"].nunique() > 1:
            inconsistent += 1
    audit["test_split"]["duplicate_groups_with_inconsistent_scores"] = int(inconsistent)

    # --- Cross-split overlap (bounded on materialised shards) -------
    if args.bounded_cross_split and not args.full_rescan:
        import pyarrow as pa
        print(
            "Bounded cross-split scan — already-materialised shards only.",
            flush=True,
        )
        test_digests = set(df["shard_bytes_sha256"].tolist())
        overlap: dict = {}
        all_shared_digests: set[str] = set()
        for other in ("train", "validation"):
            split_dir = args.data_root / other
            all_shards = sorted(p.name for p in split_dir.glob("*.arrow"))
            scanned: list[str] = []
            skipped_stubs: list[str] = []
            scan_errors: list[dict] = []
            other_rows = 0
            other_digests_seen: set[str] = set()
            shared_digests: set[str] = set()
            shared_rows_by_split = 0
            for shard_name in all_shards:
                shard_path = split_dir / shard_name
                # iCloud stubs report st_size = the FULL expected size but
                # st_blocks = 0 (nothing materialised on disk). Filter on
                # blocks so we never trigger a download.
                st = shard_path.stat()
                if getattr(st, "st_blocks", 1) == 0:
                    skipped_stubs.append(shard_name)
                    continue
                try:
                    with pa.memory_map(str(shard_path)) as src:
                        reader = pa.ipc.open_stream(src)
                        for batch in reader:
                            imgs = batch.column("image").to_pylist()
                            for record in imgs:
                                digest = hashlib.sha256(record["bytes"]).hexdigest()
                                other_rows += 1
                                other_digests_seen.add(digest)
                                if digest in test_digests:
                                    shared_digests.add(digest)
                                    shared_rows_by_split += 1
                    scanned.append(shard_name)
                    print(
                        f"  {other} shard {shard_name}: rows so far {other_rows}, "
                        f"shared digests so far {len(shared_digests)}",
                        flush=True,
                    )
                except Exception as exc:
                    scan_errors.append({"shard": shard_name,
                                        "error": f"{type(exc).__name__}: {exc}"})
                    print(f"  {other} shard {shard_name} ERROR: {exc}", flush=True)
            all_shared_digests |= shared_digests
            overlap[other] = {
                "shards_scanned": scanned,
                "shards_skipped_stubs": skipped_stubs,
                "shards_scan_errors": scan_errors,
                "n_rows_scanned": other_rows,
                "n_unique_digests_scanned": len(other_digests_seen),
                "n_digests_shared_with_test": len(shared_digests),
                "shared_digests": sorted(shared_digests),
                "n_test_rows_sharing_digest_with_split": int(
                    df["shard_bytes_sha256"].isin(shared_digests).sum()
                ),
                "n_rows_in_split_sharing_digest_with_test": shared_rows_by_split,
            }
        audit["cross_split_overlap"] = {
            "status": "partial",
            "note": (
                "Bounded scan over already-materialised shards only. "
                "iCloud-stubbed (0-byte) shards were skipped without "
                "triggering downloads, so the overlap count is a LOWER "
                "BOUND on true overlap — additional shared digests may "
                "exist in the unscanned portion. See per-split "
                "`shards_scanned` and `shards_skipped_stubs`."
            ),
            "test_split_row_count": int(len(df)),
            "test_split_unique_digests": int(df["shard_bytes_sha256"].nunique()),
            "n_shared_digests_any_split": len(all_shared_digests),
            "n_test_rows_sharing_any_digest": int(
                df["shard_bytes_sha256"].isin(all_shared_digests).sum()
            ),
            "results": overlap,
        }

        # Sensitivity analysis: recompute frozen-threshold test metrics
        # after excluding test rows whose digest was observed in ANY
        # scanned train/validation shard. Threshold is unchanged.
        clean_df = df[~df["shard_bytes_sha256"].isin(all_shared_digests)]
        lb = clean_df["label"]
        l1 = clean_df["level1_is_ai"].astype(bool)
        pred_ai = clean_df["verdict_type"].isin({"ai_generated", "deepfake"}).astype(int)
        y = clean_df["label"].astype(int)
        tp1 = int(((l1) & (lb == 1)).sum())
        fp1 = int(((l1) & (lb == 0)).sum())
        tn1 = int(((~l1) & (lb == 0)).sum())
        fn1 = int(((~l1) & (lb == 1)).sum())
        tp = int(((pred_ai == 1) & (y == 1)).sum())
        fp = int(((pred_ai == 1) & (y == 0)).sum())
        tn = int(((pred_ai == 0) & (y == 0)).sum())
        fn = int(((pred_ai == 0) & (y == 1)).sum())
        audit["metrics_excluding_shared_digests"] = {
            "n_kept": int(len(clean_df)),
            "n_dropped": int(len(df) - len(clean_df)),
            "per_class_counts": {
                "real": int((clean_df["label"] == 0).sum()),
                "ai":   int((clean_df["label"] == 1).sum()),
            },
            "level1_confusion": {"tp": tp1, "fp": fp1, "tn": tn1, "fn": fn1},
            "verdict_confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "note": (
                "Rows whose SHA-256 was observed in ANY scanned "
                "train/validation shard are removed. Threshold is "
                "unchanged. This is a lower-bound sensitivity result "
                "because unscanned shards may contain additional overlap."
            ),
        }
    elif args.full_rescan:
        # Compute cross-split overlap by streaming train / validation
        # once each and counting collisions against the test digest
        # set. Streaming avoids holding a full digest set for each
        # other split, so memory is trivial; only the shard file has
        # to be materialised while its rows are hashed.
        print("Streaming train / validation for cross-split overlap...", flush=True)
        test_digests = set(df["shard_bytes_sha256"].tolist())
        overlap: dict[str, dict] = {}
        for other in ("train", "validation"):
            other_rows = 0
            other_digests_seen: set[str] = set()
            shared_digests: set[str] = set()
            shared_rows_by_split: int = 0
            for b, lab, path, shard in _iter_split_bytes(args.data_root / other):
                digest = hashlib.sha256(b).hexdigest()
                other_rows += 1
                other_digests_seen.add(digest)
                if digest in test_digests:
                    shared_digests.add(digest)
                    shared_rows_by_split += 1
                if other_rows % 2000 == 0:
                    print(
                        f"  {other}: {other_rows} rows scanned, "
                        f"{len(shared_digests)} shared digests so far",
                        flush=True,
                    )
            shared = shared_digests
            overlap[other] = {
                "n_rows_in_split": other_rows,
                "n_unique_digests_in_split": len(other_digests_seen),
                "n_digests_shared_with_test": len(shared),
                "n_test_rows_sharing_digest_with_split": int(
                    df["shard_bytes_sha256"].isin(shared).sum()
                ),
                "n_rows_in_split_sharing_digest_with_test": shared_rows_by_split,
                "sample_shared_digests": list(shared)[:10],
            }
            print(f"  {other} done: {overlap[other]}", flush=True)
        audit["cross_split_overlap"] = overlap
    else:
        audit["cross_split_overlap"] = {
            "status": "unverified",
            "reason": (
                "Cross-split byte-overlap was NOT verified. Rerun with "
                "--bounded-cross-split (materialised shards only) or "
                "--full-rescan (needs every shard materialised)."
            ),
        }

    # --- Metrics on unique images ------------------------------------
    df_unique = df.drop_duplicates(subset=["shard_bytes_sha256"], keep="first")
    lb = df_unique["label"]
    l1 = df_unique["level1_is_ai"].astype(bool)
    tp1 = int(((l1) & (lb == 1)).sum())
    fp1 = int(((l1) & (lb == 0)).sum())
    tn1 = int(((~l1) & (lb == 0)).sum())
    fn1 = int(((~l1) & (lb == 1)).sum())
    pred_ai = df_unique["verdict_type"].isin({"ai_generated", "deepfake"}).astype(int)
    y = df_unique["label"].astype(int)
    tp = int(((pred_ai == 1) & (y == 1)).sum())
    fp = int(((pred_ai == 1) & (y == 0)).sum())
    tn = int(((pred_ai == 0) & (y == 0)).sum())
    fn = int(((pred_ai == 0) & (y == 1)).sum())
    audit["metrics_on_unique_images"] = {
        "n_unique_rows_kept": int(len(df_unique)),
        "per_class_counts": {
            "real": int((df_unique["label"] == 0).sum()),
            "ai":   int((df_unique["label"] == 1).sum()),
        },
        "level1_confusion": {"tp": tp1, "fp": fp1, "tn": tn1, "fn": fn1},
        "verdict_confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }
    real_u = df_unique[df_unique["label"] == 0]
    ai_u = df_unique[df_unique["label"] == 1]
    audit["metrics_on_unique_images"]["real_chain"] = {
        "n_real": int(len(real_u)),
        "n_level1_ai_positive": int(real_u["level1_is_ai"].astype(bool).sum()),
        "n_ai_supported": int((real_u["ai_origin_status"] == "ai_supported").sum()),
        "n_potential_deepfake": int((real_u["verdict_type"] == "deepfake").sum()),
        "n_likely_ai_generated": int((real_u["verdict_type"] == "ai_generated").sum()),
    }
    audit["metrics_on_unique_images"]["ai_chain"] = {
        "n_ai": int(len(ai_u)),
        "n_missed_at_level1": int((~ai_u["level1_is_ai"].astype(bool)).sum()),
        "n_ai_supported": int((ai_u["ai_origin_status"] == "ai_supported").sum()),
        "n_potential_deepfake": int((ai_u["verdict_type"] == "deepfake").sum()),
        "n_likely_ai_generated": int((ai_u["verdict_type"] == "ai_generated").sum()),
    }

    # --- Cluster-conservative confidence intervals -------------------
    df["digest"] = df["shard_bytes_sha256"]
    real_all = df[df["label"] == 0]
    ai_all = df[df["label"] == 1]

    def _cluster_ci(sub, positive_bool_series):
        by_digest = defaultdict(list)
        for idx, positive in zip(sub["digest"], positive_bool_series):
            by_digest[idx].append(bool(positive))
        k = sum(any(v) for v in by_digest.values())
        n = len(by_digest)
        lo, hi = wilson(k, n)
        return {"k_clusters_positive": int(k), "n_clusters": int(n),
                "rate": (k / n) if n else None,
                "wilson_95_lower": lo, "wilson_95_upper": hi}

    audit["cluster_conservative_intervals"] = {
        "note": (
            "Wilson intervals in ERROR_PROPAGATION.md treat each row as "
            "independent. Where a digest appears more than once, its "
            "rows are identically-scored copies (all downstream stages "
            "are deterministic functions of the bytes). A conservative "
            "bound is to treat each digest as one observation and mark "
            "a cluster positive iff any row of it is positive."
        ),
        "real_level1_positive": _cluster_ci(real_all, (real_all["level1_is_ai"].astype(bool))),
        "real_potential_deepfake": _cluster_ci(
            real_all, (real_all["verdict_type"] == "deepfake"),
        ),
        "ai_level1_positive": _cluster_ci(ai_all, (ai_all["level1_is_ai"].astype(bool))),
        "ai_potential_deepfake": _cluster_ci(
            ai_all, (ai_all["verdict_type"] == "deepfake"),
        ),
    }

    # --- TrustMark payload audit ------------------------------------
    tm_rows = df[df["watermark_status"] == "detected"].copy()
    audit["trustmark_detections"] = {
        "n_detected": int(len(tm_rows)),
        "n_ai_origin_registered_from_csv": int(tm_rows["watermark_ai_origin_registered"].sum()),
        "class_distribution": tm_rows["label_name"].value_counts().to_dict(),
        "verdict_distribution": tm_rows["verdict_type"].value_counts().to_dict(),
    }

    if not args.skip_trustmark and len(tm_rows):
        print(f"Re-decoding TrustMark payloads on {len(tm_rows)} rows...", flush=True)
        # Rehash bytes → payload. Assume shards materialised. If not,
        # this block will hang. `--skip-trustmark` bypasses.
        detector = TrustMarkDetector()
        registry = load_ai_origin_watermark_registry()

        wanted = set(tm_rows["shard_bytes_sha256"].tolist())
        digest_to_bytes: dict[str, bytes] = {}
        for b, lab, path, shard in _iter_split_bytes(args.data_root / "test"):
            d = hashlib.sha256(b).hexdigest()
            if d in wanted and d not in digest_to_bytes:
                digest_to_bytes[d] = b
                if len(digest_to_bytes) == len(wanted):
                    break

        payload_counter: Counter = Counter()
        registered_hits = 0
        rows_seen = 0
        row_records: list[dict] = []
        for _, r in tm_rows.iterrows():
            b = digest_to_bytes.get(r["shard_bytes_sha256"])
            if b is None:
                continue
            res = _run_watermark_detector(detector, b)
            payload = getattr(res, "payload", None) or ""
            payload_counter[payload] += 1
            reg = False
            try:
                reg = bool(registry.is_registered(payload))
            except Exception:
                pass
            if reg:
                registered_hits += 1
            rows_seen += 1
            row_records.append({
                "row_index": int(r["row_index"]),
                "label_name": r["label_name"],
                "verdict_type": r["verdict_type"],
                "payload_repr": repr(payload)[:120],
                "registered": bool(reg),
            })
        audit["trustmark_detections"]["rows_re_decoded"] = rows_seen
        audit["trustmark_detections"]["registered_hits_recount"] = registered_hits
        audit["trustmark_detections"]["payload_frequencies"] = dict(
            payload_counter.most_common()
        )
        audit["trustmark_detections"]["row_records"] = row_records

    # Write both machine + human artefacts.
    (args.out / "audit_summary.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8"
    )

    lines = ["# Audit — full-pipeline test-set results\n\n"]
    lines.append(f"* Hash scope: {audit['hash_scope']}\n\n")
    lines.append(
        f"* Test split rows: **{audit['test_split']['n_rows']}** "
        f"(unique SHA-256s: **{audit['test_split']['n_unique_digests']}**; "
        f"{audit['test_split']['n_digests_with_duplicates']} digests appear more than once, "
        f"covering {audit['test_split']['n_rows_in_duplicate_groups']} rows).\n"
    )
    lines.append(
        f"* Duplicate groups: within-label = "
        f"**{audit['test_split']['duplicate_groups_within_label']}**, "
        f"cross-label = **{audit['test_split']['duplicate_groups_cross_label']}**.\n"
    )
    lines.append(
        f"* Duplicate groups with inconsistent Level-1 scores: "
        f"**{audit['test_split']['duplicate_groups_with_inconsistent_scores']}** "
        f"(expected 0 — pipeline is deterministic in the bytes).\n"
    )
    lines.append(
        f"* Group-size histogram (rows per digest): "
        f"{audit['test_split']['group_size_histogram']}\n\n"
    )
    cso = audit["cross_split_overlap"]
    if isinstance(cso, dict) and cso.get("status") == "partial":
        lines.append(f"\n### Cross-split overlap (bounded scan)\n\n")
        lines.append(
            f"* Status: **partial** — {cso['note']}\n"
        )
        lines.append(
            f"* Any-split overlap: **{cso['n_shared_digests_any_split']}** "
            f"shared digests, covering **{cso['n_test_rows_sharing_any_digest']}** "
            f"test rows.\n"
        )
        for k, v in cso["results"].items():
            lines.append(
                f"* **{k}**: scanned {len(v['shards_scanned'])} shards, "
                f"skipped {len(v['shards_skipped_stubs'])} 0-byte stubs, "
                f"{v['n_rows_scanned']} rows hashed → "
                f"**{v['n_digests_shared_with_test']}** shared digests "
                f"({v['n_test_rows_sharing_digest_with_split']} test rows share these).\n"
            )
        if "metrics_excluding_shared_digests" in audit:
            m = audit["metrics_excluding_shared_digests"]
            lines.append(
                f"\n### Frozen-threshold metrics after excluding shared digests\n\n"
                f"* Rows kept: {m['n_kept']} (dropped {m['n_dropped']}); "
                f"class counts real {m['per_class_counts']['real']}, AI {m['per_class_counts']['ai']}.\n"
                f"* Level-1 confusion (θ_v unchanged): "
                f"TP={m['level1_confusion']['tp']}, FP={m['level1_confusion']['fp']}, "
                f"TN={m['level1_confusion']['tn']}, FN={m['level1_confusion']['fn']}.\n"
                f"* Verdict confusion (θ_v unchanged): "
                f"TP={m['verdict_confusion']['tp']}, FP={m['verdict_confusion']['fp']}, "
                f"TN={m['verdict_confusion']['tn']}, FN={m['verdict_confusion']['fn']}.\n"
                f"* Note: {m['note']}\n"
            )
    elif isinstance(cso, dict) and "n_digests_shared_with_test" in next(iter(cso.values()), {}):
        # Full-rescan legacy path.
        for k, v in cso.items():
            lines.append(
                f"* Digests shared between test and **{k}** split: "
                f"**{v['n_digests_shared_with_test']}** "
                f"(covering {v['n_test_rows_sharing_digest_with_split']} test rows).\n"
            )
    else:
        # Explicit unverified / skipped.
        if isinstance(cso, dict):
            lines.append(
                f"* Cross-split overlap: **{cso.get('status', 'unverified')}** — "
                f"{cso.get('reason', '')}\n\n"
            )
        else:
            lines.append(f"* Cross-split overlap: {cso}\n\n")
    u = audit["metrics_on_unique_images"]
    lines.append(
        f"\n### Metrics on unique images (first-occurrence dedup)\n\n"
        f"* n_unique = {u['n_unique_rows_kept']} "
        f"(real {u['per_class_counts']['real']}, AI {u['per_class_counts']['ai']}).\n"
        f"* Level-1 confusion: TP={u['level1_confusion']['tp']}, "
        f"FP={u['level1_confusion']['fp']}, TN={u['level1_confusion']['tn']}, "
        f"FN={u['level1_confusion']['fn']}.\n"
        f"* Verdict confusion (verdict ∈ {{ai_generated, deepfake}}): "
        f"TP={u['verdict_confusion']['tp']}, FP={u['verdict_confusion']['fp']}, "
        f"TN={u['verdict_confusion']['tn']}, FN={u['verdict_confusion']['fn']}.\n"
        f"* Real → Potential Deepfake (unique): {u['real_chain']['n_potential_deepfake']} / {u['real_chain']['n_real']}.\n"
        f"* AI → Level-1 miss (unique): {u['ai_chain']['n_missed_at_level1']} / {u['ai_chain']['n_ai']}.\n"
    )
    ci = audit["cluster_conservative_intervals"]
    lines.append("\n### Cluster-conservative Wilson intervals (cluster = digest)\n\n")
    lines.append(f"*Note: {ci['note']}*\n\n")
    for k in ("real_level1_positive", "real_potential_deepfake",
              "ai_level1_positive", "ai_potential_deepfake"):
        v = ci[k]
        lines.append(
            f"* {k}: {v['k_clusters_positive']}/{v['n_clusters']} clusters "
            f"= {v['rate']:.4f} [95% CI {v['wilson_95_lower']:.4f}, {v['wilson_95_upper']:.4f}]\n"
        )
    t = audit["trustmark_detections"]
    lines.append("\n### TrustMark detections\n\n")
    lines.append(f"* Detections in CSV: {t['n_detected']}\n")
    lines.append(f"* Class distribution of detections: {t['class_distribution']}\n")
    lines.append(f"* AI-origin registered (CSV field): {t['n_ai_origin_registered_from_csv']}\n")
    if "payload_frequencies" in t:
        lines.append(f"* Rows re-decoded: {t['rows_re_decoded']}\n")
        lines.append(f"* Registered hits (re-count): {t['registered_hits_recount']}\n\n")
        lines.append("Top recovered payloads (frequency):\n\n")
        for p, c in list(t["payload_frequencies"].items())[:20]:
            pr = repr(p)
            if len(pr) > 100:
                pr = pr[:97] + "..."
            lines.append(f"* `{pr}`: {c}\n")

    (args.out / "AUDIT.md").write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {args.out / 'AUDIT.md'}")
    print(f"Wrote {args.out / 'audit_summary.json'}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
