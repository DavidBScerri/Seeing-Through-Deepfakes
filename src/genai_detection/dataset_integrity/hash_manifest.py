"""
Build a per-image SHA-256 manifest of the combined dataset (correction 3.1).

One row per stored image, in the dataset's own iteration order::

    split, split_row_index, shard, row_in_shard, label, sha256, n_bytes

* ``split_row_index`` is the 0-based position of the row when the split is
  streamed shard by shard. It is the same index that
  ``visual_threshold_calibration_validation.py`` wrote as ``index`` and that
  ``full_test_pipeline_evaluation.py`` wrote as ``row_index``, so historical
  per-image results can be joined to the manifest.
* ``sha256`` is computed over the raw encoded bytes in ``image.bytes`` —
  the same buffer every analyser received, and the same definition used by
  the earlier ``audit_full_test_results.py`` (``shard_bytes_sha256``). It is
  an *exact-content* hash: re-encoded or resized copies of the same picture
  have different digests and are not detected here.

The run is resumable: each shard is written to ``parts/<split>/<shard>.csv``
once it has been hashed completely, and finished shards are skipped on the
next run. Shards are opened read-only; nothing in the dataset is modified.

    python -m src.genai_detection.dataset_integrity.hash_manifest \\
        --data-root data/visual/combined_dataset \\
        --splits validation test train \\
        --output-dir results/dataset_integrity
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    # Allow running as a plain script next to the data (no package install).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from arrow_reader import ArrowFormatError, iter_shard_records, split_shards  # type: ignore
else:
    from .arrow_reader import ArrowFormatError, iter_shard_records, split_shards

MANIFEST_COLUMNS = [
    "split", "split_row_index", "shard", "row_in_shard", "label", "sha256", "n_bytes",
]
DEFAULT_SPLITS = ("train", "validation", "test")


def hash_shard(shard_path: Path) -> list[dict]:
    rows = []
    for rec in iter_shard_records(shard_path):
        if rec.image_bytes is None:
            digest, n = "", 0
        else:
            digest = hashlib.sha256(rec.image_bytes).hexdigest()
            n = len(rec.image_bytes)
        rows.append({
            "row_in_shard": rec.row_in_shard,
            "label": "" if rec.label is None else int(rec.label),
            "sha256": digest,
            "n_bytes": n,
        })
    return rows


def _write_part(path: Path, split: str, shard: str, rows: list[dict]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "shard", "row_in_shard", "label", "sha256", "n_bytes"])
        for r in rows:
            w.writerow([split, shard, r["row_in_shard"], r["label"], r["sha256"], r["n_bytes"]])
    os.replace(tmp, path)


def _read_part(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def build_manifest(data_root: Path, splits: list[str], output_dir: Path,
                   log=print, skip_unreadable: bool = False) -> Path | None:
    """Hash every shard, then merge. With ``skip_unreadable`` a shard that
    cannot be read yet (e.g. still downloading from iCloud) is skipped and
    the merge is postponed; rerun until it returns a path."""
    parts_root = output_dir / "parts"
    progress = {}
    pending: list[str] = []
    for split in splits:
        split_dir = data_root / split
        shards = split_shards(split_dir)
        progress[split] = {"n_shards": len(shards), "done": 0}
        for k, shard in enumerate(shards):
            part = parts_root / split / f"{shard}.csv"
            if part.exists():
                progress[split]["done"] += 1
                continue
            t0 = time.perf_counter()
            try:
                rows = hash_shard(split_dir / shard)
            except (OSError, ArrowFormatError) as exc:
                if not skip_unreadable:
                    raise
                pending.append(f"{split}/{shard}")
                log(f"[{split}] {shard}: not readable yet ({type(exc).__name__}: {exc})")
                continue
            _write_part(part, split, shard, rows)
            progress[split]["done"] += 1
            log(f"[{split}] {k + 1}/{len(shards)} {shard}: {len(rows)} rows "
                f"in {time.perf_counter() - t0:.1f}s")

    if pending:
        log(f"{len(pending)} shard(s) pending; manifest not merged yet")
        return None

    # Merge in dataset order, assigning split_row_index.
    manifest = output_dir / "manifest_original.csv"
    tmp = manifest.with_suffix(".csv.tmp")
    counts = {}
    with tmp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        for split in splits:
            idx = 0
            for shard in split_shards(data_root / split):
                for r in _read_part(parts_root / split / f"{shard}.csv"):
                    w.writerow({
                        "split": split, "split_row_index": idx, "shard": shard,
                        "row_in_shard": r["row_in_shard"], "label": r["label"],
                        "sha256": r["sha256"], "n_bytes": r["n_bytes"],
                    })
                    idx += 1
            counts[split] = idx
    os.replace(tmp, manifest)
    (output_dir / "manifest_original.meta.json").write_text(json.dumps({
        "hash": "sha256 over raw image.bytes of each arrow record",
        "data_root": str(data_root),
        "splits": splits,
        "rows_per_split": counts,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }, indent=2))
    log(f"wrote {manifest} ({counts})")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", type=Path, required=True,
                    help="Directory holding the train/validation/test split folders.")
    ap.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--skip-unreadable", action="store_true",
                    help="Skip shards that cannot be read yet and exit with status 3 "
                         "(rerun later; finished shards are not re-hashed).")
    args = ap.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = build_manifest(args.data_root, args.splits, args.output_dir,
                         log=lambda m: print(m, flush=True),
                         skip_unreadable=args.skip_unreadable)
    return 0 if out is not None else 3


if __name__ == "__main__":
    raise SystemExit(main())
