"""
Write the revised (deduplicated, image-disjoint) partitions as new
``datasets.save_to_disk`` splits, without touching the originals.

Each revised image is read from its representative location in the
*original* shards (``orig_split`` / ``orig_shard`` / ``orig_row_in_shard``
in ``revised_split_manifest.csv``), its SHA-256 is re-checked against the
manifest, and the unchanged encoded bytes are written to::

    <output-root>/<revised_split>/   (train | validation | test)

with columns ``image`` (bytes passed through, never re-encoded), ``label``
(``ClassLabel(real, ai)``, as before), ``sha256``, ``orig_split`` and
``orig_split_row_index``. Existing evaluation scripts read only ``image``
and ``label``, so they run unchanged by pointing ``--split-dir`` /
``--test-split-dir`` at the new folders.

Only the partitions named in ``--splits`` are written. The CF-384 threshold
workflow needs ``validation`` and ``test`` (~9 GB); ``train`` is needed only
to retrain the historical fine-tuned ViT comparator.

    python -m src.genai_detection.dataset_integrity.materialise_revised_split \\
        --revised-manifest results/dataset_integrity/revised_split_v1/revised_split_manifest.csv \\
        --data-root data/visual/combined_dataset \\
        --output-root data/visual/combined_dataset_dedup_v1 \\
        --splits validation test
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterator

import pandas as pd

from .arrow_reader import iter_shard_records


class DigestMismatch(RuntimeError):
    pass


def iter_revised_records(revised: pd.DataFrame, data_root: Path, split: str) -> Iterator[dict]:
    """Yield records of one revised partition in ``revised_row_index`` order.

    ``resplit.py`` orders each partition by the representatives' storage
    location, so shards are read once, sequentially, and every digest is
    verified against the manifest before it is yielded.
    """
    part = revised[revised["revised_split"] == split].sort_values("revised_row_index")
    if part.empty:
        return
    n_done = 0
    # Consecutive runs of rows that live in the same original shard
    keys = list(zip(part["orig_split"], part["orig_shard"]))
    runs: list[tuple[tuple[str, str], list[dict]]] = []
    for key, rec in zip(keys, part.to_dict("records")):
        if runs and runs[-1][0] == key:
            runs[-1][1].append(rec)
        else:
            runs.append((key, [rec]))
    seen_keys = set()
    for (orig_split, shard), recs in runs:
        if (orig_split, shard) in seen_keys:
            raise ValueError("revised manifest is not in storage order; regenerate it with resplit.py")
        seen_keys.add((orig_split, shard))
        want = {int(r["orig_row_in_shard"]): r for r in recs}
        found = 0
        for rec in iter_shard_records(data_root / orig_split / shard):
            r = want.get(rec.row_in_shard)
            if r is None:
                continue
            data = bytes(rec.image_bytes)
            if hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise DigestMismatch(
                    f"{orig_split}/{shard} row {rec.row_in_shard}: digest differs from manifest"
                )
            found += 1
            yield {
                "image": {"bytes": data, "path": None},
                "label": int(r["label"]),
                "sha256": r["sha256"],
                "orig_split": r["orig_split"],
                "orig_split_row_index": int(r["orig_split_row_index"]),
            }
        if found != len(want):
            raise RuntimeError(f"{orig_split}/{shard}: found {found} of {len(want)} rows")
        n_done += found
    if n_done != len(part):
        raise RuntimeError(f"{split}: wrote {n_done} of {len(part)} rows")


def materialise(revised_manifest: Path, data_root: Path, output_root: Path,
                splits: list[str], max_shard_size: str = "500MB") -> dict:
    from datasets import ClassLabel, Dataset, Features, Image as HFImage, Value

    if output_root.resolve() == data_root.resolve() or data_root.resolve() in output_root.resolve().parents:
        raise ValueError("output-root must be outside the original data-root")
    revised = pd.read_csv(revised_manifest, dtype={"sha256": str, "orig_shard": str})
    features = Features({
        "image": HFImage(decode=True),
        "label": ClassLabel(names=["real", "ai"]),
        "sha256": Value("string"),
        "orig_split": Value("string"),
        "orig_split_row_index": Value("int64"),
    })
    report = {}
    for split in splits:
        target = output_root / split
        if target.exists():
            raise FileExistsError(f"{target} exists; refusing to overwrite")
        ds = Dataset.from_generator(
            iter_revised_records, features=features,
            gen_kwargs={"revised": revised, "data_root": data_root, "split": split},
        )
        ds.save_to_disk(str(target), max_shard_size=max_shard_size)
        report[split] = {"rows": len(ds), "path": str(target)}
    (output_root / "materialisation.json").write_text(json.dumps({
        "revised_manifest": str(revised_manifest),
        "revised_manifest_sha256": hashlib.sha256(revised_manifest.read_bytes()).hexdigest(),
        "data_root": str(data_root),
        "splits": report,
        "bytes": "original encoded bytes, digest-verified, not re-encoded",
    }, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--revised-manifest", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["validation", "test"])
    args = ap.parse_args(argv)
    print(json.dumps(materialise(args.revised_manifest, args.data_root, args.output_root, args.splits), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
