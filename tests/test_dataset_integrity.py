"""Tests for the correction-3.1 dataset-integrity tools.

A small synthetic corpus is written with ``datasets.save_to_disk`` (same
layout as data/visual/combined_dataset) with planted duplicates:

* within-train copies, a train/test copy, a validation/test copy,
* a three-way copy, and a digest carrying both labels.
"""

from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import pandas as pd
import pytest

datasets = pytest.importorskip("datasets")
pa = pytest.importorskip("pyarrow")
from PIL import Image  # noqa: E402

from src.genai_detection.dataset_integrity import duplicate_audit as audit  # noqa: E402
from src.genai_detection.dataset_integrity.arrow_reader import (  # noqa: E402
    ArrowFormatError,
    iter_shard_records,
    split_shards,
)
from src.genai_detection.dataset_integrity.hash_manifest import build_manifest  # noqa: E402
from src.genai_detection.dataset_integrity.resplit import build_revised_split, verify  # noqa: E402


def _png(seed: int) -> bytes:
    arr = (np.random.default_rng(seed).random((8, 8, 3)) * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _save_split(path, records):
    from datasets import ClassLabel, Dataset, Features, Image as HFImage

    feats = Features({"image": HFImage(), "label": ClassLabel(names=["real", "ai"])})
    ds = Dataset.from_dict(
        {"image": [{"bytes": b, "path": None} for b, _ in records],
         "label": [lab for _, lab in records]},
        features=feats,
    )
    ds.save_to_disk(str(path), max_shard_size="2KB")  # force several shards


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("combined")
    uniq = {i: _png(i) for i in range(200)}
    # label = i % 2 for unique images
    train = [(uniq[i], i % 2) for i in range(0, 80)]
    train += [(uniq[0], 0), (uniq[0], 0), (uniq[1], 1)]      # within-train copies
    train += [(uniq[150], 0)]                                 # train/test copy
    train += [(uniq[170], 0)]                                 # three-way copy
    train += [(uniq[190], 0)]                                 # label conflict (with test)
    val = [(uniq[i], i % 2) for i in range(100, 130)]
    val += [(uniq[160], 0), (uniq[170], 0)]                   # val/test, three-way
    test = [(uniq[i], i % 2) for i in range(140, 180)]
    test += [(uniq[141], 1)]                                  # within-test copy
    test += [(uniq[190], 1)]                                  # label conflict (with train)
    for name, recs in (("train", train), ("validation", val), ("test", test)):
        _save_split(root / name, recs)
    out = tmp_path_factory.mktemp("out")
    manifest = build_manifest(root, ["train", "validation", "test"], out, log=lambda m: None)
    return {"root": root, "out": out, "manifest": manifest,
            "n": {"train": len(train), "validation": len(val), "test": len(test)}}


def test_reader_matches_pyarrow(corpus):
    split_dir = corpus["root"] / "train"
    shards = split_shards(split_dir)
    assert len(shards) > 1
    for shard in shards:
        ref = []
        with pa.memory_map(str(split_dir / shard)) as src:
            for batch in pa.ipc.open_stream(src):
                for rec, lab in zip(batch.column("image").to_pylist(), batch.column("label").to_pylist()):
                    ref.append((hashlib.sha256(rec["bytes"]).hexdigest(), lab))
        for use_mmap in (False, True):
            mine = [(hashlib.sha256(r.image_bytes).hexdigest(), r.label)
                    for r in iter_shard_records(split_dir / shard, use_mmap=use_mmap)]
            assert mine == ref


def test_reader_rejects_empty_placeholder(tmp_path):
    p = tmp_path / "data-00000-of-00001.arrow"
    p.write_bytes(b"")
    with pytest.raises(ArrowFormatError):
        list(iter_shard_records(p))


def test_manifest_rows_and_indices(corpus):
    df = audit.load_manifest(corpus["manifest"])
    for split, n in corpus["n"].items():
        sub = df[df["split"] == split]
        assert len(sub) == n
        assert sub["split_row_index"].tolist() == list(range(n))
    # resumable: a second run re-uses parts and yields the identical manifest
    before = corpus["manifest"].read_bytes()
    build_manifest(corpus["root"], ["train", "validation", "test"], corpus["out"], log=lambda m: None)
    assert corpus["manifest"].read_bytes() == before


def test_within_and_cross_split_counts(corpus):
    s = audit.run_audit(corpus["manifest"], corpus["out"] / "audit", None, None, None)
    w = s["within_split"]
    assert w["train"]["n_redundant_copies"] == 3        # uniq0 x2, uniq1 x1
    assert w["train"]["n_digests_with_duplicates"] == 2
    assert w["test"]["n_redundant_copies"] == 1
    assert w["validation"]["n_redundant_copies"] == 0
    pw = s["cross_split"]["pairwise"]
    assert pw["train&test"]["n_shared_digests"] == 3     # 150, 170, 190
    assert pw["validation&test"]["n_shared_digests"] == 2  # 160, 170
    assert pw["train&validation"]["n_shared_digests"] == 1  # 170
    assert s["cross_split"]["all_three"]["n_shared_digests"] == 1
    assert s["corpus"]["n_label_conflict_digests"] == 1
    assert (corpus["out"] / "audit" / "AUDIT.md").exists()


def test_resplit_is_image_disjoint_and_deterministic(corpus):
    df = audit.load_manifest(corpus["manifest"])
    rev1, ra1, s1 = build_revised_split(df, seed=42)
    rev2, _, _ = build_revised_split(df.sample(frac=1, random_state=0), seed=42)
    rev3, _, _ = build_revised_split(df, seed=7)
    assert s1["verification"]["passed"]
    assert rev1["sha256"].is_unique
    pd.testing.assert_frame_equal(rev1.reset_index(drop=True), rev2.reset_index(drop=True))
    assert not rev1[["sha256", "revised_split"]].equals(rev3[["sha256", "revised_split"]])
    # label conflict excluded everywhere
    conflict = hashlib.sha256(_png(190)).hexdigest()
    assert conflict not in set(rev1["sha256"])
    assert set(ra1.loc[ra1["sha256"] == conflict, "status"]) == {"excluded_label_conflict"}
    # every original row is accounted for
    assert len(ra1) == len(df)
    assert s1["row_status_counts"]["kept"] == len(rev1)
    # stratification: class shares per partition close to overall
    overall = rev1["label"].mean()
    for split in ("train", "validation", "test"):
        part = rev1[rev1["revised_split"] == split]
        assert abs(part["label"].mean() - overall) < 0.1


def test_resplit_balance_option(corpus):
    df = audit.load_manifest(corpus["manifest"])
    rev, ra, s = build_revised_split(df, seed=42, balance=True)
    for split in ("train", "validation", "test"):
        part = rev[rev["revised_split"] == split]
        assert (part["label"] == 0).sum() == (part["label"] == 1).sum()
    assert verify(rev)["passed"]
    assert (ra["status"] == "excluded_balance").sum() == s["balance_digests_excluded"]


def test_verify_detects_leak():
    bad = pd.DataFrame({"sha256": ["a", "a", "b"], "revised_split": ["train", "test", "test"]})
    assert not verify(bad)["passed"]


def test_materialise_preserves_bytes_and_originals(corpus, tmp_path):
    from datasets import load_from_disk

    from src.genai_detection.dataset_integrity.materialise_revised_split import materialise

    df = audit.load_manifest(corpus["manifest"])
    rev, _, _ = build_revised_split(df, seed=42)
    rev_path = tmp_path / "revised.csv"
    rev.to_csv(rev_path, index=False)

    def tree_digest(root):
        h = hashlib.sha256()
        for p in sorted(root.rglob("*")):
            if p.is_file():
                h.update(p.name.encode())
                h.update(p.read_bytes())
        return h.hexdigest()

    before = tree_digest(corpus["root"])
    out_root = tmp_path / "dedup"
    materialise(rev_path, corpus["root"], out_root, ["validation", "test"], max_shard_size="2KB")
    assert tree_digest(corpus["root"]) == before
    for split in ("validation", "test"):
        ds = load_from_disk(str(out_root / split))
        expected = rev[rev["revised_split"] == split].sort_values("revised_row_index")
        assert len(ds) == len(expected)
        got = []
        for shard in split_shards(out_root / split):
            got += [(hashlib.sha256(r.image_bytes).hexdigest(), r.label)
                    for r in iter_shard_records(out_root / split / shard)]
        assert got == list(zip(expected["sha256"], expected["label"].astype(int)))
    with pytest.raises(FileExistsError):
        materialise(rev_path, corpus["root"], out_root, ["test"])
    with pytest.raises(ValueError):
        materialise(rev_path, corpus["root"], corpus["root"] / "x", ["test"])


def test_historical_exposure_and_sensitivity(corpus, tmp_path):
    df = audit.load_manifest(corpus["manifest"])
    val = df[df["split"] == "validation"]
    tst = df[df["split"] == "test"]
    rng = np.random.default_rng(0)
    calib = pd.DataFrame({
        "index": val["split_row_index"].values,
        "label": val["label"].values,
        "effective_prob": np.clip(val["label"].values * 0.6 + rng.random(len(val)) * 0.5, 0, 1),
    })
    test = pd.DataFrame({
        "row_index": tst["split_row_index"].values,
        "shard_bytes_sha256": tst["sha256"].values,
        "label": tst["label"].values,
        "p_v_effective": np.clip(tst["label"].values * 0.6 + rng.random(len(tst)) * 0.5, 0, 1),
        "verdict_type": np.where(rng.random(len(tst)) > 0.5, "deepfake", "inconclusive"),
    })
    cpath, tpath = tmp_path / "c.csv", tmp_path / "t.csv"
    calib.to_csv(cpath, index=False)
    test.to_csv(tpath, index=False)
    s = audit.run_audit(corpus["manifest"], tmp_path / "a", cpath, tpath, 0.5)
    cs, tc = s["calibration_sample"], s["test_cohort"]
    assert cs["label_mismatches_vs_manifest"] == 0
    assert cs["n_rows_digest_in_test"] == 2           # 160 and 170
    assert cs["n_rows_digest_in_train"] == 1          # 170
    assert tc["digest_mismatches_vs_recorded_sha256"] == 0
    assert tc["n_rows_digest_in_train"] == 3          # 150, 170, 190
    assert tc["n_rows_digest_in_validation"] == 2     # 160, 170
    assert tc["n_rows_digest_in_calibration_sample"] == 2
    m = tc["metrics_at_historical_threshold"]
    assert m["all_rows"]["n"] == len(tst)
    assert m["one_row_per_digest"]["n"] == len(tst) - 1
    assert m["unique_and_absent_from_train_and_validation"]["n"] == len(tst) - 1 - 4
    json.dumps(s)  # serialisable


def test_youden_tie_break_prefers_higher_threshold():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    r = audit.youden_threshold(labels, scores)
    assert r["youden_j"] == 1.0
    assert r["threshold"] == 0.8   # 0.3..0.8 all give J=1 among candidates; highest wins
