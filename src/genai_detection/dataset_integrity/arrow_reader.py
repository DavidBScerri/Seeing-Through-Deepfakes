"""
Dependency-free reader for HuggingFace ``save_to_disk`` arrow shards.

Why this exists
===============

The dataset-integrity audit (examiner correction 3.1) has to hash every
image in the combined corpus. The existing evaluation code reads shards with
``pyarrow``; this module does the same job with the standard library only, so
the audit can run in a minimal Python (for example a sandbox without
``pyarrow`` wheels) next to the data. When ``pyarrow`` is available the unit
tests check that both readers return byte-identical records.

Scope
=====

A shard written by ``datasets`` is an Arrow IPC *stream*: a Schema message,
then one RecordBatch message per batch, then an end-of-stream marker. The
combined dataset has the schema::

    image: struct<bytes: binary, path: string>
    label: int64

The reader parses the Schema to locate the ``image.bytes`` and ``label``
buffers, so it does not rely on a hard-coded column order. It supports
``binary``/``large_binary`` image bytes and ``int8..int64`` labels, and it
refuses (raises ``ArrowFormatError``) on anything it does not understand —
compressed bodies, dictionary batches, unexpected types — rather than
guessing.

Nothing here modifies a shard: files are opened read-only and memory-mapped.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

__all__ = [
    "ArrowFormatError",
    "ShardRecord",
    "iter_shard_records",
    "split_shards",
]


class ArrowFormatError(ValueError):
    """Raised when a shard does not match the layout this reader supports."""


@dataclass(frozen=True)
class ShardRecord:
    row_in_shard: int
    image_bytes: memoryview | bytes | None
    label: int | None


# ---------------------------------------------------------------------------
# Minimal FlatBuffers access (only what the Arrow Message schema needs)
# ---------------------------------------------------------------------------


class _Table:
    __slots__ = ("buf", "pos", "vt", "vt_len")

    def __init__(self, buf, pos: int):
        self.buf = buf
        self.pos = pos
        soffset = struct.unpack_from("<i", buf, pos)[0]
        self.vt = pos - soffset
        self.vt_len = struct.unpack_from("<H", buf, self.vt)[0]

    def _field(self, idx: int) -> int:
        entry = 4 + 2 * idx
        if entry >= self.vt_len:
            return 0
        return struct.unpack_from("<H", self.buf, self.vt + entry)[0]

    def scalar(self, idx: int, fmt: str, default=0):
        off = self._field(idx)
        if not off:
            return default
        return struct.unpack_from("<" + fmt, self.buf, self.pos + off)[0]

    def _indirect(self, idx: int) -> int | None:
        off = self._field(idx)
        if not off:
            return None
        at = self.pos + off
        return at + struct.unpack_from("<I", self.buf, at)[0]

    def table(self, idx: int) -> "_Table | None":
        at = self._indirect(idx)
        return None if at is None else _Table(self.buf, at)

    def string(self, idx: int) -> str | None:
        at = self._indirect(idx)
        if at is None:
            return None
        n = struct.unpack_from("<I", self.buf, at)[0]
        return bytes(self.buf[at + 4: at + 4 + n]).decode("utf-8")

    def vector(self, idx: int) -> tuple[int, int]:
        """Returns (start_of_elements, length); (0, 0) if absent."""
        at = self._indirect(idx)
        if at is None:
            return 0, 0
        return at + 4, struct.unpack_from("<I", self.buf, at)[0]

    def table_vector(self, idx: int) -> list["_Table"]:
        start, n = self.vector(idx)
        out = []
        for i in range(n):
            at = start + 4 * i
            out.append(_Table(self.buf, at + struct.unpack_from("<I", self.buf, at)[0]))
        return out


# Arrow Message.header union type ids
_HDR_SCHEMA = 1
_HDR_DICTIONARY_BATCH = 2
_HDR_RECORD_BATCH = 3

# Arrow Type union ids (Schema.fbs)
_T_INT = 2
_T_BINARY = 4
_T_UTF8 = 5
_T_STRUCT = 13
_T_LARGE_BINARY = 19
_T_LARGE_UTF8 = 20

# Buffers per node for each supported type (validity + data buffers)
_BUFFERS_PER_TYPE = {
    _T_INT: 2,            # validity, values
    _T_BINARY: 3,         # validity, offsets, data
    _T_UTF8: 3,
    _T_LARGE_BINARY: 3,
    _T_LARGE_UTF8: 3,
    _T_STRUCT: 1,         # validity
}


@dataclass
class _FlatField:
    path: str
    type_id: int
    int_bits: int = 0
    int_signed: bool = True
    node_index: int = 0
    buffer_index: int = 0


def _flatten_schema(schema: _Table) -> list[_FlatField]:
    """Depth-first flatten of schema fields, matching Arrow's node/buffer order."""
    flat: list[_FlatField] = []
    counters = {"node": 0, "buffer": 0}

    def visit(field: _Table, prefix: str) -> None:
        name = field.string(0) or ""
        type_id = field.scalar(2, "B")  # type_type
        if type_id not in _BUFFERS_PER_TYPE:
            raise ArrowFormatError(
                f"unsupported Arrow type id {type_id} for field '{prefix}{name}'"
            )
        if field.table(4) is not None:  # dictionary encoding
            raise ArrowFormatError(f"dictionary-encoded field '{prefix}{name}' not supported")
        ff = _FlatField(
            path=f"{prefix}{name}",
            type_id=type_id,
            node_index=counters["node"],
            buffer_index=counters["buffer"],
        )
        if type_id == _T_INT:
            int_type = field.table(3)
            ff.int_bits = int_type.scalar(0, "i") if int_type else 0
            ff.int_signed = bool(int_type.scalar(1, "B")) if int_type else True
        flat.append(ff)
        counters["node"] += 1
        counters["buffer"] += _BUFFERS_PER_TYPE[type_id]
        for child in field.table_vector(5):
            visit(child, ff.path + ".")

    for f in schema.table_vector(1):
        visit(f, "")
    return flat


_INT_FMT = {(8, True): "b", (8, False): "B", (16, True): "h", (16, False): "H",
            (32, True): "i", (32, False): "I", (64, True): "q", (64, False): "Q"}


def _is_valid(buf, validity_off: int, validity_len: int, i: int) -> bool:
    if validity_len == 0:
        return True
    return bool(buf[validity_off + (i >> 3)] >> (i & 7) & 1)


def _iter_messages(buf) -> Iterator[tuple[_Table, int, int]]:
    """Yields (message_table, body_offset, body_length)."""
    pos = 0
    size = len(buf)
    while pos + 4 <= size:
        (word,) = struct.unpack_from("<I", buf, pos)
        if word == 0xFFFFFFFF:
            (meta_len,) = struct.unpack_from("<i", buf, pos + 4)
            pos += 8
        else:  # pre-0.15 stream without continuation marker
            meta_len = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
        if meta_len == 0:
            return  # end-of-stream
        meta_start = pos
        root = struct.unpack_from("<I", buf, meta_start)[0]
        msg = _Table(buf, meta_start + root)
        body_len = msg.scalar(3, "q")
        body_off = meta_start + meta_len
        yield msg, body_off, body_len
        pos = body_off + body_len


def iter_shard_records(path: str | os.PathLike, *, image_field: str = "image.bytes",
                       label_field: str = "label", copy: bool = False,
                       use_mmap: bool = False) -> Iterator[ShardRecord]:
    """Stream ``(row_in_shard, image_bytes, label)`` from one arrow shard.

    ``image_bytes`` is a zero-copy ``memoryview`` unless ``copy=True``; it is
    only valid until the next record is requested, so hash it
    (``hashlib.sha256(rec.image_bytes)``) or copy it straight away.

    By default the shard is read into memory (~0.5 GB per shard here).
    ``use_mmap=True`` memory-maps it instead; avoid that on cloud-synced or
    virtualised file systems (iCloud placeholders accessed through a VM
    raise SIGBUS when mapped).
    """
    with open(path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        if size == 0:
            raise ArrowFormatError(f"{path} is empty (an undownloaded cloud placeholder?)")
        if use_mmap:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                buf = memoryview(mm)
                try:
                    yield from _iter_buffer(buf, image_field, label_field, copy)
                finally:
                    buf.release()
            return
        data = fh.read()
    if len(data) != size:
        raise ArrowFormatError(f"short read on {path}: {len(data)} of {size} bytes")
    buf = memoryview(data)
    try:
        yield from _iter_buffer(buf, image_field, label_field, copy)
    finally:
        buf.release()


def _iter_buffer(buf, image_field: str, label_field: str, copy: bool) -> Iterator[ShardRecord]:
    fields: dict[str, _FlatField] | None = None
    row = 0
    for msg, body_off, body_len in _iter_messages(buf):
        header_type = msg.scalar(1, "B")
        header = msg.table(2)
        if header_type == _HDR_SCHEMA:
            fields = {f.path: f for f in _flatten_schema(header)}
            for needed in (image_field, label_field):
                if needed not in fields:
                    raise ArrowFormatError(
                        f"field '{needed}' not in shard schema {sorted(fields)}"
                    )
            img_f = fields[image_field]
            lab_f = fields[label_field]
            if img_f.type_id not in (_T_BINARY, _T_LARGE_BINARY):
                raise ArrowFormatError(f"'{image_field}' is not a binary column")
            if lab_f.type_id != _T_INT:
                raise ArrowFormatError(f"'{label_field}' is not an integer column")
            continue
        if header_type == _HDR_DICTIONARY_BATCH:
            raise ArrowFormatError("dictionary batches are not supported")
        if header_type != _HDR_RECORD_BATCH:
            continue
        if fields is None:
            raise ArrowFormatError("record batch before schema")
        if header.table(3) is not None:
            raise ArrowFormatError("compressed record batches are not supported")
        n_rows = header.scalar(0, "q")
        bstart, bcount = header.vector(2)

        def buffer(i: int) -> tuple[int, int]:
            if i >= bcount:
                raise ArrowFormatError("buffer index out of range")
            off, length = struct.unpack_from("<qq", buf, bstart + 16 * i)
            return body_off + off, length

        img_f = fields[image_field]
        lab_f = fields[label_field]
        # Parent struct validity (image itself may be null)
        parent_path = image_field.rsplit(".", 1)[0] if "." in image_field else None
        parent = fields.get(parent_path) if parent_path else None
        p_val = buffer(parent.buffer_index) if parent else (0, 0)
        i_val = buffer(img_f.buffer_index)
        i_offs, i_offs_len = buffer(img_f.buffer_index + 1)
        i_data, _ = buffer(img_f.buffer_index + 2)
        off_w = 8 if img_f.type_id == _T_LARGE_BINARY else 4
        if i_offs_len < (n_rows + 1) * off_w:
            raise ArrowFormatError("offset buffer shorter than expected")
        off_fmt = "<q" if off_w == 8 else "<i"
        l_val = buffer(lab_f.buffer_index)
        l_data, _ = buffer(lab_f.buffer_index + 1)
        l_fmt = "<" + _INT_FMT[(lab_f.int_bits, lab_f.int_signed)]
        l_w = lab_f.int_bits // 8

        for i in range(n_rows):
            if _is_valid(buf, *p_val, i) and _is_valid(buf, *i_val, i):
                a = struct.unpack_from(off_fmt, buf, i_offs + i * off_w)[0]
                b = struct.unpack_from(off_fmt, buf, i_offs + (i + 1) * off_w)[0]
                img = buf[i_data + a: i_data + b]
                if copy:
                    img = bytes(img)
            else:
                img = None
            if _is_valid(buf, *l_val, i):
                label = struct.unpack_from(l_fmt, buf, l_data + i * l_w)[0]
            else:
                label = None
            yield ShardRecord(row, img, label)
            if isinstance(img, memoryview):
                img.release()
            row += 1


def split_shards(split_dir: str | os.PathLike) -> list[str]:
    """Shard filenames of a ``save_to_disk`` split, in dataset order.

    Uses ``state.json`` (as ``visual_module.evaluation.iter_split_images``
    does) so ``cache-*.arrow`` files are never read by mistake.
    """
    split_dir = Path(split_dir)
    state = split_dir / "state.json"
    if state.exists():
        return [e["filename"] for e in json.loads(state.read_text())["_data_files"]]
    return sorted(
        p.name for p in split_dir.glob("*.arrow") if not p.name.startswith("cache-")
    )
