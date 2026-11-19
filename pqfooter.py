"""Rebuild the footer of a Parquet file whose writer was killed before close().

pyarrow's ParquetWriter writes "PAR1", then each row group's column chunks as
pages, and the footer (FileMetaData) only in close().  When the process dies,
every row group that was written is still on disk, but no reader can open the
file ("Parquet magic bytes not found in footer").  This module scans the page
headers, groups pages into column chunks and row groups using the schema of a
template file, and writes a footer for the complete row groups.

No dependency beyond pyarrow (used for decompression and for the template).
Only the Thrift compact protocol subset Parquet metadata uses is implemented.
"""

from __future__ import annotations

import io
import struct

# --------------------------------------------------------------------------
# Thrift compact protocol: generic read/write that keeps field types, so a
# parsed struct re-serialises to the same bytes.
# A struct is a list of [field_id, ctype, value]; a list value is (elem_ctype, [values]).
# --------------------------------------------------------------------------

T_STOP, T_TRUE, T_FALSE, T_BYTE, T_I16, T_I32, T_I64, T_DOUBLE, T_BINARY, T_LIST, T_SET, T_MAP, T_STRUCT = range(13)


class ThriftError(ValueError):
    pass


class _Reader:
    def __init__(self, buf: bytes, pos: int = 0, end: int | None = None):
        self.b = buf
        self.p = pos
        self.end = len(buf) if end is None else end

    def byte(self) -> int:
        if self.p >= self.end:
            raise ThriftError("unexpected end of data")
        v = self.b[self.p]
        self.p += 1
        return v

    def varint(self) -> int:
        shift = 0
        out = 0
        while True:
            c = self.byte()
            out |= (c & 0x7F) << shift
            if not c & 0x80:
                return out
            shift += 7
            if shift > 70:
                raise ThriftError("varint too long")

    def zigzag(self) -> int:
        n = self.varint()
        return (n >> 1) ^ -(n & 1)

    def raw(self, n: int) -> bytes:
        if n < 0 or self.p + n > self.end:
            raise ThriftError("binary runs past end of data")
        v = self.b[self.p : self.p + n]
        self.p += n
        return v

    def value(self, ctype: int, depth: int):
        if depth > 32:
            raise ThriftError("nesting too deep")
        if ctype in (T_TRUE, T_FALSE):  # only reached for list elements
            return self.byte() == 1
        if ctype == T_BYTE:
            return struct.unpack("b", self.raw(1))[0]
        if ctype in (T_I16, T_I32, T_I64):
            return self.zigzag()
        if ctype == T_DOUBLE:
            return struct.unpack("<d", self.raw(8))[0]
        if ctype == T_BINARY:
            return self.raw(self.varint())
        if ctype in (T_LIST, T_SET):
            h = self.byte()
            size = h >> 4
            et = h & 0x0F
            if size == 15:
                size = self.varint()
            if size > self.end - self.p and et not in (T_STRUCT,):
                # every element takes at least one byte
                raise ThriftError("list longer than data")
            return (et, [self.value(et, depth + 1) for _ in range(size)])
        if ctype == T_STRUCT:
            return self.struct(depth + 1)
        raise ThriftError(f"unsupported thrift type {ctype}")

    def struct(self, depth: int = 0) -> list:
        fields = []
        last = 0
        while True:
            h = self.byte()
            if h == T_STOP:
                return fields
            ctype = h & 0x0F
            delta = h >> 4
            fid = last + delta if delta else self.zigzag()
            if ctype in (T_TRUE, T_FALSE):
                val = ctype == T_TRUE
            else:
                val = self.value(ctype, depth)
            fields.append([fid, ctype, val])
            last = fid


class _Writer:
    def __init__(self):
        self.o = io.BytesIO()

    def varint(self, n: int) -> None:
        while True:
            if n < 0x80:
                self.o.write(bytes([n]))
                return
            self.o.write(bytes([(n & 0x7F) | 0x80]))
            n >>= 7

    def zigzag(self, n: int) -> None:
        self.varint((n << 1) ^ (n >> 63))

    def value(self, ctype: int, v) -> None:
        if ctype in (T_TRUE, T_FALSE):
            self.o.write(bytes([1 if v else 2]))
        elif ctype == T_BYTE:
            self.o.write(struct.pack("b", v))
        elif ctype in (T_I16, T_I32, T_I64):
            self.zigzag(v)
        elif ctype == T_DOUBLE:
            self.o.write(struct.pack("<d", v))
        elif ctype == T_BINARY:
            self.varint(len(v))
            self.o.write(v)
        elif ctype in (T_LIST, T_SET):
            et, items = v
            if len(items) < 15:
                self.o.write(bytes([(len(items) << 4) | et]))
            else:
                self.o.write(bytes([0xF0 | et]))
                self.varint(len(items))
            for it in items:
                self.value(et, it)
        elif ctype == T_STRUCT:
            self.struct(v)
        else:
            raise ThriftError(f"unsupported thrift type {ctype}")

    def struct(self, fields: list) -> None:
        last = 0
        for fid, ctype, val in sorted(fields, key=lambda f: f[0]):
            wt = (T_TRUE if val else T_FALSE) if ctype in (T_TRUE, T_FALSE) else ctype
            delta = fid - last
            if 0 < delta <= 15:
                self.o.write(bytes([(delta << 4) | wt]))
            else:
                self.o.write(bytes([wt]))
                self.zigzag(fid)
            if ctype not in (T_TRUE, T_FALSE):
                self.value(ctype, val)
            last = fid
        self.o.write(b"\x00")


def thrift_read_struct(buf: bytes, pos: int = 0, end: int | None = None) -> tuple[list, int]:
    r = _Reader(buf, pos, end)
    s = r.struct()
    return s, r.p


def thrift_write_struct(fields: list) -> bytes:
    w = _Writer()
    w.struct(fields)
    return w.o.getvalue()


def fget(fields: list, fid: int, default=None):
    for f in fields:
        if f[0] == fid:
            return f[2]
    return default


def fset(fields: list, fid: int, ctype: int, val) -> None:
    for f in fields:
        if f[0] == fid:
            f[1], f[2] = ctype, val
            return
    fields.append([fid, ctype, val])


# --------------------------------------------------------------------------
# Parquet structures (field ids from parquet.thrift)
# --------------------------------------------------------------------------

PAGE_DATA, PAGE_INDEX, PAGE_DICT, PAGE_DATA_V2 = 0, 1, 2, 3
CODEC_NAMES = {0: None, 1: "snappy", 2: "gzip", 4: "brotli", 6: "zstd", 7: "lz4_raw"}
ENC_RLE = 3
REP_REQUIRED, REP_OPTIONAL, REP_REPEATED = 0, 1, 2
MAGIC = b"PAR1"


class FooterError(ValueError):
    pass


def read_footer(data: bytes) -> list | None:
    """FileMetaData of an intact file, or None if the tail is not a footer."""
    if len(data) < 12 or data[-4:] != MAGIC or data[:4] != MAGIC:
        return None
    n = struct.unpack("<I", data[-8:-4])[0]
    if n <= 0 or n > len(data) - 12:
        return None
    try:
        fmd, end = thrift_read_struct(data, len(data) - 8 - n, len(data) - 8)
    except ThriftError:
        return None
    return fmd


def schema_leaves(fmd: list) -> list[dict]:
    """Leaf columns in file order with path, physical type and max levels."""
    elems = fget(fmd, 2)[1]
    leaves: list[dict] = []
    pos = 0

    def walk(path, rep, dfn):
        nonlocal pos
        el = elems[pos]
        pos += 1
        name = fget(el, 4).decode()
        repetition = fget(el, 3, REP_REQUIRED)
        r = rep + (1 if repetition == REP_REPEATED else 0)
        d = dfn + (1 if repetition in (REP_OPTIONAL, REP_REPEATED) else 0)
        nchild = fget(el, 5)
        if nchild:
            for _ in range(nchild):
                walk(path + [name], r, d)
        else:
            leaves.append({"path": path + [name], "type": fget(el, 1), "max_rep": r, "max_def": d})

    root = elems[0]
    pos = 1
    for _ in range(fget(root, 5) or 0):
        walk([], 0, 0)
    return leaves


def scan_pages(data: bytes, start: int = 4) -> tuple[list[dict], int]:
    """All complete pages from `start`; returns pages and the offset where scanning stopped."""
    pages = []
    p = start
    n = len(data)
    while p < n:
        try:
            hdr, body = thrift_read_struct(data, p, n)
        except ThriftError:
            break
        ptype = fget(hdr, 1)
        usize = fget(hdr, 2)
        csize = fget(hdr, 3)
        if (ptype not in (PAGE_DATA, PAGE_INDEX, PAGE_DICT, PAGE_DATA_V2)
                or not isinstance(csize, int) or not isinstance(usize, int)):
            break  # not a page header (e.g. footer bytes)
        if csize < 0 or usize < 0 or body + csize > n:
            break  # page cut off by the crash
        page = {"offset": p, "hdr_len": body - p, "type": ptype, "usize": usize, "csize": csize, "body": body}
        if ptype == PAGE_DATA:
            dh = fget(hdr, 5)
            if dh is None:
                break
            page.update(num_values=fget(dh, 1), encoding=fget(dh, 2), level_encs={fget(dh, 3), fget(dh, 4)})
        elif ptype == PAGE_DATA_V2:
            dh = fget(hdr, 8)
            if dh is None:
                break
            page.update(num_values=fget(dh, 1), num_rows=fget(dh, 3), encoding=fget(dh, 4),
                        rep_len=fget(dh, 6), def_len=fget(dh, 5), level_encs={ENC_RLE})
        elif ptype == PAGE_DICT:
            dh = fget(hdr, 7)
            if dh is None:
                break
            page.update(num_values=fget(dh, 1), encoding=fget(dh, 2))
        pages.append(page)
        p = body + csize
    return pages, p


def _bit_width(n: int) -> int:
    return n.bit_length()


def _count_zero_levels(buf: bytes, pos: int, end: int, bit_width: int, count: int) -> int:
    """Count level values equal to 0 in an RLE/bit-packed hybrid run of `count` values."""
    zeros = 0
    seen = 0
    r = _Reader(buf, pos, end)
    byte_w = (bit_width + 7) // 8
    mask = (1 << bit_width) - 1
    while seen < count:
        h = r.varint()
        if h & 1:
            groups = h >> 1
            raw = r.raw(groups * bit_width)
            big = int.from_bytes(raw, "little")
            nvals = groups * 8
            for i in range(nvals):
                if seen >= count:
                    break
                if (big >> (i * bit_width)) & mask == 0:
                    zeros += 1
                seen += 1
        else:
            run = h >> 1
            v = int.from_bytes(r.raw(byte_w), "little") if byte_w else 0
            take = min(run, count - seen)
            if v == 0:
                zeros += take
            seen += take
            if run == 0:
                raise ThriftError("empty RLE run")
    return zeros


def _decompress(data: bytes, page: dict, codec: int) -> bytes:
    raw = data[page["body"] : page["body"] + page["csize"]]
    name = CODEC_NAMES.get(codec, "unknown")
    if name is None:
        return raw
    import pyarrow as pa

    return pa.decompress(raw, decompressed_size=page["usize"], codec=name, asbytes=True)


def page_rows(data: bytes, page: dict, leaf: dict, codec: int) -> int:
    """Number of rows a data page holds for a column with this leaf's levels."""
    if page["type"] == PAGE_DATA_V2:
        return page["num_rows"]
    if leaf["max_rep"] == 0:
        return page["num_values"]
    body = _decompress(data, page, codec)
    n = struct.unpack("<I", body[:4])[0]
    if 4 + n > len(body):
        raise ThriftError("repetition levels longer than page")
    return _count_zero_levels(body, 4, 4 + n, _bit_width(leaf["max_rep"]), page["num_values"])


def detect_codec(data: bytes, pages: list[dict]) -> int:
    """Codec id that decompresses the first data page to its declared size."""
    import pyarrow as pa

    probe = next((p for p in pages if p["type"] in (PAGE_DATA, PAGE_DICT)), None)
    if probe is None:
        raise FooterError("no complete page in file")
    for cid in (1, 6, 2, 7, 4):
        try:
            out = _decompress(data, probe, cid)
            if len(out) == probe["usize"]:
                return cid
        except Exception:
            continue
    if probe["usize"] == probe["csize"]:
        return 0
    raise FooterError("could not identify the compression codec")


def _take_chunk(data, pages, i, leaf, codec, want_rows):
    """Consume one column chunk starting at pages[i]. Returns (end_index, rows) or None.

    With want_rows=None, take exactly one data page (used to enumerate candidates)."""
    j = i
    if j < len(pages) and pages[j]["type"] == PAGE_DICT:
        j += 1
    rows = 0
    first = True
    while j < len(pages):
        pg = pages[j]
        if pg["type"] not in (PAGE_DATA, PAGE_DATA_V2):
            break
        if want_rows is not None and rows >= want_rows:
            break
        try:
            rows += page_rows(data, pg, leaf, codec)
        except (ThriftError, Exception):
            return None
        j += 1
        first = False
        if want_rows is None:
            break
    if first:
        return None
    if want_rows is not None and rows != want_rows:
        return None
    return j, rows


def segment_row_groups(data: bytes, pages: list[dict], leaves: list[dict], codec: int) -> list[list[tuple[int, int, int]]]:
    """Split pages into row groups -> list of column chunks (start_page, end_page, rows).

    The first column's chunk may span several data pages; try 1, 2, ... pages until
    every later column consumes a chunk with exactly the same row count."""
    groups = []
    i = 0
    while i < len(pages):
        found = None
        # candidate row counts from growing first-column chunks
        j0 = i + (1 if pages[i]["type"] == PAGE_DICT else 0)
        rows0 = 0
        k = j0
        while k < len(pages) and pages[k]["type"] in (PAGE_DATA, PAGE_DATA_V2):
            try:
                rows0 += page_rows(data, pages[k], leaves[0], codec)
            except Exception:
                break
            k += 1
            chunks = [(i, k, rows0)]
            pos = k
            ok = True
            for leaf in leaves[1:]:
                got = _take_chunk(data, pages, pos, leaf, codec, rows0)
                if got is None:
                    ok = False
                    break
                chunks.append((pos, got[0], rows0))
                pos = got[0]
            if ok:
                found = (chunks, pos)
                break
        if found is None:
            break  # incomplete trailing row group (or not a row group start)
        groups.append(found[0])
        i = found[1]
    return groups


def _chunk_meta(data, pages, chunk, leaf, codec):
    s, e, rows = chunk
    cps = pages[s:e]
    dict_page = cps[0] if cps[0]["type"] == PAGE_DICT else None
    data_pages = [p for p in cps if p["type"] in (PAGE_DATA, PAGE_DATA_V2)]
    encs = set()
    for p in cps:
        if p.get("encoding") is not None:
            encs.add(p["encoding"])
        encs |= {x for x in p.get("level_encs", set()) if x is not None}
    unc = sum(p["hdr_len"] + p["usize"] for p in cps)
    comp = sum(p["hdr_len"] + p["csize"] for p in cps)
    cmd = [
        [1, T_I32, leaf["type"]],
        [2, T_LIST, (T_I32, sorted(encs))],
        [3, T_LIST, (T_BINARY, [x.encode() for x in leaf["path"]])],
        [4, T_I32, codec],
        [5, T_I64, sum(p["num_values"] for p in data_pages)],
        [6, T_I64, unc],
        [7, T_I64, comp],
        [9, T_I64, data_pages[0]["offset"]],
    ]
    if dict_page is not None:
        cmd.append([11, T_I64, dict_page["offset"]])
    start = cps[0]["offset"]
    chunk_struct = [[2, T_I64, start], [3, T_STRUCT, cmd]]
    return chunk_struct, unc, comp, start


def rebuild(data: bytes, template_fmd: list, max_groups: int | None = None) -> tuple[bytes, list[int], int]:
    """Return (new file bytes, rows per row group, bytes dropped from the tail).

    template_fmd: FileMetaData of a file written with the same schema (any row count);
    its schema, key-value metadata, version and created_by are reused."""
    if data[:4] != MAGIC:
        raise FooterError("file does not start with PAR1")
    if read_footer(data) is not None:
        # an intact file being cut to fewer row groups: scan the pages only, not the old footer
        data = data[: len(data) - 8 - struct.unpack("<I", data[-8:-4])[0]]
    leaves = schema_leaves(template_fmd)
    pages, stop = scan_pages(data)
    if not pages:
        raise FooterError("no complete page after the header")
    codec = detect_codec(data, pages)
    groups = segment_row_groups(data, pages, leaves, codec)
    if not groups:
        raise FooterError("no complete row group")
    if max_groups is not None:
        groups = groups[:max_groups]
    row_groups = []
    rows_per = []
    end = 4
    for ordinal, g in enumerate(groups):
        cols = []
        tot_unc = tot_comp = 0
        first = None
        for chunk, leaf in zip(g, leaves):
            cs, unc, comp, start = _chunk_meta(data, pages, chunk, leaf, codec)
            cols.append(cs)
            tot_unc += unc
            tot_comp += comp
            first = start if first is None else first
        n = g[0][2]
        rows_per.append(n)
        row_groups.append([
            [1, T_LIST, (T_STRUCT, cols)],
            [2, T_I64, tot_unc],
            [3, T_I64, n],
            [5, T_I64, first],
            [6, T_I64, tot_comp],
            [7, T_I16, ordinal],
        ])
        last_page = pages[g[-1][1] - 1]
        end = last_page["body"] + last_page["csize"]
    fmd = [list(f) for f in template_fmd if f[0] in (1, 2, 5, 6, 7)]
    fset(fmd, 3, T_I64, sum(rows_per))
    fset(fmd, 4, T_LIST, (T_STRUCT, row_groups))
    footer = thrift_write_struct(fmd)
    out = data[:end] + footer + struct.pack("<I", len(footer)) + MAGIC
    return out, rows_per, len(data) - end


def template_footer(schema) -> list:
    """FileMetaData of an empty file written the way LeRobot writes (snappy, dictionary)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    sink = pa.BufferOutputStream()
    w = pq.ParquetWriter(sink, schema=schema, compression="snappy", use_dictionary=True)
    w.close()
    fmd = read_footer(sink.getvalue().to_pybytes())
    if fmd is None:
        raise FooterError("could not build a template footer")
    return fmd
