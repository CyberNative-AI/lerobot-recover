"""Footer rebuild against pyarrow's own writer: strip the footer, cut the file anywhere,
rebuild, and compare every complete row group with the original."""

import io
import random
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import pqfooter  # noqa: E402


def make_table(n, seed):
    rng = random.Random(seed)
    return pa.table({
        "action": pa.array([[rng.uniform(-1, 1) for _ in range(6)] for _ in range(n)], pa.list_(pa.float32(), 6)),
        "state": pa.array([[rng.uniform(-1, 1) for _ in range(6)] for _ in range(n)], pa.list_(pa.float32())),
        "img": pa.array([{"bytes": bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 40))), "path": None} for _ in range(n)],
                        pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "tasks": pa.array([[f"t{rng.randint(0, 3)}" for _ in range(rng.randint(0, 3))] for _ in range(n)], pa.list_(pa.string())),
        "nested": pa.array([[[rng.random()] for _ in range(3)] for _ in range(n)], pa.list_(pa.list_(pa.float64()))),
        "timestamp": pa.array([i / 30 for i in range(n)], pa.float32()),
        "frame_index": pa.array(list(range(n)), pa.int64()),
        "maybe": pa.array([None if rng.random() < 0.3 else rng.randint(0, 9) for _ in range(n)], pa.int64()),
        "flag": pa.array([rng.random() < 0.5 for _ in range(n)], pa.bool_()),
    }).replace_schema_metadata({"huggingface": '{"info": "x"}'})


def write(tables, **kw):
    sink = io.BytesIO()
    w = pq.ParquetWriter(sink, tables[0].schema, compression=kw.pop("compression", "snappy"), use_dictionary=True, **kw)
    for t in tables:
        w.write_table(t, row_group_size=t.num_rows)
    w.close()
    return sink.getvalue()


def body_end(raw):
    n = struct.unpack("<I", raw[-8:-4])[0]
    return len(raw) - 8 - n


class TestRebuild(unittest.TestCase):
    def check(self, tables, cuts=None, **kw):
        raw = write(tables, **kw)
        end = body_end(raw)
        tmpl = pqfooter.template_footer(tables[0].schema)
        # boundaries of row groups in the intact file
        intact = pq.ParquetFile(io.BytesIO(raw))
        md = intact.metadata
        ends = []
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            last = rg.column(rg.num_columns - 1)
            ends.append(last.file_offset if False else None)
        offsets = []
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            c0 = rg.column(0)
            start = c0.dictionary_page_offset if c0.has_dictionary_page else c0.data_page_offset
            offsets.append(start)
        group_end = offsets[1:] + [end]
        cut_points = cuts or sorted({end, *group_end, *[o + 1 for o in offsets], *[ge - 1 for ge in group_end], 5, 50,
                                     *[random.Random(7).randint(4, end) for _ in range(25)]})
        for cut in cut_points:
            data = raw[:cut]
            whole = sum(1 for ge in group_end if ge <= cut)
            if whole == 0:
                with self.assertRaises(pqfooter.FooterError):
                    pqfooter.rebuild(data, tmpl)
                continue
            new, rows, dropped = pqfooter.rebuild(data, tmpl)
            self.assertEqual(len(rows), whole, f"cut {cut}")
            got = pq.ParquetFile(io.BytesIO(new))
            self.assertTrue(got.schema_arrow.equals(intact.schema_arrow, check_metadata=True))
            for g in range(whole):
                self.assertTrue(got.read_row_group(g).equals(intact.read_row_group(g)), f"cut {cut} group {g}")
                self.assertEqual(got.read_row_group(g).to_pylist(), tables[g].to_pylist(), f"cut {cut} group {g}")
            # pages copied byte for byte
            self.assertEqual(new[: cut - dropped], raw[: cut - dropped])

    def test_episodes_like(self):
        self.check([make_table(n, s) for s, n in enumerate([30, 31, 1, 45, 30])])

    def test_multipage_chunks(self):
        self.check([make_table(n, s) for s, n in enumerate([400, 350, 500])], data_page_size=512)

    def test_dictionary_fallback(self):
        self.check([make_table(n, s) for s, n in enumerate([2000, 1500])], dictionary_pagesize_limit=256)

    def test_uncompressed_and_zstd(self):
        self.check([make_table(n, s) for s, n in enumerate([20, 25])], compression="none")
        self.check([make_table(n, s) for s, n in enumerate([20, 25])], compression="zstd")

    def test_intact_file_cut_to_fewer_groups(self):
        # 0.4.0: an intact file (footer present) whose later episodes are dropped, e.g. for a missing
        # staged frame; 0.3.1 scanned the old footer as pages and failed with a TypeError
        tables = [make_table(n, s) for s, n in enumerate([30, 31, 45])]
        raw = write(tables)
        tmpl = pqfooter.template_footer(tables[0].schema)
        for k in (1, 2, 3):
            new, rows, _ = pqfooter.rebuild(raw, tmpl, max_groups=k)
            got = pq.ParquetFile(io.BytesIO(new))
            self.assertEqual(got.num_row_groups, k)
            for g in range(k):
                self.assertEqual(got.read_row_group(g).to_pylist(), tables[g].to_pylist())

    def test_thrift_roundtrip(self):
        raw = write([make_table(10, 1)])
        fmd = pqfooter.read_footer(raw)
        n = struct.unpack("<I", raw[-8:-4])[0]
        self.assertEqual(pqfooter.thrift_write_struct(fmd), raw[-8 - n : -8])


if __name__ == "__main__":
    unittest.main()
