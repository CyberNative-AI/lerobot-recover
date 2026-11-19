#!/usr/bin/env python3
"""Recover a LeRobot v3 dataset whose `lerobot-record` session was interrupted.

When `lerobot-record` dies mid-session (crash, kill -9), the Parquet files
that are still open when the process stops (the data file and the
episode-metadata file being written) get no footer.  Files that LeRobot closed
earlier, when one neared its size limit and it started a new one, have theirs.
The dataset may then fail to load and `--resume=true` may stop.  One possible
error is "Parquet magic bytes not found in footer"; in our 13 staged crashes it
appeared in 4, `OfflineModeIsEnabled` in 8 (fewer than 10 episodes saved, so
no meta/episodes yet) and `JSONDecodeError` in 1 (info.json cut off).  In every
crash we staged, the finished episodes' data rows were still on disk.  This script:

  1. rebuilds the footer of each cut-off data parquet file (pages are kept
     byte for byte; only complete row groups, one per episode, are kept),
  2. keeps the episodes in order up to the first one whose data or video is
     incomplete; that can include the episode that was being recorded, if its
     data and video were fully written before the crash,
  2b. for a camera whose video stops before the data does (LeRobot had not
     encoded those episodes yet, e.g. with --dataset.video_encoding_batch_size
     above 1, lerobot#2404), encodes the episodes LeRobot left as staged PNG
     frames (images/<camera>/episode-NNNNNN/) with LeRobot's own encoder and
     the dataset's checked encoder settings (codec, pixel format, GOP, CRF,
     preset, fast-decode; never free-form codec options), one video file per
     episode and camera.  It does this in order, for each episode whose staged
     directory, reached without following any link, holds exactly its frame
     count of whole PNG frames of the camera's size, and stops at the first one
     that does not (--no-staged-frames turns this off).
     These frames are re-encoded, so they are not byte copies of anything.
  3. regenerates meta/episodes, info.json, stats.json and tasks.parquet with
     LeRobot's own metadata writer, reusing the original per-episode rows
     (stats, video timestamps) wherever they can be read back,
  4. writes the result to a NEW directory outside the original and leaves the
     original untouched; the result uses LeRobot's default file layout and
     path templates, whatever the original info.json says,
  5. loads the result with LeRobotDataset from local files only, and refuses
     any file path that resolves outside the new directory.

The script never uses the network: it sets Hugging Face offline mode before
importing anything, and the load check refuses LeRobot's Hub fallbacks.  It
does not look for a temp directory: it creates a new scratch directory next to
the output, <new dir>.recover-tmp, after the path checks, points Python's and
torch's temp and cache directories there, and removes it at the end.  The
output's parent directory must already exist.  --dry-run estimates what would
be kept (from the data and video files, before the metadata replay and the
check, so a real run can keep fewer) and does not change the original.  Like a
real run, it creates a private scratch directory <out>.recover-tmp next to the
output and removes it at the end (importing LeRobot makes torch create a cache directory).  A file named with
--video-copy is opened once and copied into that scratch directory; only the
copy is read.

Then continue recording into the new directory, with the Hub upload off:
`lerobot-record ... --dataset.root="<new dir>" --resume=true --dataset.push_to_hub=false`
(lerobot-record uploads the dataset at the end of a session unless told not to).

Tested with LeRobot 0.7.0 (dataset format v3.0).  Requires the `lerobot`
package that wrote the dataset.  Usage:

    python lerobot_recover.py "/path/to/dataset"
    python lerobot_recover.py "/path/to/dataset" --out "DIR"
    python lerobot_recover.py "/path/to/dataset" --dry-run
    python lerobot_recover.py "/path/to/dataset" --video-copy "/tmp/tmpXXXXXXXX.mp4"

The first writes /path/to/dataset-recovered; --dry-run estimates what would be
kept and does not change the original (it creates and removes the scratch
directory, like a real run); for --video-copy see README, Limits.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shlex
import shutil
import stat
import sys
import tempfile  # only to point tempfile.tempdir at our own scratch; never gettempdir()
from pathlib import Path

# Offline before huggingface_hub / datasets / lerobot are imported: they read these at import.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pqfooter  # noqa: E402

VERSION = "0.4.0"
SCRATCH_SUFFIX = ".recover-tmp"
# environment variables that name where libraries put temp or cache files during the run
SCRATCH_ENV = ("TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")


def log(msg: str) -> None:
    print(msg, flush=True)


def inside(p: Path, parent: Path) -> bool:
    """True if resolved path p is parent or below it."""
    return p == parent or parent in p.parents


def dataset_files(root: Path, pattern: str) -> list[Path]:
    """Files matching pattern under root; each must be a regular file that resolves inside root."""
    out = []
    for p in sorted(root.glob(pattern)):
        r = p.resolve()
        if not inside(r, root) or not r.is_file():
            raise SystemExit(f"{p} is not a regular file inside {root} (a link out of the dataset?); not read")
        out.append(p)
    return out


# user-named --video-copy files: private scratch copy -> the path the user named (for messages)
VIDEO_COPY_NAMED: dict[Path, Path] = {}


def video_copy_candidates(paths: list[Path]) -> list[Path]:
    """The files the user named with --video-copy, each pinned to one open file: it is opened once
    (O_NOFOLLOW, so a link is refused), the regular-file, owner and mode checks run on that open
    file, and its bytes are copied from it into the run's private scratch directory.  Every later
    read uses that copy, so a file put in place of the name after the check is never read.  Each
    must be a regular file that the user owns and that nobody else can write to."""
    uid = os.getuid() if hasattr(os, "getuid") else None
    if paths and tempfile.tempdir is None:  # never gettempdir(): it writes a probe file
        raise SystemExit("internal: no scratch directory for --video-copy")
    out = []
    for i, p in enumerate(paths):
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(p, flags)
        except OSError as e:
            if os.path.islink(p):
                raise SystemExit(f"--video-copy {p} is a symbolic link; pass the file itself")
            raise SystemExit(f"--video-copy {p}: {e}")
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise SystemExit(
                    f"--video-copy {p} is not a regular file. Name the temporary mp4 file of this "
                    "recording itself, e.g. --video-copy /tmp/tmpXXXXXXXX.mp4 (directories are not searched)"
                )
            if uid is not None and st.st_uid != uid:
                raise SystemExit(f"--video-copy {p} is not owned by you; not used")
            if st.st_mode & 0o022:
                raise SystemExit(f"--video-copy {p} can be written by other users (mode {stat.filemode(st.st_mode)}); not used")
            d = Path(tempfile.tempdir) / f"video-copy-{i}"
            d.mkdir(mode=0o700)  # must be new
            dst = d / Path(p).name
            wfd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
            with os.fdopen(wfd, "wb") as w:
                while chunk := os.read(fd, 1 << 20):
                    w.write(chunk)
        finally:
            os.close(fd)
        VIDEO_COPY_NAMED[dst] = Path(os.path.abspath(p))
        out.append(dst)
    return out


# Local files only: the file: protocol and nothing else, MP4 demuxer forced (no format probing,
# so a playlist or concat script named *.mp4 is not followed), external data references off.
MP4_OPTIONS = {"protocol_whitelist": "file", "enable_drefs": "0"}


def open_mp4(path: Path):
    import av

    return av.open("file:" + str(Path(path).resolve()), mode="r", format="mp4", container_options=dict(MP4_OPTIONS))


# ---------------------------------------------------------------- parquet ---


def open_parquet(path: Path, schema=None, max_groups: int | None = None):
    """Return (ParquetFile, bytes or None, status).  bytes are set when the footer was rebuilt."""
    import pyarrow.parquet as pq

    raw = path.read_bytes()
    if pqfooter.read_footer(raw) is not None and max_groups is None:
        try:
            return pq.ParquetFile(io.BytesIO(raw)), None, "intact"
        except Exception as e:  # footer present but unreadable
            if schema is None:
                raise
            log(f"  {path.name}: footer present but unreadable ({e}); rebuilding")
    if schema is None:
        raise pqfooter.FooterError("footer missing and no schema to rebuild it")
    new, rows, dropped = pqfooter.rebuild(raw, pqfooter.template_footer(schema), max_groups=max_groups)
    return pq.ParquetFile(io.BytesIO(new)), new, f"footer rebuilt: {len(rows)} row groups, {dropped} trailing bytes dropped"


def data_schema(features: dict):
    """Arrow schema LeRobot's writer uses for data files (incl. the `huggingface` metadata key)."""
    import datasets
    from lerobot.datasets.feature_utils import get_hf_features_from_features

    hf = get_hf_features_from_features(features)
    empty = datasets.Dataset.from_dict({k: [] for k in hf}, features=hf, split="train")
    return empty.with_format("arrow")[:].schema


# ----------------------------------------------------------------- videos ---


def video_frames(path: Path) -> tuple[list[float] | None, str]:
    """Presentation times (s) of every video packet, in order; None if unreadable."""
    import av

    pts: list[float] = []
    try:
        c = open_mp4(path)
    except Exception as e:
        return None, f"unreadable: {type(e).__name__}: {e}"
    status = "ok"
    try:
        st = c.streams.video[0]
        tb = float(st.time_base)
        declared = st.frames or 0
        size = path.stat().st_size
        for p in c.demux(st):
            if p.dts is None or p.pts is None:
                continue
            # a cut-off file can still list packets that lie past its end
            if p.pos is not None and p.pos >= 0 and p.pos + p.size > size:
                status = "cut off"
                break
            pts.append(float(p.pts) * tb)
        if declared and len(pts) < declared:
            status = f"cut off: {len(pts)} of {declared} frames readable"
        # the last readable packet must also decode
        if pts and status != "ok":
            n_ok = 0
            c.close()
            c = open_mp4(path)
            try:
                for _ in c.decode(video=0):
                    n_ok += 1
                    if n_ok >= len(pts):
                        break
            except Exception:
                pass
            pts = sorted(pts)[:n_ok]
    except Exception as e:
        status = f"cut off after {len(pts)} frames ({type(e).__name__})"
    finally:
        c.close()
    pts.sort()
    return pts, status


def packet_bytes(path: Path, n: int) -> list[bytes]:
    """Raw bytes of the first n video packets."""
    import av

    out = []
    with open_mp4(path) as c:
        for p in c.demux(c.streams.video[0]):
            if p.dts is None:
                continue
            out.append(bytes(p))
            if len(out) >= n:
                break
    return out


def find_complete_copy(cut: Path, n_readable: int, cands: list[Path]) -> tuple[Path, list[float]] | None:
    """The file named with --video-copy that is a complete mp4 whose first packets are
    byte-equal to the readable part of `cut`.  The user's choice of file identifies the
    copy; the packet match only confirms it.  If more than one named file matches, none
    is used (the run stops and asks for one file).

    LeRobot joins each new episode onto the video file in a temporary file, then moves it
    over the old file.  When the temp dir is on another file system the move is a copy,
    so a crash during it leaves the dataset's file cut off while the temp file is whole.
    Only files the user names are opened: nothing is searched for (opt-in)."""
    if n_readable < 1 or not cands:
        return None
    want = None
    matches = []
    for c in cands:
        pts, st = video_frames(c)
        if st != "ok" or not pts or len(pts) <= n_readable:
            continue
        try:
            if want is None:
                want = packet_bytes(cut, n_readable)
            if packet_bytes(c, n_readable) == want:
                matches.append((c, pts))
        except Exception:
            continue
    if len(matches) > 1:
        raise SystemExit(
            f"{len(matches)} files named with --video-copy match the cut-off {cut.name}: "
            + ", ".join(str(VIDEO_COPY_NAMED.get(m[0], m[0])) for m in matches)
            + ". Name only the temporary file of the recording that crashed."
        )
    return matches[0] if matches else None


def trim_video(src: Path, dst: Path, n_frames: int) -> None:
    """Copy the first n_frames video packets (no re-encode)."""
    import av

    with open_mp4(src) as ic, av.open(str(dst), mode="w", options={"movflags": "faststart"}) as oc:
        ist = ic.streams.video[0]
        ost = oc.add_stream_from_template(template=ist, opaque=True)
        ost.time_base = ist.time_base
        kept = 0
        for pkt in ic.demux(ist):
            if pkt.dts is None:
                continue
            if kept >= n_frames:
                break
            pkt.stream = ost
            oc.mux(pkt)
            kept += 1


def decode_frames(path: Path, first: int, indices: list[int], out_dir: Path) -> list[Path]:
    """Write frames first+i (i in indices) of a video file as PNG; return paths by i."""
    import av
    import PIL.Image

    want = {first + i: i for i in indices}
    paths = {}
    with open_mp4(path) as c:
        for n, fr in enumerate(c.decode(video=0)):
            if n in want:
                p = out_dir / f"frame-{want[n]:06d}.png"
                PIL.Image.fromarray(fr.to_ndarray(format="rgb24")).save(p)
                paths[want[n]] = p
            if n >= max(want):
                break
    return [paths[i] for i in indices]


# --------------------------------------------------------- staged frames ---


@contextlib.contextmanager
def working_dir(d: Path):
    """Run LeRobot's encoder from inside `d` with relative names we choose: it globs its input
    directory and passes the output name to av.open, so a user path with glob characters or a
    protocol prefix never reaches either."""
    old = os.getcwd()
    os.chdir(d)
    try:
        yield
    finally:
        os.chdir(old)


def frame_hw(feature: dict) -> tuple[int, int]:
    """(height, width) of a video feature, from its shape and names."""
    shape = list(feature["shape"])
    names = list(feature.get("names") or [])
    if len(shape) == 3 and names[:1] == ["channels"]:
        return int(shape[1]), int(shape[2])
    return int(shape[0]), int(shape[1])


def open_root(root: Path) -> int:
    """Directory handle of the dataset root, opened once per run without following a link.  The
    staged-frame plan and copy both open their directories relative to this handle, so replacing
    the root pathname during the run cannot point either stage at another tree."""
    return os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def staged_dir_fd(root_fd: int, vk: str, e: int) -> int | None:
    """Open images/<vk>/episode-<e>/ one component at a time from the open dataset root root_fd,
    never following a link (O_NOFOLLOW on each directory).  Returns a new directory handle (root_fd
    stays open), or None if a component does not exist.  OSError if a component is a link, not a
    directory, or the camera key is not one plain name."""
    if not vk or "/" in vk or "\0" in vk or vk in (".", ".."):
        raise OSError(f"camera key {vk!r} is not one plain directory name")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = -1
    try:
        for part in ("images", vk, f"episode-{e:06d}"):
            try:
                nfd = os.open(part, flags, dir_fd=root_fd if fd < 0 else fd)
            except FileNotFoundError:
                return None
            if fd >= 0:
                os.close(fd)
            fd = nfd
        out, fd = fd, -1
        return out
    finally:
        if fd >= 0:
            os.close(fd)


def read_frame_at(dfd: int, name: str) -> bytes:
    """Bytes of one staged frame `name` in the open directory dfd, opened without following a
    link; must be a regular file."""
    if "/" in name or name in (".", ".."):
        raise OSError(f"{name!r} is not a plain file name")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a regular file")
        chunks = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


# Encoder settings taken from a dataset's info.json, by field: only these typed values reach
# LeRobot's encoder.  Free-form codec options (video.extra_options) and the backend name are never
# taken from the dataset: some codec options name files the encoder would read or write.
ENCODER_CODECS = {"av1", "libsvtav1", "libaom-av1", "h264", "hevc"}
ENCODER_PRESET_NAMES = {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow",
                        "slower", "veryslow", "placebo"}


def encoder_kwargs(vinfo: dict | None) -> tuple[dict, list[str]]:
    """(RGBEncoderConfig keyword arguments, names of info.json fields not used) for a camera's
    info.json video info.  Each field is kept only if it is one of the checked types and ranges."""
    vinfo = vinfo or {}
    kw: dict = {}
    ignored: list[str] = []

    def is_int(v):
        return isinstance(v, int) and not isinstance(v, bool)

    checks = {
        "video.codec": ("vcodec", lambda v: isinstance(v, str) and v in ENCODER_CODECS),
        "video.pix_fmt": ("pix_fmt", lambda v: isinstance(v, str) and 0 < len(v) <= 24
                          and v.isascii() and v.isalnum() and v == v.lower()),
        "video.g": ("g", lambda v: is_int(v) and 1 <= v <= 10000),
        "video.crf": ("crf", lambda v: (is_int(v) or isinstance(v, float)) and 0 <= v <= 63),
        "video.preset": ("preset", lambda v: (is_int(v) and -2 <= v <= 13)
                         or (isinstance(v, str) and v in ENCODER_PRESET_NAMES)),
        "video.fast_decode": ("fast_decode", lambda v: is_int(v) and 0 <= v <= 2),
    }
    for key, (field, ok) in checks.items():
        v = vinfo.get(key)
        if v is None:
            continue
        if ok(v):
            kw[field] = v
        else:
            ignored.append(key)
    if vinfo.get("video.extra_options"):
        ignored.append("video.extra_options")
    if vinfo.get("video.video_backend") not in (None, "pyav"):
        ignored.append("video.video_backend")
    return kw, ignored


def check_png(raw: bytes, hw: tuple[int, int]) -> str | None:
    """None if `raw` is a whole PNG of height x width hw; else why not."""
    import PIL.Image

    try:
        with PIL.Image.open(io.BytesIO(raw)) as im:
            if im.format != "PNG":
                return f"not a PNG ({im.format})"
            if (im.height, im.width) != hw:
                return f"{im.width}x{im.height}, camera is {hw[1]}x{hw[0]}"
            im.load()  # decodes every byte: a cut-off file fails here
    except Exception as e:
        return f"unreadable ({type(e).__name__}: {e})"
    return None


# -------------------------------------------------------------- recovery ---


NOTHING = "no complete episode (data + video, or data + staged frames) found; nothing to write"


class Recovery:
    def __init__(self, root: Path, out: Path, repo_id: str):
        self.root = root
        self.root_fd = open_root(root)  # pinned for the run; see staged_dir
        self.out = out
        self.repo_id = repo_id
        self.notes: list[str] = []
        self.dropped: list[str] = []
        self.recompute = False
        self.video_src: dict[Path, Path] = {}
        self.video_copies: list[Path] = []  # opt-in, see video_copy_candidates
        self.use_staged = True
        self.staged: dict[tuple[str, int], list[str]] = {}  # (video key, episode) -> frame names
        self.staged_files: dict[str, dict[int, Path]] = {}  # video key -> episode -> virtual video path
        self.plan_keep: int | None = None
        self.plan_dropped: str | None = None
        self.video_pts: dict[Path, list[float]] = {}

    # -- inputs
    def load_info(self, info_from: Path | None = None):
        p = self.root / "meta/info.json"
        try:
            dataset_files(self.root, "meta/info.json")
            self.info = json.loads(p.read_text())
            self.info_source = None
        except Exception as e:
            if info_from is None:
                raise SystemExit(
                    f"meta/info.json is unreadable ({e}): the crash hit while it was being written. "
                    "Pass --info-from <info.json of a dataset recorded with the same robot, cameras and fps>."
                )
            self.info = json.loads(Path(info_from).read_text())
            self.info_source = Path(info_from)
            self.notes.append(f"meta/info.json was unreadable ({e}); features and settings taken from {info_from}")
        if not str(self.info.get("codebase_version", "")).startswith("v3"):
            raise SystemExit(f"codebase_version {self.info.get('codebase_version')} is not v3.x; not supported")
        # shapes as tuples, the way LeRobot holds them after loading info.json
        self.features = {
            k: {**v, "shape": tuple(v["shape"])} if isinstance(v.get("shape"), list) else dict(v)
            for k, v in self.info["features"].items()
        }
        self.fps = self.info["fps"]
        self.video_keys = [k for k, f in self.features.items() if f["dtype"] == "video"]
        self.image_keys = [k for k, f in self.features.items() if f["dtype"] == "image"]

    def load_tasks(self):
        import pandas as pd

        p = self.root / "meta/tasks.parquet"
        dataset_files(self.root, "meta/tasks.parquet")
        try:
            t = pd.read_parquet(p)
        except Exception as e:
            raise SystemExit(f"meta/tasks.parquet is unreadable ({e}); not repaired")
        self.task_by_index = {int(r.task_index): str(name) for name, r in t.iterrows()}

    def scan_data(self):
        import numpy as np

        schema = data_schema(self.features)
        files = dataset_files(self.root, "data/chunk-*/file-*.parquet")
        if not files:
            raise SystemExit("no data/chunk-*/file-*.parquet files: nothing to recover")
        self.episodes = []
        self.data_files = {}
        expect_ep, expect_index = 0, 0
        stop = None
        for f in files:
            chunk = int(f.parent.name.split("-")[1])
            fidx = int(f.stem.split("-")[1])
            try:
                pf, raw, status = open_parquet(f, schema)
            except pqfooter.FooterError as e:
                self.notes.append(f"{f.relative_to(self.root)}: no complete row group ({e})")
                stop = stop or f"{f.relative_to(self.root)} holds no complete episode"
                continue
            log(f"  {f.relative_to(self.root)}: {status}")
            self.data_files[f] = {"status": status, "groups": 0, "chunk": chunk, "file": fidx}
            if stop:
                continue
            if not pf.schema_arrow.equals(schema, check_metadata=False):
                stop = f"{f.relative_to(self.root)} schema differs from info.json features"
                continue
            for g in range(pf.num_row_groups):
                t = pf.read_row_group(g)
                n = t.num_rows
                ep = t.column("episode_index").to_numpy()
                fi = t.column("frame_index").to_numpy()
                ix = t.column("index").to_numpy()
                ok = (
                    n > 0
                    and (ep == ep[0]).all()
                    and int(ep[0]) == expect_ep
                    and (fi == np.arange(n)).all()
                    and (ix == np.arange(expect_index, expect_index + n)).all()
                )
                if not ok:
                    stop = (
                        f"{f.relative_to(self.root)} row group {g} is not episode {expect_ep} "
                        f"starting at index {expect_index}"
                    )
                    break
                tasks_idx = sorted(set(int(x) for x in t.column("task_index").to_numpy()))
                self.episodes.append({
                    "episode_index": expect_ep, "length": n, "file": f, "group": g,
                    "data/chunk_index": chunk, "data/file_index": fidx,
                    "dataset_from_index": expect_index, "dataset_to_index": expect_index + n,
                    "task_indices": tasks_idx,
                })
                self.data_files[f]["groups"] += 1
                expect_ep += 1
                expect_index += n
        self.data_stop = stop
        log(f"  complete episodes in data files: {len(self.episodes)}" + (f" (stopped: {stop})" if stop else ""))

    def salvage_old_meta(self, schema):
        """Original per-episode rows keyed by episode_index (only rows that read back)."""
        rows = {}
        for f in dataset_files(self.root, "meta/episodes/chunk-*/file-*.parquet"):
            try:
                pf, raw, status = open_parquet(f, schema)
                t = pf.read()
            except Exception as e:
                self.notes.append(f"{f.relative_to(self.root)}: original episode rows not readable ({e}); recomputed")
                continue
            log(f"  {f.relative_to(self.root)}: {status}, {t.num_rows} rows")
            for r in t.to_pylist():
                rows[int(r["episode_index"])] = r
        return rows

    def scan_videos(self, old_rows, keys=None, quiet=False):
        """Assign every episode to its video file range; cut the episode list at the first gap.
        Where a camera's own video files stop, its episodes continue in the files encoded from
        staged frames (see encode_staged), if there are any for that episode."""
        keep = len(self.episodes)
        for vk in keys or self.video_keys:
            files = dataset_files(self.root, f"videos/{vk}/chunk-*/file-*.mp4")
            info = []
            for f in files:
                if f in self.video_src:
                    pts, st = video_frames(self.video_src[f])
                    st = f"cut off; using complete copy {VIDEO_COPY_NAMED.get(self.video_src[f], self.video_src[f])}"
                else:
                    pts, st = video_frames(f)
                    if pts is not None and st != "ok":
                        found = find_complete_copy(f, len(pts), self.video_copies)
                        if found is not None:
                            self.video_src[f] = found[0]
                            self.notes.append(
                                f"{f.relative_to(self.root)} was cut off at {len(pts)} frames; "
                                f"used {VIDEO_COPY_NAMED.get(found[0], found[0])} ({len(found[1])} frames, "
                                f"first {len(pts)} packets byte-equal)"
                            )
                            st = f"cut off; using complete copy {VIDEO_COPY_NAMED.get(found[0], found[0])}"
                            pts = found[1]
                info.append((f, pts, st))
                if not quiet:
                    log(f"  {f.relative_to(self.root)}: {st}, {len(pts) if pts else 0} frames")
            staged = self.staged_files.get(vk, {})
            fi = 0
            used = 0  # frames consumed in current file
            staged_mode = False
            for e, ep in enumerate(self.episodes):
                if e >= keep:
                    break
                n = ep["length"]
                while True:
                    while fi < len(info) and info[fi][1] is not None and used == len(info[fi][1]) and used > 0:
                        fi, used = fi + 1, 0
                    gap = None
                    if fi >= len(info) or info[fi][1] is None:
                        why = "video file missing" if fi >= len(info) else f"{info[fi][0].name} {info[fi][2]}"
                        gap = f"episode {e}: no {vk} video ({why})"
                    elif len(info[fi][1]) - used < n:
                        gap = (f"episode {e}: {vk} video has {len(info[fi][1]) - used} of {n} frames in "
                               f"{info[fi][0].relative_to(self.root)}")
                    if gap and not staged_mode and e in staged:
                        # from here on this camera's episodes come from staged frames, in order
                        info = [(staged[x], self.video_pts[staged[x]], "encoded from staged frames")
                                for x in sorted(staged) if x >= e]
                        fi, used, staged_mode = 0, 0, True
                        continue
                    break
                if gap:
                    self.dropped.append(gap)
                    keep = e
                    break
                f, pts, _ = info[fi]
                frm = 0.0 if used == 0 else ep_prev_to
                # Same convention as LeRobot: from = previous episode's to; to = from + episode duration.
                nxt = pts[used + n] if used + n < len(pts) else None
                dur = (nxt - pts[used]) if nxt is not None else (pts[-1] - pts[used] + 1.0 / self.fps)
                old = None if staged_mode else old_rows.get(e)
                if old is not None and old.get(f"videos/{vk}/from_timestamp") is not None:
                    if (
                        old[f"videos/{vk}/chunk_index"] != int(f.parent.name.split("-")[1])
                        or old[f"videos/{vk}/file_index"] != int(f.stem.split("-")[1])
                    ):
                        self.dropped.append(f"episode {e}: {vk} file placement disagrees with original metadata")
                        keep = e
                        break
                    frm = old[f"videos/{vk}/from_timestamp"]
                    to = old[f"videos/{vk}/to_timestamp"]
                else:
                    to = frm + dur
                ep[f"videos/{vk}/chunk_index"] = int(f.parent.name.split("-")[1])
                ep[f"videos/{vk}/file_index"] = int(f.stem.split("-")[1])
                ep[f"videos/{vk}/from_timestamp"] = frm
                ep[f"videos/{vk}/to_timestamp"] = to
                ep[f"_vfirst/{vk}"] = used
                ep[f"_vsrc/{vk}"] = f
                ep_prev_to = to
                used += n
        if keep < len(self.episodes):
            self.episodes = self.episodes[:keep]

    def close(self):
        if self.root_fd >= 0:
            os.close(self.root_fd)
            self.root_fd = -1

    # -- staged frames (episodes LeRobot had not encoded yet)
    def staged_dir(self, vk: str, e: int) -> int | None:
        """images/<vk>/episode-<e>/ opened from the root handle pinned for this run; the plan and
        the copy both come here."""
        return staged_dir_fd(self.root_fd, vk, e)

    def staged_frames(self, vk: str, e: int, n: int) -> tuple[list[str] | None, str | None]:
        """(frame file names, None) if images/<vk>/episode-<e>/ holds exactly frames 0..n-1 as whole
        PNGs of the camera's size; else (None, why not), or (None, None) if there is no such dir."""
        rel = f"images/{vk}/episode-{e:06d}"
        try:
            dfd = self.staged_dir(vk, e)
        except OSError as ex:
            return None, f"{rel} is not a directory inside the dataset reached without links ({ex})"
        if dfd is None:
            return None, None
        try:
            want = [f"frame-{i:06d}.png" for i in range(n)]
            have = sorted(x for x in os.listdir(dfd) if x.startswith("frame-"))
            if have != want:
                return None, (f"{rel} holds {len(have)} frame files, the episode has {n} frames "
                              f"(frame-000000.png to frame-{n - 1:06d}.png expected)")
            hw = frame_hw(self.features[vk])
            for name in want:
                try:
                    why = check_png(read_frame_at(dfd, name), hw)
                except OSError as ex:
                    why = f"not readable as a regular file ({ex})"
                if why:
                    return None, f"{rel}/{name}: {why}"
            return want, None
        finally:
            os.close(dfd)

    def plan_staged(self):
        """Which episodes can come from staged frames.  Per camera: the episodes after the last one
        its own video files hold, in order, while their staged directory is complete.  Sets
        self.staged and self.plan_keep (episodes that would be kept)."""
        full = [dict(ep) for ep in self.episodes]
        saved = (list(self.dropped), list(self.notes))
        keep = len(full)
        for vk in self.video_keys:
            self.episodes = [dict(ep) for ep in full]
            self.dropped = []
            self.scan_videos({}, keys=[vk], quiet=True)
            e = len(self.episodes)  # first episode this camera's video files cannot serve
            reason = self.dropped[-1] if self.dropped else None
            while e < keep:
                names, why = self.staged_frames(vk, e, full[e]["length"]) if self.use_staged else (None, None)
                if names is None:
                    if why:
                        reason = f"episode {e}: {vk} staged frames not used: {why}"
                        saved[1].append(reason)
                    elif e > len(self.episodes):
                        reason = f"episode {e}: no {vk} video and no staged frames"
                    break
                self.staged[(vk, e)] = names
                e += 1
            if e < keep:
                keep, self.plan_dropped = e, reason
        self.staged = {k: v for k, v in self.staged.items() if k[1] < keep}
        self.episodes, (self.dropped, self.notes) = full, saved
        self.plan_keep = keep
        n_eps = len({e for _, e in self.staged})
        if n_eps:
            log(f"  staged frames: {n_eps} episodes can be encoded from images/ (episodes "
                f"{min(e for _, e in self.staged)} to {max(e for _, e in self.staged)})")

    def encoder_for(self, vk: str):
        """LeRobot's encoder settings for this camera: the checked fields of info.json (see
        encoder_kwargs) when an earlier episode was encoded (LeRobot records them there), else
        LeRobot's defaults."""
        from lerobot.configs.video import RGBEncoderConfig

        vinfo = self.features[vk].get("info") or None
        kw, ignored = encoder_kwargs(vinfo)
        enc = RGBEncoderConfig(**kw)
        src = "info.json" if kw.get("vcodec") else "LeRobot defaults (info.json names none)"
        if ignored:
            src += "; not used from info.json: " + ", ".join(ignored)
        return enc, src

    def encode_staged(self, work: Path):
        """Encode every planned staged episode with LeRobot's encode_video_frames, one file per
        episode and camera, placed after the camera's existing files.  The frames are first copied
        into `work`, each directory opened from the dataset root and each file through its
        directory's handle, never following a link; the encoder reads only those copies."""
        from lerobot.datasets.utils import update_chunk_file_indices
        from lerobot.datasets.video_utils import encode_video_frames, get_video_info

        self.video_pts: dict[Path, list[float]] = {}
        chunks_size = self.info.get("chunks_size") or 1000
        for ki, vk in enumerate(self.video_keys):
            eps = sorted(e for k, e in self.staged if k == vk)
            if not eps:
                continue
            enc, enc_src = self.encoder_for(vk)
            existing = dataset_files(self.root, f"videos/{vk}/chunk-*/file-*.mp4")
            if existing:
                last = max((int(f.parent.name.split("-")[1]), int(f.stem.split("-")[1])) for f in existing)
                chunk, fidx = update_chunk_file_indices(last[0], last[1], chunks_size)
            else:
                chunk, fidx = 0, 0
            hw = frame_hw(self.features[vk])
            self.staged_files[vk] = {}
            for e in eps:
                d = self.root / "images" / vk / f"episode-{e:06d}"
                job = work / f"v{ki}-e{e:06d}"
                (job / "frames").mkdir(parents=True, mode=0o700)
                try:  # opened again from the pinned root without links, as in the plan
                    dfd = self.staged_dir(vk, e)
                    if dfd is None:
                        raise OSError("no longer there")
                except OSError as ex:
                    raise SystemExit(f"{d.relative_to(self.root)} changed during the run ({ex}); run again")
                try:
                    for name in self.staged[(vk, e)]:
                        try:
                            raw = read_frame_at(dfd, name)
                        except OSError as ex:
                            raise SystemExit(f"{d.relative_to(self.root)}/{name} changed during the run ({ex}); run again")
                        why = check_png(raw, hw)
                        if why:  # changed since the plan
                            raise SystemExit(f"{d.relative_to(self.root)}/{name} changed during the run: {why}; run again")
                        (job / "frames" / name).write_bytes(raw)
                finally:
                    os.close(dfd)
                with working_dir(job):
                    encode_video_frames("frames", "episode.mp4", self.fps, video_encoder=enc, overwrite=True)
                out_mp4 = job / "episode.mp4"
                shutil.rmtree(job / "frames")
                pts, st = video_frames(out_mp4)
                if st != "ok" or pts is None or len(pts) != len(self.staged[(vk, e)]):
                    raise SystemExit(f"encoding {d.relative_to(self.root)} gave {len(pts or [])} frames ({st})")
                virtual = self.root / f"videos/{vk}/chunk-{chunk:03d}/file-{fidx:03d}.mp4"
                self.video_src[virtual] = out_mp4
                self.video_pts[virtual] = pts
                self.staged_files[vk][e] = virtual
                chunk, fidx = update_chunk_file_indices(chunk, fidx, chunks_size)
            if not self.features[vk].get("info"):
                vi = get_video_info(self.video_src[self.staged_files[vk][eps[0]]], video_encoder=enc)
                self.features[vk]["info"] = vi
                self.info["features"][vk]["info"] = json.loads(json.dumps(vi, default=str))
            self.notes.append(
                f"{vk}: episodes {eps[0]} to {eps[-1]} encoded from staged frames in images/ with "
                f"{enc.vcodec} {enc.pix_fmt} (crf {enc.crf}, g {enc.g}; settings from {enc_src}); "
                "re-encoded, so not byte copies of anything"
            )

    # -- per-episode stats
    def episode_stats(self, ep, old_rows, tmp: Path):
        import numpy as np
        from lerobot.datasets.compute_stats import compute_episode_stats, sample_indices

        old = old_rows.get(ep["episode_index"])
        if old is not None and any(k.startswith("stats/") for k in old):
            stats: dict = {}
            for k, v in old.items():
                if k.startswith("stats/"):
                    _, feat, name = k.split("/", 2)
                    stats.setdefault(feat, {})[name] = np.array(v)
            return stats, "original"
        import pyarrow.parquet as pq

        pf, _, _ = open_parquet(ep["file"], data_schema(self.features))
        t = pf.read_row_group(ep["group"])
        n = ep["length"]
        buf: dict = {}
        for key, ft in self.features.items():
            if ft["dtype"] in ("string", "language"):
                continue
            if ft["dtype"] == "video":
                vf = ep[f"_vsrc/{key}"]
                idx = sample_indices(n)
                d = tmp / f"{key}-{ep['episode_index']}"
                d.mkdir(parents=True, exist_ok=True)
                got = decode_frames(self.video_src.get(vf, vf), ep[f"_vfirst/{key}"], idx, d)
                paths = [str(d / "missing.png")] * n
                for i, p in zip(idx, got):
                    paths[i] = str(p)
                buf[key] = paths
            elif ft["dtype"] == "image":
                d = tmp / f"{key}-{ep['episode_index']}"
                d.mkdir(parents=True, exist_ok=True)
                paths = []
                for i, cell in enumerate(t.column(key).to_pylist()):
                    p = d / f"frame-{i:06d}.png"
                    p.write_bytes(cell["bytes"])
                    paths.append(str(p))
                buf[key] = paths
            else:
                vals = np.stack([np.asarray(v) for v in t.column(key).to_pylist()])
                if tuple(ft["shape"]) == (1,):
                    vals = vals.reshape(n)
                buf[key] = vals
        return compute_episode_stats(buf, self.features), "recomputed"

    # -- output
    def replay_meta(self, root: Path, episodes, old_rows, tmp: Path):
        """Write metadata for `episodes` into `root` with LeRobot's own metadata writer."""
        import dataclasses

        from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

        meta = LeRobotDatasetMetadata.create(
            repo_id=self.repo_id,
            fps=self.fps,
            features=self.features,
            robot_type=self.info.get("robot_type"),
            root=root,
            use_videos=bool(self.video_keys),
            chunks_size=self.info.get("chunks_size"),
            data_files_size_in_mb=self.info.get("data_files_size_in_mb"),
            video_files_size_in_mb=self.info.get("video_files_size_in_mb"),
        )
        from lerobot.datasets.utils import DatasetInfo

        orig = DatasetInfo.from_dict(json.loads(json.dumps(self.info)))
        fresh = meta.info
        # The files this script writes use LeRobot's default layout, so the result's info.json gets
        # LeRobot's default path templates (from the new metadata), never the original's: those
        # decide where LeRobot reads videos and where a resumed recording writes.
        layout = {"data_path": fresh.data_path, "video_path": fresh.video_path}
        if any(f.name == "storage_format" for f in dataclasses.fields(fresh)):
            layout["storage_format"] = fresh.storage_format
        meta.info = dataclasses.replace(orig, total_episodes=0, total_frames=0, total_tasks=0, splits={}, **layout)
        self.layout = layout
        sources = {"original": 0, "recomputed": 0}
        for ep in episodes:
            e = ep["episode_index"]
            old = old_rows.get(e)
            if old is not None and old.get("tasks") is not None:
                tasks = list(old["tasks"])
            else:
                tasks = [self.task_by_index[i] for i in ep["task_indices"]]
            meta.save_episode_tasks(tasks)
            stats, src = self.episode_stats(ep, old_rows, tmp)
            sources[src] += 1
            md = {
                "data/chunk_index": ep["data/chunk_index"],
                "data/file_index": ep["data/file_index"],
                "dataset_from_index": ep["dataset_from_index"],
                "dataset_to_index": ep["dataset_to_index"],
            }
            for vk in self.video_keys:
                md["episode_index"] = e
                for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
                    md[f"videos/{vk}/{k}"] = ep[f"videos/{vk}/{k}"]
            meta.save_episode(e, ep["length"], tasks, stats, md)
        meta.finalize()
        return sources

    def out_data_rel(self, chunk: int, fidx: int) -> str:
        return self.layout["data_path"].format(chunk_index=chunk, file_index=fidx)

    def out_video_rel(self, vk: str, chunk: int, fidx: int) -> str:
        return self.layout["video_path"].format(video_key=vk, chunk_index=chunk, file_index=fidx)

    def write(self, scratch: Path):
        """Write the recovered dataset into self.out (a new directory).  Work files go in
        `scratch` (the run's own new directory next to the output) and are removed here."""
        import pyarrow.parquet as pq

        self.out.mkdir()  # must be new: refuses an existing directory
        tmp = scratch / "work"
        tmp.mkdir(mode=0o700)
        try:
            # Episodes LeRobot left as staged frames: encode them first, so the scan below
            # places them like any other video file.
            if self.staged:
                self.encode_staged(tmp / "staged")
            # Pass 1: learn the episodes-metadata schema from one replayed episode,
            # then read back the original rows of the cut-off metadata file with it.
            self.scan_videos({})
            if not self.episodes:
                raise SystemExit(NOTHING)
            probe_root = tmp / "probe"
            self.replay_meta(probe_root, self.episodes[:1], {}, tmp / "frames")
            meta_files = sorted(probe_root.glob("meta/episodes/chunk-*/file-*.parquet"))
            schema = pq.read_schema(meta_files[0])
            old_rows = {} if self.recompute else self.salvage_old_meta(schema)
            # the probe used recomputed timestamps; redo video placement with original rows
            self.scan_videos(old_rows)
            if not self.episodes:
                raise SystemExit(NOTHING)
            # LeRobot's metadata writer needs a new root: build there, then move it in
            build = tmp / "build"
            sources = self.replay_meta(build, self.episodes, old_rows, tmp / "frames")
            for child in sorted(build.iterdir()):
                os.replace(child, self.out / child.name)
            # data files, at the places the new info.json names
            by_file: dict[Path, int] = {}
            for ep in self.episodes:
                by_file[ep["file"]] = by_file.get(ep["file"], 0) + 1
            schema = data_schema(self.features)
            for f, n in by_file.items():
                info = self.data_files[f]
                dst = self.out / self.out_data_rel(info["chunk"], info["file"])
                dst.parent.mkdir(parents=True, exist_ok=True)
                if info["status"] == "intact" and n == pq.ParquetFile(f).num_row_groups:
                    shutil.copyfile(f, dst)
                else:
                    raw = f.read_bytes()
                    new, rows, _ = pqfooter.rebuild(raw, pqfooter.template_footer(schema), max_groups=n)
                    dst.write_bytes(new)
            # video files
            for (vk, chunk, fidx), (f, n) in self.out_videos().items():
                dst = self.out / self.out_video_rel(vk, chunk, fidx)
                dst.parent.mkdir(parents=True, exist_ok=True)
                src = self.video_src.get(f, f)
                pts, _ = video_frames(src)
                if len(pts) == n:
                    shutil.copyfile(src, dst)
                else:
                    trim_video(src, dst, n)
                    self.notes.append(f"{f.relative_to(self.root)}: trimmed to {n} of {len(pts)} frames")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return sources

    def out_videos(self) -> dict:
        """(video key, chunk, file) -> (source file, frames kept), for the kept episodes."""
        res: dict = {}
        for ep in self.episodes:
            for vk in self.video_keys:
                c, fi = ep[f"videos/{vk}/chunk_index"], ep[f"videos/{vk}/file_index"]
                src = ep[f"_vsrc/{vk}"]
                prev = res.get((vk, c, fi), (src, 0))
                res[(vk, c, fi)] = (src, prev[1] + ep["length"])
        return res

    def leftovers(self):
        out = []
        for p in sorted(self.root.iterdir()):
            if p.name not in ("meta", "data", "videos"):
                out.append(p.name + ("/" if p.is_dir() else ""))
        return out


class LocalCheckError(RuntimeError):
    """The load check could not be done from the files in the output directory."""


HUB_FUNCTIONS = ("get_safe_version", "snapshot_download", "hf_hub_download", "sync_bucket")
HUB_METHODS = ("_download", "download", "_pull_from_repo", "pull_from_repo")


@contextlib.contextmanager
def no_hub():
    """Replace LeRobot's Hub fallbacks with a local error while the check runs.

    When LeRobotDataset / LeRobotDatasetMetadata cannot load a local file, they look up a
    revision on the Hub and download the missing files into the dataset root.  For the check,
    a missing file must be reported, not fetched."""
    import importlib

    def refuse(*a, **k):
        raise LocalCheckError("a file LeRobot needs is not in the output directory (it tried the Hub; blocked)")

    saved = []
    for name in ("lerobot.datasets.lerobot_dataset", "lerobot.datasets.dataset_metadata",
                 "lerobot.datasets.dataset_reader", "lerobot.datasets.utils"):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        for fn in HUB_FUNCTIONS:
            if hasattr(mod, fn):
                saved.append((mod, fn, getattr(mod, fn)))
        for cls_name in ("LeRobotDataset", "LeRobotDatasetMetadata"):
            cls = vars(mod).get(cls_name)
            if isinstance(cls, type) and cls.__module__ == mod.__name__:
                for m in HUB_METHODS:
                    if m in vars(cls):
                        saved.append((cls, m, vars(cls)[m]))
    try:
        for owner, attr, _ in saved:
            setattr(owner, attr, refuse)
        yield
    finally:
        for owner, attr, orig in reversed(saved):
            setattr(owner, attr, orig)


def tree_state(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(root.rglob("*")) if p.is_file()}


def links_in(out: Path) -> list[str]:
    """Symbolic links anywhere in `out` (the script writes none)."""
    return [str(p.relative_to(out)) for p in sorted(out.rglob("*")) if p.is_symlink()]


def missing_local(out: Path, episodes, video_keys) -> list[str]:
    """Files the load needs that are not in `out`.  Raises LocalCheckError if a path the
    new info.json names resolves outside `out`: LeRobot would read (and a resumed recording
    would write) there."""
    out = out.resolve()

    def here(rel: str) -> Path:
        r = (out / rel).resolve()
        if not inside(r, out):
            raise LocalCheckError(f"{rel} resolves to {r}, outside the output directory; not read")
        return r

    need = ["meta/info.json", "meta/stats.json", "meta/tasks.parquet"]
    miss = [n for n in need if not here(n).is_file()]
    if not list(out.glob("meta/episodes/chunk-*/file-*.parquet")):
        miss.append("meta/episodes/chunk-*/file-*.parquet")
    if "meta/info.json" in miss:
        return miss
    info = json.loads(here("meta/info.json").read_text())
    seen = set()
    for ep in episodes:
        rel = [info["data_path"].format(chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"])]
        for vk in video_keys:
            rel.append(info["video_path"].format(
                video_key=vk, chunk_index=ep[f"videos/{vk}/chunk_index"], file_index=ep[f"videos/{vk}/file_index"]))
        for r in rel:
            if r not in seen and not here(r).is_file():
                miss.append(r)
            seen.add(r)
    return miss


def load_local(out: Path, repo_id: str):
    """LeRobotDataset(repo_id, root=out) with every Hub fallback refused."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    with no_hub():
        return LeRobotDataset(repo_id, root=out)


def verify(out: Path, repo_id: str, episodes, video_keys) -> str:
    """Load the result from local files only and read the first and last frame of every episode."""
    links = links_in(out)
    if links:
        raise LocalCheckError(f"links in the output directory (not written by this script): {', '.join(links[:5])}")
    miss = missing_local(out, episodes, video_keys)
    if miss:
        raise LocalCheckError(f"missing in the output directory: {', '.join(miss[:5])}")
    before = tree_state(out)
    ds = load_local(out, repo_id)
    with no_hub():
        for ep in episodes:
            for i in (ep["dataset_from_index"], ep["dataset_to_index"] - 1):
                item = ds[i]
                if int(item["episode_index"]) != ep["episode_index"]:
                    raise LocalCheckError(f"frame {i} reads as episode {int(item['episode_index'])}")
    after = tree_state(out)
    if after != before:
        changed = sorted(set(after) ^ set(before) | {k for k in after if k in before and after[k] != before[k]})
        raise LocalCheckError(f"the check changed files in the output directory: {', '.join(changed[:5])}")
    return f"{ds.num_episodes} episodes, {ds.num_frames} frames; first and last frame of every episode read"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", type=Path, help="dataset directory (the one with meta/, data/, videos/)")
    ap.add_argument("--out", type=Path,
                    help="output directory (default: <root>-recovered); must not exist, must be outside root, "
                         "and its parent directory must exist")
    ap.add_argument("--repo-id", default=None, help="repo id used for the local check load (default: local/<dirname>)")
    ap.add_argument("--dry-run", action="store_true", help="estimate what would be kept, before the metadata replay and the check (a real "
                         "run can keep fewer); does not change the original (like a real run, it creates "
                         "a private scratch directory <out>.recover-tmp next to the output and removes it at the end)")
    ap.add_argument("--info-from", type=Path, help="info.json to use when the dataset's own is cut off")
    ap.add_argument("--video-copy", type=Path, action="append", default=[],
                    help="opt-in: LeRobot's temporary joined video file from this recording (a regular file you own "
                         "that others cannot write to; not a directory), to use when a dataset video file was cut "
                         "off while being moved into place; repeatable, one file per camera")
    ap.add_argument("--no-staged-frames", action="store_true",
                    help="do not encode episodes from the staged PNG frames in images/ (LeRobot leaves them there "
                         "when it had not encoded an episode yet, e.g. with video_encoding_batch_size above 1)")
    ap.add_argument("--recompute", action="store_true", help="ignore original episode rows; recompute stats and timestamps")
    ap.add_argument("--no-verify", action="store_true", help="skip loading the result with LeRobotDataset")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    out = (a.out or root.with_name(root.name + "-recovered")).resolve()
    if inside(out, root) or inside(root, out):
        raise SystemExit(f"output {out} must be outside the dataset directory {root}; pass --out to another place")
    if not out.parent.is_dir():
        raise SystemExit(f"the parent directory of {out} does not exist; create the parent directory first")
    if out.exists() and not a.dry_run:
        raise SystemExit(f"{out} already exists; pass --out to a new directory")
    # No temp-directory discovery: gettempdir() writes a probe file into $TMPDIR, and torch
    # creates torchinductor_<user> in the temp dir when LeRobot is imported; $TMPDIR may be inside
    # the dataset.  The run gets its own new scratch directory next to the output instead.
    scratch = out.with_name(out.name + SCRATCH_SUFFIX)
    if inside(scratch, root) or inside(root, scratch):
        raise SystemExit(f"scratch directory {scratch} would overlap the dataset directory; pass --out to another place")
    if scratch.exists() or scratch.is_symlink():
        raise SystemExit(f"{scratch} already exists (left by an earlier run?); remove it or pass another --out")
    with own_tempdir(scratch):
        return run(a, root, out, scratch)


@contextlib.contextmanager
def own_tempdir(scratch: Path):
    """Create `scratch` (new, mode 700) and point Python's temp dir and the temp/cache variables
    in SCRATCH_ENV at it, without probing anything; afterwards restore them and remove it."""
    scratch.mkdir(mode=0o700)  # must be new; its parent must exist (checked in main)
    old_dir, old_env = tempfile.tempdir, {k: os.environ.get(k) for k in SCRATCH_ENV}
    tempfile.tempdir = str(scratch)
    for k in SCRATCH_ENV:
        os.environ[k] = str(scratch)
    try:
        yield
    finally:
        tempfile.tempdir = old_dir
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(scratch, ignore_errors=True)


def run(a, root: Path, out: Path, scratch: Path) -> int:
    repo_id = a.repo_id or f"local/{root.name}"
    log(f"lerobot_recover {VERSION}: {root}")
    r = Recovery(root, out, repo_id)
    try:
        return run_recovery(a, r, out, scratch)
    finally:
        r.close()


def run_recovery(a, r: "Recovery", out: Path, scratch: Path) -> int:
    repo_id = r.repo_id
    r.recompute = a.recompute
    r.video_copies = video_copy_candidates(a.video_copy)
    for c in r.video_copies:
        if inside(VIDEO_COPY_NAMED[c].resolve(), out):
            raise SystemExit(f"--video-copy {VIDEO_COPY_NAMED[c]} is inside the output directory")
    r.load_info(a.info_from)
    r.load_tasks()
    log(f"info.json says {r.info.get('total_episodes')} episodes, {r.info.get('total_frames')} frames")
    r.scan_data()
    r.use_staged = not a.no_staged_frames
    r.plan_staged()
    if a.dry_run:
        n_st = len({e for _, e in r.staged})
        log(f"estimate before the metadata replay and check: would keep {r.plan_keep} episodes"
            + (f" ({n_st} encoded from staged frames)" if n_st else "")
            + f"; dropped: {r.plan_dropped or 'none'}")
        for n in r.notes:
            log(f"note: {n}")
        return 0
    sources = r.write(scratch)
    log(f"kept {len(r.episodes)} episodes ({sum(e['length'] for e in r.episodes)} frames) in {out}")
    n_st = len({e for _, e in r.staged})
    if n_st:
        log(f"encoded from staged frames: {n_st} episodes (new video files; see note)")
    log(f"episode stats: {sources['original']} original, {sources['recomputed']} recomputed")
    for d in r.dropped:
        log(f"dropped {d}")
    if r.data_stop:
        log(f"data scan stopped: {r.data_stop}")
    for n in r.notes:
        log(f"note: {n}")
    lo = r.leftovers()
    if lo:
        log(f"not copied (left in the original directory): {', '.join(lo)}")
    if not a.no_verify:
        try:
            log("check: " + verify(out, repo_id, r.episodes, r.video_keys))
        except LocalCheckError as e:
            log(f"check FAILED (local files only): {e}. The recovered files are kept in {out}.")
            return 2
    log("to continue recording: " + resume_hint(out))
    return 0


def resume_hint(out: Path) -> str:
    """The resume command, with the path shell-quoted so it can be pasted as is."""
    return f"lerobot-record ... --dataset.root={shlex.quote(str(out))} --resume=true --dataset.push_to_hub=false"


if __name__ == "__main__":
    sys.exit(main())
