"""Where lerobot_recover and the crash kit may write and read (standard library only).

Every refusal is checked against a snapshot of pre-existing sentinel files, and each
group has a control that shows the check is not refusing everything.
"""

import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lerobot_recover as lr  # noqa: E402


def snapshot(root: Path) -> dict:
    out = {}
    for p in sorted(Path(root).rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_symlink():
            out[rel] = "link:" + os.readlink(p)
        elif p.is_dir():
            out[rel] = "dir"
        else:
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def stat_snapshot(root: Path) -> dict:
    """Names, sizes and mtimes of everything under root, root included.  A file created and
    removed again still changes its directory's mtime."""
    out = {}
    for p in [Path(root), *sorted(Path(root).rglob("*"))]:
        st = os.lstat(p)
        out[str(p.relative_to(root))] = (st.st_mode, st.st_size, st.st_mtime_ns)
    return out


def age(root: Path) -> None:
    """Set every mtime under root to 2001, so any later change is visible at any clock resolution."""
    for p in [*sorted(Path(root).rglob("*"), reverse=True), Path(root)]:
        os.utime(p, (1e9, 1e9), follow_symlinks=False)


def make_source(base: Path) -> Path:
    src = base / "ds"
    (src / "meta").mkdir(parents=True)
    (src / "meta/info.json").write_text('{"codebase_version": "v2.1"}')  # rejected late, after the path checks
    (src / "SENTINEL").write_text("keep me")
    return src


class OutputPlacement(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()
        self.src = make_source(self.base)
        self.before = snapshot(self.base)

    def tearDown(self):
        self.tmp.cleanup()

    def refused(self, *args) -> str:
        with self.assertRaises(SystemExit) as cm:
            lr.main([str(self.src), *args])
        self.assertIsInstance(cm.exception.code, str)
        self.assertEqual(snapshot(self.base), self.before, "a refused run changed files")
        return cm.exception.code

    def test_out_inside_source(self):
        self.assertIn("outside the dataset", self.refused("--out", str(self.src / "recovered")))

    def test_out_deeper_inside_source(self):
        self.assertIn("outside the dataset", self.refused("--out", str(self.src / "meta" / "a" / "b")))

    def test_out_is_source(self):
        self.assertIn("outside the dataset", self.refused("--out", str(self.src)))

    def test_out_through_link_into_source(self):
        (self.base / "link").symlink_to(self.src)
        self.before = snapshot(self.base)
        self.assertIn("outside the dataset", self.refused("--out", str(self.base / "link" / "recovered")))

    def test_out_contains_source(self):
        self.assertIn("outside the dataset", self.refused("--out", str(self.base)))

    def test_dry_run_out_inside_source(self):
        self.assertIn("outside the dataset", self.refused("--out", str(self.src / "x"), "--dry-run"))

    def fresh_run(self, *args, tmpdir: Path):
        """The script in a new Python process with the real environment and TMPDIR set."""
        env = {k: v for k, v in os.environ.items() if k not in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")}
        env["TMPDIR"] = str(tmpdir)
        return subprocess.run([sys.executable, "-B", str(HERE / "lerobot_recover.py"), str(self.src), *args],
                              capture_output=True, text=True, env=env, timeout=120)

    def test_tmpdir_inside_source_not_probed(self):
        """Fresh process, TMPDIR inside the dataset: nothing in the dataset is created, removed or
        touched, on --dry-run or on a real run (the v2.1 dataset stops it after the path checks)."""
        x = self.src / "x"
        x.mkdir()
        for args in (["--dry-run"], ["--out", str(self.base / "out")]):
            age(self.src)
            before = stat_snapshot(self.src)
            cp = self.fresh_run(*args, tmpdir=x)
            self.assertIn("not v3.x", cp.stderr)  # got past the path checks
            self.assertEqual(stat_snapshot(self.src), before, f"{args}: the dataset tree changed")
            self.assertFalse((self.base / "out").exists(), "a refused run left an output directory")
            self.assertEqual(sorted(c.name for c in self.base.iterdir()), ["ds"], "a refused run left a directory")

    def test_control_tmpdir_probe_is_visible(self):
        """Control: the same snapshot sees a temp-dir probe (CPython's gettempdir) inside the dataset."""
        x = self.src / "x"
        x.mkdir()
        age(self.src)
        before = stat_snapshot(self.src)
        env = dict(os.environ, TMPDIR=str(x))
        subprocess.run([sys.executable, "-I", "-c", "import tempfile; tempfile.gettempdir()"], env=env, check=True)
        self.assertNotEqual(stat_snapshot(self.src), before)

    def test_tempdir_restored_after_main(self):
        old, old_env = tempfile.tempdir, {k: os.environ.get(k) for k in lr.SCRATCH_ENV}
        self.refused("--out", str(self.base / "elsewhere"))
        self.assertEqual(tempfile.tempdir, old)
        self.assertEqual({k: os.environ.get(k) for k in lr.SCRATCH_ENV}, old_env)

    def test_leftover_scratch_refused(self):
        (self.base / "elsewhere.recover-tmp").mkdir()
        (self.base / "elsewhere.recover-tmp" / "SENTINEL").write_text("x")
        self.before = snapshot(self.base)
        self.assertIn("already exists", self.refused("--out", str(self.base / "elsewhere")))

    def test_missing_out_parent_refused(self):
        """--out under a directory that does not exist: refused with and without --dry-run, and the
        existing ancestor is unchanged (no parent, output or scratch directory is created)."""
        for extra in ([], ["--dry-run"]):
            age(self.base)
            before = stat_snapshot(self.base)
            msg = self.refused("--out", str(self.base / "missing" / "deeper" / "x"), *extra)
            self.assertIn("create the parent directory first", msg)
            self.assertEqual(stat_snapshot(self.base), before, f"{extra}: the existing ancestor changed")

    def test_control_sibling_out_passes_placement(self):
        msg = self.refused("--out", str(self.base / "elsewhere"))
        self.assertIn("not v3.x", msg)  # got past the placement checks to the info.json check
        self.assertFalse((self.base / "elsewhere").exists())


class DatasetInputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()
        self.src = self.base / "ds"
        (self.src / "data/chunk-000").mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_link_out_of_dataset_refused(self):
        (self.base / "elsewhere.parquet").write_bytes(b"x")
        (self.src / "data/chunk-000/file-000.parquet").symlink_to(self.base / "elsewhere.parquet")
        with self.assertRaises(SystemExit):
            lr.dataset_files(self.src, "data/chunk-*/file-*.parquet")

    def test_control_regular_files_listed(self):
        (self.src / "data/chunk-000/file-000.parquet").write_bytes(b"x")
        (self.src / "data/chunk-000/file-001.parquet").write_bytes(b"y")
        got = lr.dataset_files(self.src, "data/chunk-*/file-*.parquet")
        self.assertEqual([p.name for p in got], ["file-000.parquet", "file-001.parquet"])


class VideoCopyOptIn(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()
        # the run's own scratch directory, as main() sets it (copies of named files go there)
        self.scratch = self.base / "run.recover-tmp"
        self.scratch.mkdir(mode=0o700)
        self.old_tempdir, tempfile.tempdir = tempfile.tempdir, str(self.scratch)

    def tearDown(self):
        tempfile.tempdir = self.old_tempdir
        self.tmp.cleanup()

    def refused(self, p: Path) -> str:
        with self.assertRaises(SystemExit) as cm:
            lr.video_copy_candidates([p])
        return str(cm.exception.code)

    def test_nothing_named_nothing_used(self):
        self.assertEqual(lr.video_copy_candidates([]), [])
        self.assertIsNone(lr.find_complete_copy(self.base / "cut.mp4", 10, []))

    def test_private_directory_refused(self):
        d = self.base / "private"
        d.mkdir(mode=0o700)
        (d / "tmpabc.mp4").write_bytes(b"x")
        self.assertIn("not a regular file", self.refused(d))

    def test_shared_directory_refused(self):
        d = self.base / "shared"
        d.mkdir()
        os.chmod(d, 0o1777)
        self.assertIn("not a regular file", self.refused(d))

    def test_group_writable_file_refused(self):
        f = self.base / "tmpabc.mp4"
        f.write_bytes(b"x")
        os.chmod(f, 0o660)
        self.assertIn("other users", self.refused(f))

    def test_other_writable_file_refused(self):
        f = self.base / "tmpabc.mp4"
        f.write_bytes(b"x")
        os.chmod(f, 0o606)
        self.assertIn("other users", self.refused(f))

    def test_link_refused(self):
        (self.base / "real.mp4").write_bytes(b"x")
        (self.base / "link.mp4").symlink_to(self.base / "real.mp4")
        self.assertIn("symbolic link", self.refused(self.base / "link.mp4"))

    def test_missing_refused(self):
        self.refused(self.base / "nope.mp4")

    def test_control_private_file_accepted(self):
        f = self.base / "tmpabc.mp4"
        f.write_bytes(b"x")
        os.chmod(f, 0o600)
        g = self.base / "tmpdef.mp4"
        g.write_bytes(b"x")
        os.chmod(g, 0o644)
        self.assertEqual([p.name for p in lr.video_copy_candidates([f, g])], ["tmpabc.mp4", "tmpdef.mp4"])


    def test_replaced_after_check_not_read(self):
        """The named file is replaced by another file right after its owner/mode/type check (hook on
        the status call).  What the run reads afterwards must be the checked bytes."""
        f = self.base / "tmpabc.mp4"
        checked = b"checked recording " * 4096
        f.write_bytes(checked)
        os.chmod(f, 0o600)
        other = self.base / "other.mp4"
        other.write_bytes(b"another recording " * 4096)
        os.chmod(other, 0o600)
        swapped = []
        real_lstat, real_fstat = os.lstat, os.fstat

        def swap_after(real):
            def hook(x, *a, **k):
                r = real(x, *a, **k)
                if not swapped and (isinstance(x, int) or Path(x) == f):
                    os.replace(other, f)
                    swapped.append(x)
                return r
            return hook

        with mock.patch.object(os, "lstat", swap_after(real_lstat)), mock.patch.object(os, "fstat", swap_after(real_fstat)):
            got = lr.video_copy_candidates([f])
        self.assertTrue(swapped, "the hook did not run")
        self.assertEqual(f.read_bytes()[:18], b"another recording ", "the name was not replaced")
        self.assertEqual(Path(got[0]).read_bytes(), checked, "the run would read the file put in place after the check")
        self.assertTrue(lr.inside(Path(got[0]).resolve(), self.scratch.resolve()), "the copy is not in the scratch dir")


class StagedInputs(unittest.TestCase):
    """Staged frames are reached from the dataset root one directory at a time, never through a
    link at any level (images/, the camera directory, the episode directory or the frame), and
    always from the root handle opened once for the run."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "ds"
        self.ep = self.root / "images" / "cam" / "episode-000000"
        self.ep.mkdir(parents=True)
        (self.ep / "frame-000000.png").write_bytes(b"inside")
        self.outside = self.base / "outside" / "images" / "cam" / "episode-000000"
        self.outside.mkdir(parents=True)
        (self.outside / "frame-000000.png").write_bytes(b"OUTSIDE")
        self.inner = self.root / "elsewhere"  # a second copy inside the dataset, for links that stay inside
        shutil.copytree(self.root / "images", self.inner)
        self.rfd = lr.open_root(self.root)

    def tearDown(self):
        os.close(self.rfd)
        self.tmp.cleanup()

    def read_from(self, open_dir):
        fd = open_dir("cam", 0)
        self.assertIsNotNone(fd)
        try:
            return lr.read_frame_at(fd, "frame-000000.png")
        finally:
            os.close(fd)

    def read(self):
        return self.read_from(lambda vk, e: lr.staged_dir_fd(self.rfd, vk, e))

    def replace_root(self, how):
        self.root.rename(self.base / "ds-old")
        if how == "link":
            self.root.symlink_to(self.base / "outside")
        else:
            (self.base / "outside").rename(self.root)

    def relink(self, p: Path, target: Path):
        shutil.rmtree(p)
        p.symlink_to(target)

    def test_control_plain_directories_read(self):
        self.assertEqual(self.read(), b"inside")

    def test_control_missing_directory_is_none(self):
        self.assertIsNone(lr.staged_dir_fd(self.rfd, "cam", 1))
        self.assertIsNone(lr.staged_dir_fd(self.rfd, "other", 0))

    def test_images_link_inside_dataset_refused(self):
        self.relink(self.root / "images", self.inner)
        with self.assertRaises(OSError):
            self.read()

    def test_camera_link_inside_dataset_refused(self):
        self.relink(self.root / "images" / "cam", self.inner / "cam")
        with self.assertRaises(OSError):
            self.read()

    def test_camera_link_outside_refused(self):
        self.relink(self.root / "images" / "cam", self.outside.parent)
        with self.assertRaises(OSError):
            self.read()

    def test_episode_link_refused(self):
        self.relink(self.ep, self.outside)
        with self.assertRaises(OSError):
            self.read()

    def test_frame_link_refused(self):
        (self.ep / "frame-000000.png").unlink()
        (self.ep / "frame-000000.png").symlink_to(self.outside / "frame-000000.png")
        with self.assertRaises(OSError):
            self.read()

    def test_camera_key_with_separator_refused(self):
        for vk in ("../outside/images/cam", "a/b", "..", ""):
            with self.assertRaises(OSError):
                lr.staged_dir_fd(self.rfd, vk, 0)

    def test_parent_swapped_after_open_not_followed(self):
        # the plan opened the chain; a later swap of the camera directory for a link must not
        # redirect a fresh open (the copy step opens the chain again the same way)
        fd = lr.staged_dir_fd(self.rfd, "cam", 0)
        os.close(fd)
        (self.root / "images" / "cam").rename(self.root / "images" / "cam-old")
        (self.root / "images" / "cam").symlink_to(self.outside.parent)
        with self.assertRaises(OSError):
            self.read()


    def test_root_link_refused(self):
        link = self.base / "ds-link"
        link.symlink_to(self.root)
        with self.assertRaises(OSError):
            lr.open_root(link)

    def test_root_replaced_after_pin_reads_pinned_tree(self):
        # the root pathname is replaced (by a link, or by another directory) after the handle was
        # pinned: later opens still read the pinned dataset, not the tree now at that pathname
        for how in ("link", "dir"):
            with self.subTest(how=how):
                self.tearDown()
                self.setUp()
                self.replace_root(how)
                self.assertEqual(self.read(), b"inside")

    def test_recovery_plan_and_copy_use_the_pinned_root(self):
        # Recovery.staged_dir is the one route for the plan and the copy (staged_frames, write)
        for how in ("link", "dir"):
            with self.subTest(how=how):
                r = lr.Recovery(self.root, self.base / "out", "local/t")
                try:
                    self.assertEqual(self.read_from(r.staged_dir), b"inside")  # plan
                    self.replace_root(how)
                    self.assertEqual(self.read_from(r.staged_dir), b"inside")  # copy
                finally:
                    r.close()
                    self.tearDown()
                    self.setUp()


class EncoderFields(unittest.TestCase):
    """Only checked, typed encoder fields come from a dataset's info.json."""

    ORDINARY = {"video.codec": "av1", "video.pix_fmt": "yuv420p", "video.g": 2, "video.crf": 30,
                "video.preset": 12, "video.fast_decode": 0, "video.video_backend": "pyav",
                "video.extra_options": {}, "video.height": 48, "video.width": 64, "video.fps": 30}

    def test_control_ordinary_fields_kept(self):
        kw, ignored = lr.encoder_kwargs(self.ORDINARY)
        self.assertEqual(kw, {"vcodec": "av1", "pix_fmt": "yuv420p", "g": 2, "crf": 30, "preset": 12, "fast_decode": 0})
        self.assertEqual(ignored, [])

    def test_control_h264_name_preset_kept(self):
        kw, _ = lr.encoder_kwargs({"video.codec": "h264", "video.preset": "medium", "video.crf": 23.5})
        self.assertEqual(kw, {"vcodec": "h264", "preset": "medium", "crf": 23.5})

    def test_none_and_empty(self):
        self.assertEqual(lr.encoder_kwargs(None), ({}, []))
        self.assertEqual(lr.encoder_kwargs({}), ({}, []))

    def test_extra_options_never_taken(self):
        info = dict(self.ORDINARY, **{"video.codec": "hevc",
                                      "video.extra_options": {"x265-params": "analysis-save=/x/side.dat"}})
        kw, ignored = lr.encoder_kwargs(info)
        self.assertNotIn("extra_options", kw)
        self.assertIn("video.extra_options", ignored)
        self.assertNotIn("/x/side.dat", repr(kw))

    def test_backend_never_taken(self):
        kw, ignored = lr.encoder_kwargs({"video.video_backend": "other"})
        self.assertEqual(kw, {})
        self.assertEqual(ignored, ["video.video_backend"])

    def test_untyped_or_out_of_range_fields_dropped(self):
        bad = {"video.codec": "hevc_nvenc", "video.pix_fmt": "yuv420p:x=/tmp/f", "video.g": True,
               "video.crf": "30", "video.preset": "slow:stats=/tmp/s", "video.fast_decode": 9}
        kw, ignored = lr.encoder_kwargs(bad)
        self.assertEqual(kw, {})
        self.assertEqual(sorted(ignored), sorted(bad))


class ResumeHint(unittest.TestCase):
    """The resume command the script prints can be pasted into a shell as one argument."""

    PATHS = ["/data/out dir/it's-recovered", "/data/plain-recovered", "/d/a  b/$HOME/`x`"]

    def test_shlex_round_trip(self):
        for p in self.PATHS:
            toks = shlex.split(lr.resume_hint(Path(p)))
            self.assertIn(f"--dataset.root={p}", toks, p)
            self.assertIn("--dataset.push_to_hub=false", toks)

    def test_bash_round_trip(self):
        for p in self.PATHS:
            tok = lr.resume_hint(Path(p)).split(" --resume")[0].split("... ", 1)[1]
            cp = subprocess.run(["bash", "-c", "printf '%s\\n' " + tok], capture_output=True, text=True, check=True)
            self.assertEqual(cp.stdout, f"--dataset.root={p}\n", p)

    def test_control_unquoted_path_splits(self):
        p = "/data/out dir/x"
        cp = subprocess.run(["bash", "-c", f"printf '%s\\n' --dataset.root={p}"], capture_output=True, text=True, check=True)
        self.assertEqual(len(cp.stdout.splitlines()), 2)


class KitScratch(unittest.TestCase):
    """The fixture runner and checker refuse an existing or overlapping scratch directory."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()
        self.crashed = make_source(self.base)

    def tearDown(self):
        self.tmp.cleanup()

    def test_runner_refuses_existing_out(self):
        out = self.base / "runs"
        (out / "ref").mkdir(parents=True)
        (out / "ref" / "SENTINEL").write_text("x")
        before = snapshot(self.base)
        cp = subprocess.run(["bash", str(HERE / "crashkit/run_fixtures.sh"), "/bin/false", str(HERE), str(out), "ref"],
                            capture_output=True, text=True, timeout=60)
        self.assertEqual(cp.returncode, 2, cp.stderr)
        self.assertIn("must be a new directory", cp.stderr)
        self.assertEqual(snapshot(self.base), before)

    def move5_runner(self, n_mp4: int):
        """run_fixtures.sh move5 with a stand-in Python that leaves n_mp4 temporary mp4s in the
        fixture's temp dir and logs every call."""
        fake = self.base / "fakepy"
        fake.write_text('#!/bin/sh\necho "$*" >> "$FAKE_LOG"\ncase "$2" in */record_crash.py)\n'
                        '  i=0; while [ $i -lt "$FAKE_MP4S" ]; do : > "$TMPDIR/tmp$i.mp4"; i=$((i+1)); done;;\nesac\n')
        os.chmod(fake, 0o700)
        log = self.base / f"calls-{n_mp4}.txt"
        out = self.base / f"runs-{n_mp4}"
        env = dict(os.environ, FAKE_LOG=str(log), FAKE_MP4S=str(n_mp4))
        cp = subprocess.run(["bash", str(HERE / "crashkit/run_fixtures.sh"), str(fake), str(HERE), str(out), "move5"],
                            capture_output=True, text=True, timeout=60, env=env)
        return cp, log.read_text() if log.exists() else ""

    def test_move5_runner_stops_without_exactly_one_copy(self):
        for n in (0, 2):
            cp, calls = self.move5_runner(n)
            self.assertNotEqual(cp.returncode, 0, f"{n} temporary mp4s: the runner exited 0")
            self.assertIn("expected exactly one temporary mp4", cp.stderr)
            self.assertNotIn("check.py", calls, f"{n} temporary mp4s: recovery ran anyway")

    def test_control_move5_runner_uses_the_one_copy(self):
        cp, calls = self.move5_runner(1)
        self.assertIn("check.py", calls)
        self.assertIn("--video-copy", calls)
        self.assertNotIn("expected exactly one", cp.stderr)

    def checker(self, work: Path):
        return subprocess.run(
            [sys.executable, "-B", str(HERE / "crashkit/check.py"), "--name", "t", "--crashed", str(self.crashed),
             "--log", str(self.base / "log.jsonl"), "--work", str(work), "--recover", "/bin/false", "--record", "/bin/false"],
            capture_output=True, text=True, timeout=60)

    def test_checker_refuses_existing_work(self):
        work = self.base / "chk"
        (work / "recovered").mkdir(parents=True)
        (work / "recovered" / "SENTINEL").write_text("x")
        before = snapshot(self.base)
        cp = self.checker(work)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("FileExistsError", cp.stderr)
        self.assertEqual(snapshot(self.base), before)

    def test_checker_refuses_work_inside_crashed(self):
        before = snapshot(self.base)
        cp = self.checker(self.crashed / "chk")
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("overlaps", cp.stderr)
        self.assertEqual(snapshot(self.base), before)

    def test_checker_refuses_work_containing_crashed(self):
        before = snapshot(self.base)
        cp = self.checker(self.base)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("overlaps", cp.stderr)
        self.assertEqual(snapshot(self.base), before)

    def test_control_checker_creates_new_work(self):
        work = self.base / "fresh"
        self.checker(work)  # fails later (no lerobot / no log here is fine); the directory is created fresh
        self.assertTrue(work.is_dir())
        self.assertEqual(os.stat(work).st_mode & 0o777, 0o700)



sys.path.insert(0, str(HERE / "crashkit"))
import selftrap  # noqa: E402


class _FakeLibc:
    def __init__(self, set_rc=0, get_rc=0):
        self.set_rc, self.get_rc, self.calls = set_rc, get_rc, []

    def prctl(self, op, *a):
        self.calls.append(op)
        return self.set_rc if op == selftrap.PR_SET_DUMPABLE else self.get_rc


class SelfTrap(unittest.TestCase):
    """encoder_close: SIGTRAP only after core dumps are off; otherwise a fixture_error and no signal."""

    def run_trap(self, libc):
        kills, exits = [], []
        with tempfile.TemporaryFile("w+") as log:
            selftrap.trap(log, {"killed": "encoder_close 0 x", "ep": 0}, libc=libc,
                          kill=lambda pid, sig: kills.append((pid, sig)), exit_=exits.append)
            log.seek(0)
            lines = [json.loads(x) for x in log.read().splitlines()]
        return kills, exits, lines

    def test_no_signal_without_dump_suppression(self):
        cases = {"set fails": _FakeLibc(set_rc=-1), "reads back 1": _FakeLibc(get_rc=1), "no prctl": object()}
        for what, libc in cases.items():
            kills, exits, lines = self.run_trap(libc)
            self.assertEqual(kills, [], f"{what}: a signal was sent")
            self.assertEqual(exits, [selftrap.REFUSED_RC], what)
            self.assertEqual(len(lines), 1, what)
            self.assertIn("fixture_error", lines[0], what)
            self.assertNotIn("signal", lines[0], what)

    def test_control_signal_after_suppression(self):
        libc = _FakeLibc()
        kills, exits, lines = self.run_trap(libc)
        self.assertEqual(kills, [(os.getpid(), signal.SIGTRAP)])
        self.assertEqual(exits, [])
        self.assertEqual(libc.calls, [selftrap.PR_SET_DUMPABLE, selftrap.PR_GET_DUMPABLE])
        self.assertEqual(lines, [{"killed": "encoder_close 0 x", "ep": 0, "signal": "SIGTRAP"}])

    @unittest.skipUnless(sys.platform.startswith("linux"), "prctl(PR_SET_DUMPABLE) is Linux only")
    def test_control_real_self_signal(self):
        with tempfile.TemporaryDirectory() as t:
            log = Path(t) / "log.jsonl"
            code = ("import sys; sys.path.insert(0, sys.argv[1]); import selftrap; "
                    "selftrap.trap(open(sys.argv[2], 'a'), {'killed': 'x'}); print('survived')")
            cp = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(HERE / "crashkit"), str(log)],
                                capture_output=True, text=True, timeout=60)
            self.assertEqual(cp.returncode, -signal.SIGTRAP, cp.stderr)
            self.assertNotIn("survived", cp.stdout)
            self.assertEqual([json.loads(x) for x in log.read_text().splitlines()],
                             [{"killed": "x", "signal": "SIGTRAP"}])


STUB = r"""#!{py}
import json, os, sys
a = sys.argv[1:]
mode, target = os.environ.get("STUB_MODE", "ok"), os.environ.get("STUB_TARGET", "s1close6")
if a[0] == "-c":
    print(os.environ.get("STUB_START", "fork"))
    sys.exit(0)
if a[:2] == ["-I", "-B"]:
    os.execv({py!r}, [{py!r}, *a])
script = os.path.basename(a[1])
if script == "record_crash.py":
    ep = int(os.environ["CRASH_AT"].split(":")[1])
    root = [x.split("=", 1)[1] for x in a if x.startswith("--dataset.root=")]
    assert len(root) == 1, a
    os.makedirs(root[0])
    name = os.path.basename(os.path.dirname(root[0]))
    if mode in ("frames", "unreadable"):  # one staged frame of episode 6 per fixture
        ep_dir = os.path.join(root[0], "images", "observation.images.cam", "episode-000006")
        os.makedirs(ep_dir)
        open(os.path.join(ep_dir, "frame-000000.png"), "wb").close()
        if mode == "unreadable" and name == target:
            os.chmod(ep_dir, 0o300)  # listable as a name, its entries unreadable
    rec = {{"killed": "encoder_close %d x" % ep, "phase": "encoder_close", "ep": ep, "pid": os.getpid()}}
    if mode == "fixture_error" and name == target:
        rec["fixture_error"] = "core dumps not suppressed"
    else:
        rec["signal"] = "SIGTRAP"
    with open(os.environ["CRASH_LOG"], "a") as f:
        f.write(json.dumps(rec) + "\n")
    rc = 1 if "--robot.num_cameras=2" in a and "--dataset.streaming_encoding=true" not in a else 133
    sys.exit(0 if mode == "record_rc" and name == target else rc)
if script == "check.py":
    name = a[a.index("--name") + 1]
    if name == target and mode == "check_fail":
        sys.exit(1)
    if name == target and mode == "malformed":
        print("{{not json")
        sys.exit(0)
    nc = name in ("c2close0", "s1close0", "s2close0") and not (mode == "wrong_pass" and name == target)
    row = {{"name": name, "result": "FAIL" if nc else "PASS"}}
    if mode == "pad":
        row["pad"] = "x" * 600
    if nc:
        row.update(recover_rc=1, recover_err="no complete episode in data files; nothing to write")
    print(json.dumps(row))
    sys.exit(0)
sys.exit(99)
"""


class CloseRunner(unittest.TestCase):
    """run_close.sh with a stand-in Python: exit 0 only when all 8 fixtures come out as expected."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()
        self.stub = self.base / "stubpy"
        self.stub.write_text(STUB.format(py=sys.executable))
        os.chmod(self.stub, 0o700)

    def tearDown(self):
        self.tmp.cleanup()

    def runner(self, mode="ok", target="s1close6", start="fork", out_name="runs with space ' $x", wrap=(), env_extra=None):
        out = self.base / mode / out_name
        env = dict(os.environ, STUB_MODE=mode, STUB_TARGET=target, STUB_START=start, PAR="2", **(env_extra or {}))
        cmd = [*wrap, "bash", str(HERE / "crashkit/run_close.sh"), str(self.stub), str(HERE), str(out)]
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
        return cp, out

    def rows(self, out):
        p = out / "results.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def test_control_all_expected_with_spaces_in_out(self):
        cp, out = self.runner()
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("8 of 8 fixtures as expected", cp.stdout)
        rows = self.rows(out)
        self.assertEqual([r["name"] for r in rows],
                         ["c1close0", "c1close6", "c2close0", "c2close6", "s1close0", "s1close6", "s2close0", "s2close6"])
        self.assertEqual({r["name"]: r["record_rc"] for r in rows if r["name"].startswith("c2")},
                         {"c2close0": 1, "c2close6": 1})
        self.assertFalse((out / "runner-failed.txt").exists())

    def test_incomplete_or_unexpected_runs_fail(self):
        for mode in ("check_fail", "malformed", "record_rc", "fixture_error"):
            cp, out = self.runner(mode=mode)
            self.assertEqual(cp.returncode, 1, f"{mode}: {cp.stdout}{cp.stderr}")
            self.assertIn("7 of 8 fixtures as expected", cp.stdout, mode)
            self.assertEqual((out / "runner-failed.txt").read_text().split(), ["s1close6"], mode)

    def test_unexpected_pass_without_complete_episode_fails(self):
        cp, out = self.runner(mode="wrong_pass", target="c2close0")
        self.assertEqual(cp.returncode, 1, cp.stdout + cp.stderr)
        self.assertIn("expected the no-complete-episode refusal", cp.stderr)

    def test_aggregate_write_failure_fails(self):
        # 1 KiB file-size limit with SIGXFSZ ignored: each ~650-byte row.json fits, results.jsonl does not
        cp, out = self.runner(mode="pad", wrap=("bash", "-c", 'trap "" XFSZ; ulimit -f 1; exec "$@"', "limit"))
        self.assertEqual(cp.returncode, 1, cp.stdout + cp.stderr)
        self.assertIn("8 of 8 fixtures as expected", cp.stdout)  # every fixture ran as expected ...
        self.assertIn("writing results.jsonl failed", cp.stderr)  # ... but the aggregate is incomplete
        self.assertIn("aggregate: results.jsonl", cp.stderr)
        self.assertNotIn("run_close: OK", cp.stdout)
        self.assertLess((out / "results.jsonl").stat().st_size, 8 * 600)
        # control: the same rows without the limit
        cp, out = self.runner(mode="pad", out_name="control")
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("run_close: OK", cp.stdout)
        self.assertEqual(len(self.rows(out)), 8)

    def test_aggregate_check_rejects_incomplete_or_reordered_rows(self):
        cp, out = self.runner()
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        agg, plan = out / "results.jsonl", out / "plan.txt"
        good, good_plan = agg.read_bytes(), plan.read_bytes()
        lines = good.splitlines(keepends=True)

        def check():
            return subprocess.run([sys.executable, "-I", "-B", str(HERE / "crashkit/close_expect.py"),
                                   "--aggregate", str(out)], capture_output=True, text=True, timeout=30)

        self.assertEqual(check().returncode, 0, check().stderr)  # control
        cases = {
            "truncated last row": (good[:-40], good_plan),
            "no final newline": (good[:-1], good_plan),
            "a row missing": (b"".join(lines[:-1]), good_plan),
            "rows swapped": (b"".join([lines[1], lines[0], *lines[2:]]), good_plan),
            "row differs from row.json": (good.replace(b'"result": "PASS"', b'"result": "PASS" ', 1), good_plan),
            "short plan": (good, b"".join(good_plan.splitlines(keepends=True)[:-1])),
        }
        for case, (data, plan_bytes) in cases.items():
            agg.write_bytes(data)
            plan.write_bytes(plan_bytes)
            cp = check()
            self.assertEqual(cp.returncode, 1, case)
            self.assertIn("aggregate:", cp.stderr, case)
        agg.unlink()
        plan.write_bytes(good_plan)
        self.assertEqual(check().returncode, 1, "missing results.jsonl")

    def test_failed_frame_listing_fails(self):
        def assert_listing_failed(cp, out, case):
            self.assertEqual(cp.returncode, 1, f"{case}: {cp.stdout}{cp.stderr}")
            self.assertIn("s1close6: cannot list or write leftovers.txt", cp.stderr, case)
            self.assertEqual((out / "runner-failed.txt").read_text().split(), ["s1close6"], case)
            self.assertNotIn("run_close: OK", cp.stdout, case)

        # control: one readable staged frame per fixture is listed with its count, and the run passes
        cp, out = self.runner(mode="frames")
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("run_close: OK", cp.stdout)
        self.assertIn("images/observation.images.cam/episode-000006 1\n",
                      (out / "s1close6" / "leftovers.txt").read_text())
        # an ls that fails on the target's frames (any uid): before the fix, echo printed a count of 0
        fake = self.base / "fakebin"
        fake.mkdir()
        (fake / "ls").write_text('#!/bin/sh\ncase "$PWD" in */s1close6/*) echo "ls: cannot open directory" >&2; exit 2;; esac\n'
                                 f'exec {shutil.which("ls")} "$@"\n')
        os.chmod(fake / "ls", 0o700)
        cp, out = self.runner(mode="frames", out_name="fake ls",
                              env_extra={"PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"})
        assert_listing_failed(cp, out, "failing ls")
        # the case found in review: an episode directory the runner cannot read (root reads it anyway)
        if os.geteuid() != 0:
            cp, out = self.runner(mode="unreadable")
            ep = out / "s1close6" / "ds" / "images" / "observation.images.cam" / "episode-000006"
            try:
                assert_listing_failed(cp, out, "unreadable episode directory")
            finally:
                os.chmod(ep, 0o700)

    def test_refuses_other_start_method(self):
        cp, out = self.runner(start="forkserver")
        self.assertEqual(cp.returncode, 2)
        self.assertIn("not fork", cp.stderr)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
