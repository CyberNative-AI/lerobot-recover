"""The load check and the video reader use local files only (needs lerobot and PyAV).

Without lerobot these tests are skipped with the import error as the reason;
set REQUIRE_LEROBOT=1 to make a missing dependency fail instead.
"""

import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lerobot_recover as lr  # noqa: E402  (sets Hugging Face offline mode before lerobot is imported)
from test_guards import age, snapshot, stat_snapshot  # noqa: E402

try:
    import av
    import numpy as np
    from lerobot.datasets import dataset_metadata as dmd
    from lerobot.datasets import lerobot_dataset as lds
    from lerobot.datasets.utils import DEFAULT_DATA_PATH, DEFAULT_VIDEO_PATH

    DEP_ERR = None
except Exception as e:  # noqa: BLE001
    DEP_ERR = f"{type(e).__name__}: {e}"
if DEP_ERR and os.environ.get("REQUIRE_LEROBOT") == "1":
    raise ImportError(DEP_ERR)

FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
    "action": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
}


class NetGuard:
    """Records and refuses any DNS lookup or socket connect made from Python while active."""

    def __enter__(self):
        self.calls = []
        self._orig = (socket.getaddrinfo, socket.socket.connect, socket.create_connection)

        def rec(name):
            def f(*a, **k):
                self.calls.append(name)
                raise OSError(f"network blocked by test: {name}")

            return f

        socket.getaddrinfo = rec("getaddrinfo")
        socket.socket.connect = rec("connect")
        socket.create_connection = rec("create_connection")
        return self

    def __exit__(self, *exc):
        socket.getaddrinfo, socket.socket.connect, socket.create_connection = self._orig


class HubSpy:
    """Counts calls into LeRobot's Hub fallbacks (then lets them run, for the control)."""

    def __enter__(self):
        self.calls = []
        self.saved = []
        for owner, names in ((lds, lr.HUB_FUNCTIONS), (dmd, lr.HUB_FUNCTIONS),
                             (lds.LeRobotDataset, lr.HUB_METHODS), (dmd.LeRobotDatasetMetadata, lr.HUB_METHODS)):
            for n in names:
                if n in vars(owner):
                    orig = vars(owner)[n]
                    self.saved.append((owner, n, orig))
                    setattr(owner, n, self._wrap(n, orig))
        return self

    def _wrap(self, n, orig):
        def f(*a, **k):
            self.calls.append(n)
            return orig(*a, **k)

        return f

    def __exit__(self, *exc):
        for owner, n, orig in reversed(self.saved):
            setattr(owner, n, orig)


@unittest.skipIf(DEP_ERR is not None, f"needs lerobot + PyAV: {DEP_ERR}")
class LocalOnlyCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name).resolve()
        cls.made = cls.base / "made"
        ds = lds.LeRobotDataset.create("local/tiny", fps=10, features=FEATURES, root=cls.made, use_videos=False)
        for e in range(2):
            for i in range(5):
                ds.add_frame({"observation.state": np.array([e, i], np.float32),
                              "action": np.zeros(2, np.float32), "task": "t"})
            ds.save_episode()
        ds.finalize()
        cls.episodes = [dict(r) for r in lds.LeRobotDataset("local/tiny", root=cls.made).meta.episodes]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def copy(self, name):
        d = self.base / name
        shutil.copytree(self.made, d)
        return d

    def assert_local_failure(self, d, call):
        before = lr.tree_state(d)
        with NetGuard() as net, HubSpy() as hub:
            with self.assertRaises(lr.LocalCheckError) as cm:
                call()
        self.assertEqual(net.calls, [], "network was touched")
        self.assertEqual(hub.calls, [], "a Hub fallback was called")
        self.assertEqual(lr.tree_state(d), before, "the check changed the directory")
        return str(cm.exception)

    def test_intact_dataset_checks_locally(self):
        d = self.copy("intact")
        before = lr.tree_state(d)
        with NetGuard() as net, HubSpy() as hub:
            msg = lr.verify(d, "local/tiny", self.episodes, [])
        self.assertIn("2 episodes, 10 frames", msg)
        self.assertEqual((net.calls, hub.calls), ([], []))
        self.assertEqual(lr.tree_state(d), before)

    def test_missing_episode_metadata(self):
        d = self.copy("no-episodes")
        shutil.rmtree(d / "meta/episodes")
        msg = self.assert_local_failure(d, lambda: lr.verify(d, "local/tiny", self.episodes, []))
        self.assertIn("missing", msg)

    def test_missing_data_file(self):
        d = self.copy("no-data")
        for f in d.glob("data/chunk-*/file-*.parquet"):
            f.unlink()
        msg = self.assert_local_failure(d, lambda: lr.verify(d, "local/tiny", self.episodes, []))
        self.assertIn("missing", msg)

    def fallback_case(self, name, damage):
        """load_local (no pre-check) must refuse the fallback; plain LeRobotDataset must reach it."""
        d = self.copy(name)
        damage(d)
        msg = self.assert_local_failure(d, lambda: lr.load_local(d, "local/tiny"))
        self.assertIn("blocked", msg)
        # control: the same damage sends plain LeRobot into a Hub fallback (offline mode stops the request)
        c = self.copy(name + "-control")
        damage(c)
        with NetGuard(), HubSpy() as hub:
            try:
                lds.LeRobotDataset("local/tiny", root=c)
            except BaseException:  # noqa: BLE001
                pass
        self.assertTrue(hub.calls, "control did not reach a Hub fallback: the test would prove nothing")

    def test_fallback_branch_metadata(self):
        self.fallback_case("fb-meta", lambda d: shutil.rmtree(d / "meta/episodes"))

    def test_fallback_branch_data(self):
        self.fallback_case("fb-data", lambda d: [f.unlink() for f in d.glob("data/chunk-*/file-*.parquet")])

    def test_hub_fallbacks_restored_after_check(self):
        orig = lds.snapshot_download
        d = self.copy("restore")
        shutil.rmtree(d / "meta/episodes")
        with self.assertRaises(lr.LocalCheckError):
            lr.load_local(d, "local/tiny")
        self.assertIs(lds.snapshot_download, orig)


@unittest.skipIf(DEP_ERR is not None, f"needs lerobot + PyAV: {DEP_ERR}")
class PinnedReader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()
        self.real = self.base / "real.mp4"
        with av.open(str(self.real), mode="w") as c:
            st = c.add_stream("mpeg4", rate=10)
            st.width, st.height, st.pix_fmt = 64, 48, "yuv420p"
            for i in range(10):
                fr = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 20, np.uint8), format="rgb24")
                for p in st.encode(fr):
                    c.mux(p)
            for p in st.encode():
                c.mux(p)

    def tearDown(self):
        self.tmp.cleanup()

    def test_control_real_mp4_reads(self):
        pts, st = lr.video_frames(self.real)
        self.assertEqual((len(pts), st), (10, "ok"))

    def test_concat_script_named_mp4_not_followed(self):
        fake = self.base / "fake.mp4"
        fake.write_text("ffconcat version 1.0\nfile 'real.mp4'\n")
        pts, st = lr.video_frames(fake)
        self.assertIsNone(pts, st)
        # control: without the pinned format, FFmpeg probes the script and reads the file it names
        with av.open(str(fake)) as c:
            n = sum(1 for _ in c.decode(video=0))
        self.assertEqual(n, 10)

    def test_playlist_named_mp4_not_followed(self):
        fake = self.base / "list.mp4"
        fake.write_text("#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nhttp://127.0.0.1:9/seg.ts\n#EXT-X-ENDLIST\n")
        pts, st = lr.video_frames(fake)
        self.assertIsNone(pts, st)


def fresh_env(tmpdir: Path) -> dict:
    """This environment for a new process, with TMPDIR set and the cache locations that a parent
    which already imported torch passes down removed (a user's shell does not have them)."""
    env = {k: v for k, v in os.environ.items() if k not in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")}
    env["TMPDIR"] = str(tmpdir)
    return env


CAM = "observation.images.cam"
VFEATURES = {**FEATURES, CAM: {"dtype": "video", "shape": (96, 128, 3), "names": ["height", "width", "channels"]}}


@unittest.skipIf(DEP_ERR is not None, f"needs lerobot + PyAV: {DEP_ERR}")
class LayoutAndScratch(unittest.TestCase):
    """A dataset with a camera: path templates in info.json, links, and a full run in a fresh
    process with TMPDIR inside the dataset and an output path that needs shell quoting."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name).resolve()
        cls.made = cls.base / "made"
        ds = lds.LeRobotDataset.create("local/cam", fps=10, features=VFEATURES, root=cls.made, use_videos=True)
        for e in range(2):
            for i in range(5):
                img = np.full((96, 128, 3), 40 * e + 8 * i, np.uint8)
                ds.add_frame({"observation.state": np.array([e, i], np.float32),
                              "action": np.zeros(2, np.float32), CAM: img, "task": "t"})
            ds.save_episode()
        ds.finalize()
        cls.episodes = [dict(r) for r in lds.LeRobotDataset("local/cam", root=cls.made).meta.episodes]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def copy(self, name):
        d = self.base / name
        shutil.copytree(self.made, d, symlinks=True)
        return d

    def decoy(self, name, src):
        """A copy of the dataset's data and video files outside it, where a template could point."""
        d = self.base / name
        shutil.copytree(src / "data", d / "data")
        shutil.copytree(src / "videos", d / "videos")
        return d

    @staticmethod
    def set_templates(root, data_path, video_path):
        p = root / "meta/info.json"
        info = json.loads(p.read_text())
        info["data_path"], info["video_path"] = data_path, video_path
        p.write_text(json.dumps(info, indent=4))

    def test_input_templates_outside_not_carried(self):
        src = self.copy("tmpl-src")
        dec = self.decoy("tmpl-decoy", src)
        self.set_templates(src, "../tmpl-decoy/" + DEFAULT_DATA_PATH, str(dec) + "/" + DEFAULT_VIDEO_PATH)
        before_src, before_dec = snapshot(src), snapshot(dec)
        out = self.base / "tmpl-out"
        with NetGuard() as net:
            rc = lr.main([str(src), "--out", str(out), "--repo-id", "local/cam"])
        self.assertEqual((rc, net.calls), (0, []))
        info = json.loads((out / "meta/info.json").read_text())
        self.assertEqual((info["data_path"], info["video_path"]), (DEFAULT_DATA_PATH, DEFAULT_VIDEO_PATH))
        self.assertEqual(lr.links_in(out), [])
        self.assertFalse(out.with_name(out.name + lr.SCRATCH_SUFFIX).exists())
        self.assertEqual(snapshot(src), before_src, "the original changed")
        self.assertEqual(snapshot(dec), before_dec, "the decoy changed")
        # what LeRobot reads for the result is inside it
        got = lds.LeRobotDataset("local/cam", root=out)
        for ep in self.episodes:
            self.assertTrue(lr.inside((out / got.meta.get_video_file_path(ep["episode_index"], CAM)).resolve(), out))

    def check_refused(self, d, words):
        before = lr.tree_state(d)
        with NetGuard() as net, HubSpy() as hub:
            with self.assertRaises(lr.LocalCheckError) as cm:
                lr.verify(d, "local/cam", self.episodes, [CAM])
        self.assertEqual((net.calls, hub.calls), ([], []))
        self.assertEqual(lr.tree_state(d), before)
        self.assertIn(words, str(cm.exception))

    def test_check_refuses_video_template_outside(self):
        d = self.copy("vt")
        dec = self.decoy("vt-decoy", d)
        self.set_templates(d, DEFAULT_DATA_PATH, str(dec) + "/" + DEFAULT_VIDEO_PATH)
        self.check_refused(d, "outside the output directory")

    def test_check_refuses_data_template_outside(self):
        d = self.copy("dt")
        self.decoy("dt-decoy", d)
        self.set_templates(d, "../dt-decoy/" + DEFAULT_DATA_PATH, DEFAULT_VIDEO_PATH)
        self.check_refused(d, "outside the output directory")

    def test_check_refuses_link_out(self):
        d = self.copy("ln")
        dec = self.decoy("ln-decoy", d)
        for f in d.glob("videos/*/chunk-*/file-*.mp4"):
            f.unlink()
            f.symlink_to(dec / f.relative_to(d))
        self.check_refused(d, "links")

    def test_control_check_passes_with_default_templates(self):
        d = self.copy("ctl")
        with NetGuard() as net:
            msg = lr.verify(d, "local/cam", self.episodes, [CAM])
        self.assertIn("2 episodes, 10 frames", msg)
        self.assertEqual(net.calls, [])

    def test_fresh_process_tmpdir_in_source_and_quoted_out(self):
        """New Python process, real environment, TMPDIR inside the dataset: neither --dry-run nor a
        real run creates, removes or touches anything there; the printed resume line parses back
        to the output path (which has a space and a quote)."""
        src = self.copy("fresh")
        (src / "x").mkdir()
        out = self.base / "out dir" / "it's-recovered"
        out.parent.mkdir()  # the output's parent must exist
        env = fresh_env(src / "x")
        for args in (["--dry-run"], ["--out", str(out), "--repo-id", "local/cam"]):
            age(src)
            before = stat_snapshot(src)
            cp = subprocess.run([sys.executable, "-B", str(HERE / "lerobot_recover.py"), str(src), *args],
                                capture_output=True, text=True, env=env, timeout=600)
            self.assertEqual(cp.returncode, 0, cp.stdout[-800:] + cp.stderr[-1500:])
            self.assertEqual(stat_snapshot(src), before, f"{args}: the dataset tree changed")
            if args == ["--dry-run"]:
                dflt = src.with_name(src.name + "-recovered")
                self.assertFalse(dflt.exists() or dflt.with_name(dflt.name + lr.SCRATCH_SUFFIX).exists(),
                                 "--dry-run left an output or scratch directory")
        self.assertFalse(out.with_name(out.name + lr.SCRATCH_SUFFIX).exists())
        self.assertEqual(sorted(x.name for x in out.parent.iterdir()), [out.name])
        line = [ln for ln in cp.stdout.splitlines() if ln.startswith("to continue recording: ")][-1]
        toks = shlex.split(line.split(": ", 1)[1])
        self.assertIn(f"--dataset.root={out}", toks)
        self.assertIn("--dataset.push_to_hub=false", toks)
        self.assertIn("check: 2 episodes, 10 frames", cp.stdout)

    def test_control_torch_cache_write_is_visible(self):
        """Control: with the same environment, torch's own cache-dir setup (what importing and
        using LeRobot triggers) creates torchinductor_<user> in $TMPDIR, and the snapshot sees it."""
        src = self.copy("torchctl")
        (src / "x").mkdir()
        age(src)
        before = stat_snapshot(src)
        subprocess.run([sys.executable, "-B", "-c",
                        "from torch._inductor.runtime.cache_dir_utils import cache_dir; cache_dir()"],
                       env=fresh_env(src / "x"), check=True, timeout=300)
        self.assertNotEqual(stat_snapshot(src), before)
        self.assertTrue(any(c.name.startswith("torchinductor_") for c in (src / "x").iterdir()))


@unittest.skipIf(DEP_ERR is not None, f"needs lerobot + PyAV: {DEP_ERR}")
class StagedEncoderBoundary(unittest.TestCase):
    """What reaches LeRobot's encode_video_frames for staged frames: a recorder wraps the real
    encoder.  info.json codec options never reach it; the checked fields do, and the encode works."""

    VK = "observation.images.cam"

    def setUp(self):
        import PIL.Image

        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "ds"
        ep = self.root / "images" / self.VK / "episode-000000"
        ep.mkdir(parents=True)
        for i in range(4):
            PIL.Image.fromarray(np.full((48, 64, 3), 40 * i, np.uint8)).save(ep / f"frame-{i:06d}.png")
        self.side = self.base / "side-file.dat"

    def tearDown(self):
        self.tmp.cleanup()

    def recover(self, vinfo):
        import lerobot.datasets.video_utils as vu

        feat = {"dtype": "video", "shape": [48, 64, 3], "names": ["height", "width", "channels"]}
        if vinfo is not None:
            feat["info"] = vinfo
        r = lr.Recovery(self.root, self.base / "out", "local/t")
        self.addCleanup(r.close)
        r.fps = 30
        r.features = {self.VK: dict(feat)}
        r.info = {"chunks_size": 1000, "features": {self.VK: dict(feat)}}
        r.video_keys = [self.VK]
        names, why = r.staged_frames(self.VK, 0, 4)
        self.assertIsNone(why)
        r.staged = {(self.VK, 0): names}
        seen = []
        real = vu.encode_video_frames

        def spy(*a, **k):
            enc = k["video_encoder"]
            seen.append((enc.vcodec, enc.g, enc.crf, dict(enc.extra_options), enc.get_codec_options()))
            return real(*a, **k)

        work = self.base / "work"
        work.mkdir()
        with mock.patch.object(vu, "encode_video_frames", spy):
            r.encode_staged(work)
        return r, seen

    def test_codec_options_from_info_not_passed(self):
        vinfo = {"video.codec": "av1", "video.pix_fmt": "yuv420p", "video.g": 2, "video.crf": 30,
                 "video.extra_options": {"svtav1-params": f"stat-file={self.side}", "x265-params": f"analysis-save={self.side}"},
                 "video.video_backend": "pyav"}
        r, seen = self.recover(vinfo)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][3], {})
        self.assertNotIn(str(self.side), repr(seen[0][4]))
        self.assertNotIn("x265-params", seen[0][4])
        self.assertFalse(self.side.exists())
        self.assertIn("not used from info.json: video.extra_options", r.notes[-1])

    def test_control_checked_fields_reach_encoder_and_encode(self):
        vinfo = {"video.codec": "av1", "video.pix_fmt": "yuv420p", "video.g": 4, "video.crf": 28, "video.preset": 12}
        r, seen = self.recover(vinfo)
        self.assertEqual(seen[0][:4], ("libsvtav1", 4, 28, {}))
        self.assertEqual(seen[0][4].get("crf"), 28)
        out = r.video_src[r.staged_files[self.VK][0]]
        self.assertEqual(len(r.video_pts[r.staged_files[self.VK][0]]), 4)
        self.assertTrue(out.is_file())

    def test_control_defaults_without_info(self):
        r, seen = self.recover(None)
        self.assertEqual(seen[0][0], "libsvtav1")
        self.assertIn("LeRobot defaults", r.notes[-1])


@unittest.skipIf(DEP_ERR is not None, f"needs lerobot + PyAV: {DEP_ERR}")
class VideoCopyChoice(unittest.TestCase):
    """--video-copy: the named file is used only if exactly one named file matches."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()
        self.real = self.base / "real.mp4"
        with av.open(str(self.real), mode="w") as c:
            st = c.add_stream("mpeg4", rate=10)
            st.width, st.height, st.pix_fmt = 64, 48, "yuv420p"
            for i in range(10):
                fr = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 20, np.uint8), format="rgb24")
                for p in st.encode(fr):
                    c.mux(p)
            for p in st.encode():
                c.mux(p)

    def tearDown(self):
        self.tmp.cleanup()

    def test_two_matching_copies_refused(self):
        a, b = self.base / "tmpa.mp4", self.base / "tmpb.mp4"
        shutil.copyfile(self.real, a)
        shutil.copyfile(self.real, b)
        with self.assertRaises(SystemExit) as cm:
            lr.find_complete_copy(self.real, 5, [a, b])
        self.assertIn("Name only the temporary file", str(cm.exception.code))

    def test_control_one_matching_copy_used(self):
        a = self.base / "tmpa.mp4"
        shutil.copyfile(self.real, a)
        got = lr.find_complete_copy(self.real, 5, [a])
        self.assertEqual((got[0], len(got[1])), (a, 10))


if __name__ == "__main__":
    unittest.main()
