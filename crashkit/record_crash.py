"""Run the real `lerobot-record` on the mock arm, log ground truth, and optionally SIGKILL it.

    CRASH_LOG=/path/log.jsonl CRASH_AT=<phase>:<episode>[:<frame>] python record_crash.py <lerobot-record args>

Phases (the process kills itself with SIGKILL at that exact point, so the files on
disk are what a hard crash at that instant leaves; page-cache loss on power cut
is NOT simulated):
  frame:E:F      inside add_frame, when episode E reaches frame F (mid-episode)
  after_data:E   save_episode of E: data row group written, video not yet
  in_move:E      save_episode of E: while the concatenated video is being moved
                 into place, after half its bytes (a move across filesystems)
  before_meta:E  save_episode of E: video appended, episode metadata not yet
  in_info:E      save_episode of E: while info.json is written, after half its bytes
  after_save:E   right after save_episode of E returns (between episodes)
  encoder_close:E  save_episode of E: SIGTRAP (not SIGKILL) at the first video encoder close of
                 E, an approximation on Linux of the macOS libsvtav1 trap of lerobot#5308.  Two hook
                 points: default encoding, right after LeRobot's encode_video_frames returns (with 2
                 cameras that is inside a ProcessPoolExecutor worker, which needs the 'fork' start
                 method to inherit these patches); streaming encoding, right after
                 _CameraEncoderThread.run returns, i.e. after the thread has put its result on its
                 queue.  The choice comes from reading PyAV 15.1.0 and LeRobot source (the codec
                 context, where the report's trap fires, is freed when the stream object is
                 released); it is not a native trap.  The log line is written and flushed before the
                 signal; core dumps are turned off first, and if that fails no signal is sent
                 (selftrap.py, fixture_error line, exit 86).
Empty CRASH_AT: no kill (reference and resume runs).

The log has one JSON line per recorded frame {"ep","fi","n","h":{key: sha256}} and
one {"saved": E} line per finished save_episode.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mockdev  # noqa: E402  (registers crash_mock / crash_mock_teleop)
import numpy as np  # noqa: E402
from lerobot.datasets import dataset_metadata as dm  # noqa: E402
from lerobot.datasets import dataset_writer as dw  # noqa: E402
from lerobot.datasets import video_utils as vu  # noqa: E402
import selftrap  # noqa: E402

LOG = open(os.environ["CRASH_LOG"], "a", buffering=1)
SPEC = os.environ.get("CRASH_AT", "").split(":") if os.environ.get("CRASH_AT") else []
PHASE = SPEC[0] if SPEC else None
EP = int(SPEC[1]) if len(SPEC) > 1 else None
FR = int(SPEC[2]) if len(SPEC) > 2 else None
STATE = {"saving": None}


def die(where: str) -> None:
    LOG.write(json.dumps({"killed": where, "phase": PHASE, "ep": EP}) + "\n")
    LOG.flush()
    os.fsync(LOG.fileno())
    os.kill(os.getpid(), signal.SIGKILL)


def sha(v) -> str:
    a = np.asarray(v)
    if a.dtype == np.float64:
        a = a.astype(np.float32)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def trap(where: str) -> None:
    """encoder_close: SIGTRAP to this process (exit 133 on Linux), only with core dumps off."""
    selftrap.trap(LOG, {"killed": where, "phase": PHASE, "ep": EP, "pid": os.getpid()})


_add_frame = dw.DatasetWriter.add_frame


def add_frame(self, frame):
    ep = self.episode_buffer["episode_index"]
    fi = self.episode_buffer["size"]
    if PHASE == "frame" and ep == EP and fi == FR:
        die(f"frame {ep}:{fi}")
    _add_frame(self, frame)
    h = {k: sha(v) for k, v in frame.items() if k != "task" and np.asarray(v).ndim < 3}
    LOG.write(json.dumps({"ep": int(ep), "fi": int(fi), "n": mockdev.LAST_N["n"], "h": h}) + "\n")


_save_episode = dw.DatasetWriter.save_episode


def save_episode(self, *a, **k):
    ep = self.episode_buffer["episode_index"]
    STATE["saving"] = ep
    _save_episode(self, *a, **k)
    STATE["saving"] = None
    LOG.write(json.dumps({"saved": int(ep)}) + "\n")
    if PHASE == "after_save" and ep == EP:
        die(f"after_save {ep}")


_save_data = dw.DatasetWriter._save_episode_data


def save_data(self, buf):
    out = _save_data(self, buf)
    if PHASE == "after_data" and STATE["saving"] == EP:
        die(f"after_data {EP}")
    return out


_meta_save = dm.LeRobotDatasetMetadata.save_episode


def meta_save(self, episode_index, *a, **k):
    if PHASE == "before_meta" and episode_index == EP:
        die(f"before_meta {EP}")
    return _meta_save(self, episode_index, *a, **k)


class _ShutilShim:
    """video_utils' shutil, with move() copying half the bytes then dying for in_move."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def move(self, src, dst, *a, **k):
        if PHASE == "in_move" and STATE["saving"] == EP and str(dst).endswith(".mp4"):
            data = Path(src).read_bytes()
            with open(dst, "wb") as f:  # a cross-filesystem move copies in place, then unlinks src
                f.write(data[: len(data) // 2])
                f.flush()
                os.fsync(f.fileno())
            die(f"in_move {EP}")
        return self._real.move(src, dst, *a, **k)


_write_json = dm.write_info.__globals__["write_json"]


def write_info(info, local_dir):
    if PHASE == "in_info" and STATE["saving"] == EP:
        text = json.dumps(info.to_dict(), indent=4, ensure_ascii=False)
        p = Path(local_dir) / "meta/info.json"
        with open(p, "w") as f:
            f.write(text[: len(text) // 2])
            f.flush()
            os.fsync(f.fileno())
        die(f"in_info {EP}")
    return _orig_write_info(info, local_dir)


_encode_video_frames = dw.encode_video_frames


def encode_video_frames(imgs_dir, video_path, *a, **k):
    # non-streaming encode (in-process, or in the ProcessPool worker forked during save_episode)
    out = _encode_video_frames(imgs_dir, video_path, *a, **k)
    if PHASE == "encoder_close" and STATE["saving"] == EP:
        trap(f"encoder_close {EP} {Path(video_path).name}")
    return out


_thread_run = vu._CameraEncoderThread.run


def thread_run(self):
    # streaming: run() returns after putting its result on the queue (after a close, or after an encoder error)
    _thread_run(self)
    if PHASE == "encoder_close" and STATE["saving"] == EP:
        trap(f"encoder_close {EP} streaming {Path(self.video_path).name}")


_orig_write_info = dm.write_info
dw.encode_video_frames = encode_video_frames
vu._CameraEncoderThread.run = thread_run
dw.DatasetWriter.add_frame = add_frame
dw.DatasetWriter.save_episode = save_episode
dw.DatasetWriter._save_episode_data = save_data
dm.LeRobotDatasetMetadata.save_episode = meta_save
dm.write_info = write_info
vu.shutil = _ShutilShim(vu.shutil)

if __name__ == "__main__":
    from lerobot.scripts import lerobot_record

    sys.argv = ["lerobot-record", *sys.argv[1:]]
    lerobot_record.main()
