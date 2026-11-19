"""Acceptance check for one crash fixture.  Prints one JSON line.

    python -u check.py --crashed DIR --log LOG --work DIR --recover PATH/lerobot_recover.py --record PATH/record_crash.py

1. baseline: does the crashed dataset load / resume with plain LeRobot? (expect: no)
2. recover into work/recovered
   (--work must not exist and must be outside --crashed; check.py creates it and writes only there)
3. load the result in LeRobotDataset and read EVERY frame:
   - episodes kept = 0..K-1, every episode logged as saved is kept, at most one more
   - each kept episode has all its logged frames; state/action bytes equal the log
   - each camera frame equals, pixel for pixel, the same frame decoded from the
     crashed dataset's own mp4 (nothing re-encoded); and it is closer to the mock
     input of its own frame n than to n-1 / n+1 (alignment control)
   - a frame the crashed dataset holds only as a staged PNG (images/<cam>/episode-N/,
     lerobot-recover 0.4.0 encodes those) is compared with that PNG: mean abs diff
     per frame (png_mad_max) and max pixel diff; input_mad_max is the same mean abs
     diff against the mock input for every frame, the codec's level on any dataset
4. resume: run lerobot-record --resume=true on the result for 2 more episodes,
   reload, read every frame again, check the appended episodes against their log.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
np = mockdev = None  # imported in main(), after the path checks

REPO = "local/crash"


def new_work_dir(work: Path, crashed: Path) -> Path:
    """Create --work fresh (mode 700).  It must not exist and must not overlap the crashed dataset."""
    w, c = work.resolve(), crashed.resolve()
    if w == c or c in w.parents or w in c.parents:
        raise SystemExit(f"--work {w} overlaps --crashed {c}")
    w.mkdir(mode=0o700)  # FileExistsError if it already exists: nothing is cleared
    return w


def read_log(p: Path):
    frames, saved, killed = {}, set(), None
    if p.exists():
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if "saved" in d:
                saved.add(d["saved"])
            elif "killed" in d:
                killed = d["killed"]
            else:
                frames.setdefault(d["ep"], {})[d["fi"]] = d
    return frames, saved, killed


def try_plain(root: Path, scratch: Path) -> dict:
    """Plain LeRobot on a copy: load, then resume."""
    out = {}
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    for what in ("load", "resume"):
        c = scratch / f"plain-{what}"
        shutil.rmtree(c, ignore_errors=True)
        shutil.copytree(root, c)
        try:
            if what == "load":
                ds = LeRobotDataset(REPO, root=c)
                _ = ds[len(ds) - 1]
                out[what] = f"ok ({ds.num_episodes} episodes)"
            else:
                ds = LeRobotDataset.resume(REPO, root=c)
                out[what] = f"ok (resume opened at {ds.num_episodes} episodes)"
                ds.finalize()
        except BaseException as e:  # noqa: BLE001
            msg = str(e).strip().splitlines()[-1] if str(e).strip() else ""
            out[what] = f"{type(e).__name__}: {msg[:160]}"
        shutil.rmtree(c, ignore_errors=True)
    return out


def decode_at(path: Path, positions: list[int]) -> dict[int, np.ndarray]:
    import av

    want = set(positions)
    got = {}
    try:
        with av.open(str(path)) as c:
            for n, fr in enumerate(c.decode(video=0)):
                if n in want:
                    got[n] = fr.to_ndarray(format="rgb24")
                if n >= max(want):
                    break
    except Exception:  # a cut-off file: keep what decoded
        pass
    return got


def check_dataset(root: Path, frames_log: dict, crashed: Path | None, n_eps_expected: int | None) -> dict:
    """Read every frame; compare with log; compare pixels with crashed mp4s; alignment control."""
    import pyarrow.parquet as pq
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(REPO, root=root)
    meta = ds.meta
    res = {"episodes": ds.num_episodes, "frames": ds.num_frames, "bad": []}
    if n_eps_expected is not None and ds.num_episodes != n_eps_expected:
        res["bad"].append(f"episodes {ds.num_episodes} != expected {n_eps_expected}")
    cams = meta.video_keys
    state_key, action_key = "observation.state", "action"
    worst_pix = 0
    align_margin = []
    input_mad, png_mad, png_pix, png_vs_input = [], [], 0, 0
    eps = meta.episodes
    for e in range(ds.num_episodes):
        row = eps[e]
        n_ep = row["length"]
        log_e = frames_log.get(e, {})
        if len(log_e) != n_ep:
            res["bad"].append(f"ep {e}: {n_ep} frames in dataset, {len(log_e)} logged")
            continue
        # expected pixels from the crashed dataset's own video file at the same place
        ref = {}
        if crashed is not None:
            for vk in cams:
                vf = crashed / meta.video_path.format(
                    video_key=vk, chunk_index=row[f"videos/{vk}/chunk_index"], file_index=row[f"videos/{vk}/file_index"]
                )
                first = int(round(row[f"videos/{vk}/from_timestamp"] * meta.fps))
                ref[vk] = (decode_at(vf, [first + i for i in range(n_ep)]), first)
        for i in range(n_ep):
            item = ds[row["dataset_from_index"] + i]
            lg = log_e[i]
            if int(item["episode_index"]) != e or int(item["frame_index"]) != i:
                res["bad"].append(f"ep {e} frame {i}: reader says ep {int(item['episode_index'])} frame {int(item['frame_index'])}")
                break
            for key in (state_key, action_key):
                got = mockdev_sha(item[key].numpy())
                if got != lg["h"].get(key):
                    res["bad"].append(f"ep {e} frame {i}: {key} bytes differ from log")
                    break
            for ci, vk in enumerate(cams):
                img = (item[vk].numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
                png = crashed / "images" / vk / f"episode-{e:06d}" / f"frame-{i:06d}.png" if crashed is not None else None
                if crashed is not None and (first_i := ref[vk][1] + i) not in ref[vk][0] and png.is_file():
                    import PIL.Image

                    src = np.asarray(PIL.Image.open(png).convert("RGB"))
                    png_mad.append(float(np.abs(img.astype(int) - src.astype(int)).mean()))
                    png_pix = max(png_pix, int(np.abs(img.astype(int) - src.astype(int)).max()))
                    hh, ww = src.shape[:2]
                    png_vs_input = max(png_vs_input, int(np.abs(src.astype(int) - mockdev.image_of(lg["n"], ci, hh, ww).astype(int)).max()))
                elif crashed is not None and first_i not in ref[vk][0]:
                    res["not_in_crashed_file"] = res.get("not_in_crashed_file", 0) + 1
                elif crashed is not None:
                    dec, first = ref[vk]
                    d = int(np.abs(img.astype(int) - dec[first + i].astype(int)).max())
                    worst_pix = max(worst_pix, d)
                    if d:
                        res["bad"].append(f"ep {e} frame {i} {vk}: max pixel diff {d} vs crashed mp4")
                h, w = img.shape[:2]
                n = lg["n"]
                own = np.abs(img.astype(int) - mockdev.image_of(n, ci, h, w).astype(int)).mean()
                input_mad.append(float(own))
                nb = [np.abs(img.astype(int) - mockdev.image_of(m, ci, h, w).astype(int)).mean() for m in (n - 1, n + 1) if m >= 0]
                align_margin.append(min(nb) - own)
                if not own < min(nb):
                    res["bad"].append(f"ep {e} frame {i} {vk}: closer to a neighbour input than its own (own {own:.2f})")
        if len(res["bad"]) > 20:
            break
    res["max_pixel_diff_vs_crashed"] = worst_pix if crashed is not None else None
    res["align_margin_min"] = round(float(min(align_margin)), 2) if align_margin else None
    res["input_mad_max"] = round(max(input_mad), 4) if input_mad else None
    if png_mad:
        res["vs_png"] = {"frames": len(png_mad), "mad_max": round(max(png_mad), 4),
                         "mad_mean": round(sum(png_mad) / len(png_mad), 4), "max_pixel_diff": png_pix,
                         "png_vs_mock_input_max_diff": png_vs_input}
    return res


def mockdev_sha(a):
    import hashlib

    a = np.asarray(a)
    if a.dtype == np.float64:
        a = a.astype(np.float32)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--crashed", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--recover", type=Path, required=True)
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--record-args", default="")
    ap.add_argument("--recover-args", default="")
    ap.add_argument("--resume-args", default=None, help="record args for the resume (default: --record-args)")
    a = ap.parse_args()
    a.work = new_work_dir(a.work, a.crashed)
    global np, mockdev
    import mockdev
    import numpy as np

    out = {"name": a.name}
    try:
        frames, saved, killed = read_log(a.log)
        out["killed"] = killed
        out["saved"] = len(saved)
        out["logged_eps"] = len(frames)
        out["plain"] = try_plain(a.crashed, a.work)
        rec = a.work / "recovered"
        shutil.rmtree(rec, ignore_errors=True)
        cp = subprocess.run(
            [sys.executable, "-u", str(a.recover), str(a.crashed), "--out", str(rec), "--repo-id", REPO, *a.recover_args.split()],
            capture_output=True, text=True, timeout=1200,
        )
        (a.work / "recover.txt").write_text(cp.stdout + "\n--- stderr\n" + cp.stderr)
        out["recover_rc"] = cp.returncode
        if cp.returncode != 0:
            out["recover_err"] = (cp.stderr.strip().splitlines() or ["?"])[-1][:300]
            out["result"] = "FAIL"
            print(json.dumps(out), flush=True)
            return
        kept = check_dataset(rec, frames, a.crashed, None)
        out["kept"] = kept
        k = kept["episodes"]
        must = max(saved) + 1 if saved else 0
        if k < must:
            kept["bad"].append(f"kept {k} episodes but {must} were saved")
        if k > must + 1:
            kept["bad"].append(f"kept {k} episodes, more than saved+1 ({must + 1})")
        # resume 2 more episodes on the recovered dataset
        rlog = a.work / "resume-log.jsonl"
        rlog.unlink(missing_ok=True)
        env = dict(os.environ, CRASH_LOG=str(rlog), CRASH_AT="")
        rargs = a.record_args if a.resume_args is None else a.resume_args
        out["resume_args_differ"] = a.resume_args is not None
        args = rargs.split() + [f"--dataset.root={rec}", "--resume=true", "--dataset.num_episodes=2"]
        cp = subprocess.run([sys.executable, "-u", str(a.record), *args], capture_output=True, text=True, env=env, timeout=1200)
        (a.work / "resume.txt").write_text(cp.stdout + "\n--- stderr\n" + cp.stderr)
        out["resume_rc"] = cp.returncode
        rframes, rsaved, _ = read_log(rlog)
        merged = {e: v for e, v in frames.items() if e < k}
        merged.update(rframes)
        if cp.returncode != 0:  # the reread below would only report the same failure less clearly
            after = {"bad": [f"resume exited {cp.returncode}"],
                     "resume_error": (cp.stderr.strip().splitlines() or ["?"])[-1][:300]}
        else:
            after = check_dataset(rec, merged, None, k + 2)
        out["after_resume"] = after
        if sorted(rsaved) != [k, k + 1]:
            after["bad"].append(f"resume saved episodes {sorted(rsaved)}, expected {[k, k + 1]}")
        out["result"] = "PASS" if not kept["bad"] and not after["bad"] else "FAIL"
    except Exception as e:  # noqa: BLE001
        out["result"] = "ERROR"
        out["error"] = f"{type(e).__name__}: {e}"[:400]
        out["trace"] = traceback.format_exc()[-1500:]
    print(json.dumps(out, default=str), flush=True)


if __name__ == "__main__":
    main()
