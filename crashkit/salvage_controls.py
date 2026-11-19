"""Controls for the staged-frame salvage (lerobot_recover 0.4.0).  Prints one JSON line per control.

    python -u salvage_controls.py --ds BATCH3_REF/ds --work NEW_DIR --recover lerobot_recover.py [--old-recover OLD.py]

--ds is a dataset left by a batch-encoding session (3 finished episodes, staged PNG frames, no video).
Each control copies it, changes one thing, recovers into a new directory and checks how many episodes
the tool keeps (and that the result passes the tool's own load check):

  old         the previous release (--old-recover): expected to keep 0 ("nothing to write")
  nostaged    --no-staged-frames: keeps 0
  dry         --dry-run: says it would keep 3, writes no output, leaves the dataset unchanged
  missing1    one frame of episode 1 removed: keeps 1 (episode 0); 1 and 2 dropped
  extra1      one extra frame file in episode 1: keeps 1
  trunc2      one frame of episode 2 cut to half its bytes: keeps 2
  size1       one frame of episode 1 replaced by a PNG of another size: keeps 1
  link0       one frame of episode 0 replaced by a link to a copy of itself: keeps 0
  plink0      the camera directory images/<cam> replaced by a link to a copy of itself inside the
              dataset: no staged directory is reached through it, keeps 0
  codecopt    info.json gives the camera encoder settings plus codec options naming a side file
              (video.extra_options): keeps 3, the options are not used (the output says so) and
              the side file does not exist afterwards
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def tree(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        h.update(str(p.relative_to(root)).encode())
        if p.is_symlink():
            h.update(b"L" + os.readlink(p).encode())
        elif p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def run(script: Path, ds: Path, out: Path, *extra: str) -> tuple[int, str]:
    cp = subprocess.run([sys.executable, "-u", str(script), str(ds), "--out", str(out), "--repo-id", "local/crash", *extra],
                        capture_output=True, text=True, timeout=1200)
    return cp.returncode, cp.stdout + "\n--- stderr\n" + cp.stderr


def kept(text: str) -> int | None:
    m = re.search(r"^kept (\d+) episodes", text, re.M)
    if m:
        return int(m.group(1))
    return 0 if "nothing to write" in text else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--recover", type=Path, required=True)
    ap.add_argument("--old-recover", type=Path)
    a = ap.parse_args()
    a.work.mkdir(mode=0o700)  # must be new
    cams = sorted(p.name for p in (a.ds / "images").iterdir())
    cam = cams[0]
    cam_key = cam  # images/<video key>/

    def frame(c, e, i):
        return Path("images") / c / f"episode-{e:06d}" / f"frame-{i:06d}.png"

    def mut_missing(d):
        (d / frame(cam, 1, 17)).unlink()

    def mut_extra(d):
        shutil.copyfile(d / frame(cam, 1, 29), d / frame(cam, 1, 30))

    def mut_trunc(d):
        p = d / frame(cam, 2, 5)
        b = p.read_bytes()
        p.write_bytes(b[: len(b) // 2])

    def mut_size(d):
        import PIL.Image

        p = d / frame(cam, 1, 3)
        with PIL.Image.open(p) as im:
            im.convert("RGB").resize((im.width // 2, im.height // 2)).save(p)

    def mut_link(d):
        p = d / frame(cam, 0, 0)
        keep = d.parent / "outside-frame.png"
        shutil.copyfile(p, keep)
        p.unlink()
        p.symlink_to(keep)

    def mut_plink(d):
        c = d / "images" / cam
        inner = d / "images-copy"
        shutil.copytree(c, inner / cam)
        shutil.rmtree(c)
        c.symlink_to(inner / cam)

    side = a.work / "codecopt" / "side-file.dat"

    def mut_codecopt(d):
        p = d / "meta" / "info.json"
        info = json.loads(p.read_text())
        ft = info["features"][cam_key]
        h, w = (ft["shape"][1], ft["shape"][2]) if ft.get("names", [None])[0] == "channels" else (ft["shape"][0], ft["shape"][1])
        ft["info"] = {"video.height": h, "video.width": w, "video.codec": "av1", "video.pix_fmt": "yuv420p",
                      "video.is_depth_map": False, "video.fps": info["fps"], "video.channels": 3, "has_audio": False,
                      "video.g": 2, "video.crf": 30, "video.preset": 12, "video.fast_decode": 0,
                      "video.video_backend": "pyav",
                      "video.extra_options": {"x265-params": f"analysis-save={side}", "passlogfile": str(side)}}
        p.write_text(json.dumps(info, indent=4))

    controls = [
        ("old", None, (), 0),
        ("nostaged", None, ("--no-staged-frames",), 0),
        ("dry", None, ("--dry-run",), None),
        ("missing1", mut_missing, (), 1),
        ("extra1", mut_extra, (), 1),
        ("trunc2", mut_trunc, (), 2),
        ("size1", mut_size, (), 1),
        ("link0", mut_link, (), 0),
        ("plink0", mut_plink, (), 0),
        ("codecopt", mut_codecopt, (), 3),
    ]
    for name, mut, extra, want in controls:
        res = {"control": name, "camera": cam}
        try:
            w = a.work / name
            w.mkdir()
            d = w / "ds"
            shutil.copytree(a.ds, d, symlinks=True)
            if mut:
                mut(d)
            before = tree(d)
            script = a.old_recover if name == "old" else a.recover
            if script is None:
                res["result"] = "NOT RUN"
                print(json.dumps(res), flush=True)
                continue
            out = w / "out"
            rc, text = run(script, d, out, *extra)
            (w / "recover.txt").write_text(text)
            res["rc"] = rc
            res["dataset_unchanged"] = tree(d) == before
            if name == "dry":
                m = re.search(r"^estimate before the metadata replay and check: would keep .*$", text, re.M)
                res["said"] = m.group(0) if m else None
                ok = (rc == 0 and m is not None and m.group(0).startswith("estimate before the metadata replay and check: would keep 3 episodes (3 encoded from staged frames)")
                      and not out.exists() and not Path(str(out) + ".recover-tmp").exists())
            else:
                k = kept(text)
                res["kept"] = k
                chk = re.search(r"^check: (\d+) episodes", text, re.M)
                res["check"] = chk.group(0) if chk else None
                if want == 0:
                    ok = rc != 0 and k == 0
                else:
                    ok = rc == 0 and k == want and chk is not None and int(chk.group(1)) == want
                if name == "codecopt":
                    res["side_file_exists"] = side.exists()
                    res["noted"] = "not used from info.json: video.extra_options" in text
                    ok = ok and not side.exists() and res["noted"]
                drops = [ln for ln in text.splitlines() if ln.startswith(("dropped ", "note: episode"))]
                res["why"] = drops[:3]
            ok = ok and res["dataset_unchanged"]
            res["result"] = "PASS" if ok else "FAIL"
        except Exception as e:  # noqa: BLE001
            res["result"] = "ERROR"
            res["error"] = f"{type(e).__name__}: {e}"[:300]
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
