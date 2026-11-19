"""run_close.sh: check one encoder-close fixture against what it must show, and print its results row.

    python close_expect.py FIXTURE_DIR NAME RECORD_RC CHECK_RC
    python close_expect.py --aggregate OUT_DIR

Prints one JSON line (the check.py result with "record_rc" first) when result.json holds exactly one
JSON object for NAME. Exits 0 only if the fixture ran as expected; otherwise it lists every problem on
stderr and exits 1. Expected, per fixture (c1/c2/s1/s2 = 1/2 cameras, default/streaming encoding):
  - lerobot-record exit 133 (SIGTRAP), or 1 for c2 (a worker dies, BrokenProcessPool);
  - at least one trap line in log.jsonl, each with "signal": "SIGTRAP" for episode E, none with
    "fixture_error" (core dumps could not be turned off, so no signal was sent);
  - check.py exit 0 and result PASS, except c2close0, s1close0 and s2close0, where no episode is
    complete: result FAIL, recovery exit 1 with "no complete episode".
With --aggregate, exits 0 only if OUT_DIR/plan.txt is the 8-fixture plan and OUT_DIR/results.jsonl
holds exactly 8 lines, in plan order, each a JSON object for its fixture and equal to that fixture's
row.json; otherwise it lists every problem on stderr and exits 1.
Standard library only.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

WANT_RC = {"c1": 133, "c2": 1, "s1": 133, "s2": 133}
NO_COMPLETE = {"c2close0", "s1close0", "s2close0"}
PLAN = ["c1close0 encoder_close:0 c1", "c1close6 encoder_close:6 c1", "c2close0 encoder_close:0 c2",
        "c2close6 encoder_close:6 c2", "s1close0 encoder_close:0 s1", "s1close6 encoder_close:6 s1",
        "s2close0 encoder_close:0 s2", "s2close6 encoder_close:6 s2"]
NAME = re.compile(r"^(c1|c2|s1|s2)close([0-9]+)$")


def expect(d: Path, name: str, record_rc: str, check_rc: str) -> tuple[dict | None, list[str]]:
    bad: list[str] = []
    m = NAME.match(name)
    if not m:
        return None, [f"unknown fixture name {name!r}"]
    cfg, ep = m.group(1), int(m.group(2))
    try:
        rrc = int(record_rc)
    except ValueError:
        rrc = None
    if rrc != WANT_RC[cfg]:
        bad.append(f"lerobot-record exit {record_rc}, expected {WANT_RC[cfg]}")
    if check_rc != "0":
        bad.append(f"check.py exit {check_rc}, expected 0")

    traps = []
    try:
        for line in (d / "log.jsonl").read_text().splitlines():
            if '"fixture_error"' in line or '"killed"' in line:
                rec = json.loads(line)
                if "fixture_error" in rec:
                    bad.append(f"fixture_error in log: {rec['fixture_error']}")
                elif "killed" in rec:
                    traps.append(rec)
    except (OSError, ValueError) as e:
        bad.append(f"log.jsonl unreadable: {e}")
    if not traps:
        bad.append("no trap line in log.jsonl")
    for t in traps:
        if t.get("signal") != "SIGTRAP" or t.get("phase") != "encoder_close" or t.get("ep") != ep:
            bad.append(f"unexpected trap line {t}")

    row = None
    try:
        lines = (d / "result.json").read_text().splitlines()
    except OSError as e:
        lines = []
        bad.append(f"result.json unreadable: {e}")
    if len(lines) != 1:
        bad.append(f"result.json has {len(lines)} lines, expected 1")
    else:
        try:
            res = json.loads(lines[0])
            if not isinstance(res, dict):
                raise ValueError("not a JSON object")
        except ValueError as e:
            bad.append(f"result.json malformed: {e}")
        else:
            if res.get("name") != name:
                bad.append(f"result.json is for {res.get('name')!r}, expected {name!r}")
            else:
                row = {"record_rc": rrc, **res}
                if name in NO_COMPLETE:
                    if not (res.get("result") == "FAIL" and res.get("recover_rc") == 1
                            and "no complete episode" in str(res.get("recover_err", ""))):
                        bad.append(f"expected the no-complete-episode refusal, got result {res.get('result')}, "
                                   f"recover_rc {res.get('recover_rc')}")
                elif res.get("result") != "PASS":
                    bad.append(f"result {res.get('result')}, expected PASS")
    return row, bad


def aggregate(out: Path) -> list[str]:
    bad: list[str] = []
    try:
        plan = (out / "plan.txt").read_text().split("\n")
    except (OSError, UnicodeDecodeError) as e:
        return [f"plan.txt unreadable: {e}"]
    if plan != PLAN + [""]:
        bad.append("plan.txt is not the 8-fixture plan")
    names = [p.split(" ")[0] for p in PLAN]
    try:
        data = (out / "results.jsonl").read_bytes()
    except OSError as e:
        return bad + [f"results.jsonl unreadable: {e}"]
    if not data.endswith(b"\n"):
        bad.append("results.jsonl does not end with a complete line")
    lines = data.split(b"\n")[:-1] if data.endswith(b"\n") else data.split(b"\n")
    if len(lines) != len(names):
        bad.append(f"results.jsonl has {len(lines)} lines, expected {len(names)}")
    for i, name in enumerate(names):
        if i >= len(lines):
            break
        try:
            rec = json.loads(lines[i])
            if not isinstance(rec, dict):
                raise ValueError("not a JSON object")
        except ValueError as e:
            bad.append(f"results.jsonl line {i + 1} malformed: {e}")
            continue
        if rec.get("name") != name:
            bad.append(f"results.jsonl line {i + 1} is {rec.get('name')!r}, expected {name!r}")
            continue
        try:
            row = (out / name / "row.json").read_bytes()
        except OSError as e:
            bad.append(f"{name}/row.json unreadable: {e}")
            continue
        if row != lines[i] + b"\n":
            bad.append(f"results.jsonl line {i + 1} differs from {name}/row.json")
    return bad


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--aggregate":
        bad = aggregate(Path(sys.argv[2]))
        for b in bad:
            print(f"aggregate: {b}", file=sys.stderr)
        return 1 if bad else 0
    if len(sys.argv) != 5:
        print("\n".join(__doc__.strip().splitlines()[2:4]), file=sys.stderr)
        return 2
    row, bad = expect(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])
    if row is not None:
        print(json.dumps(row), flush=True)
    for b in bad:
        print(f"{sys.argv[2]}: {b}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
