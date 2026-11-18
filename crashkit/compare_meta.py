"""Control for the recompute path: recover an INTACT dataset with --recompute and compare
the regenerated episode rows with the ones LeRobot wrote.  Prints one JSON line."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def rows(root):
    out = {}
    for f in sorted(Path(root).glob("meta/episodes/chunk-*/file-*.parquet")):
        for r in pq.read_table(f).to_pylist():
            out[r["episode_index"]] = r
    return out


a, b = rows(sys.argv[1]), rows(sys.argv[2])
res = {"episodes": [len(a), len(b)], "equal": [], "differ": {}, "max_abs": {}}
keys = sorted(set().union(*[r.keys() for r in a.values()]))
for k in keys:
    if k.startswith("meta/episodes/"):
        continue
    worst = 0.0
    same = True
    for e in a:
        x, y = a[e].get(k), b.get(e, {}).get(k)
        if x == y:
            continue
        same = False
        try:
            worst = max(worst, float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))))
        except Exception:
            worst = float("inf")
    if same:
        res["equal"].append(k)
    else:
        res["differ"][k] = worst
print(json.dumps(res))
