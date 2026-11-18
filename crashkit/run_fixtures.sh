#!/usr/bin/env bash
# Crash-fixture matrix for lerobot_recover.  Usage: run_fixtures.sh PYTHON REPO_DIR OUT_DIR [fixture names...]
# Each fixture: real lerobot-record on the mock arm, killed with SIGKILL at a phase,
# then check.py (plain load/resume, recover, read every frame, resume 2 episodes).
# OUT_DIR must not exist: the runner creates it (mode 700) and writes only inside it.
set -u
[ $# -ge 3 ] || { echo "usage: run_fixtures.sh PYTHON REPO_DIR OUT_DIR [fixture names...]" >&2; exit 2; }
PY=$1; SRC=$2; OUT=$3; shift 3
K=$SRC/crashkit; R=${RECOVER:-$SRC/lerobot_recover.py}
mkdir -p -- "$(dirname -- "$OUT")" && mkdir -m 700 -- "$OUT" || { echo "OUT_DIR $OUT must be a new directory; nothing written" >&2; exit 2; }
OUT=$(cd -- "$OUT" && pwd -P)
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_LEROBOT_HOME=$OUT/.hf HF_HOME=$OUT/.hf
ARGS="--robot.type=crash_mock --robot.id=m --teleop.type=crash_mock_teleop --teleop.id=t --dataset.repo_id=local/crash --dataset.single_task=pick_the_cube --dataset.fps=30 --dataset.episode_time_s=1 --dataset.reset_time_s=0 --dataset.num_episodes=12 --dataset.push_to_hub=false --dataset.no_stamp=true --play_sounds=false --display_data=false"
export PY K R OUT ARGS

one() {
  name=$1; at=$2; ext=${3:-}
  d=$OUT/$name; mkdir -m 700 -- "$d" || { echo "$name: $d exists; skipped"; return; }
  # private temp dir per fixture: LeRobot's temporary joined videos land here, not in a shared /tmp
  mkdir -m 700 -- "$d/tmp"; export TMPDIR=$d/tmp
  if [ -z "$ext" ]; then
    CRASH_LOG=$d/log.jsonl CRASH_AT=$at timeout 600 $PY -u $K/record_crash.py $ARGS --dataset.root=$d/ds > $d/record.txt 2>&1
    rc=$?
  else
    # external kill -9: wait until $at episodes are saved, then sleep $ext seconds, then kill
    CRASH_LOG=$d/log.jsonl CRASH_AT= $PY -u $K/record_crash.py $ARGS --dataset.root=$d/ds > $d/record.txt 2>&1 &
    pid=$!
    for _ in $(seq 1 6000); do
      n=$(grep -c '"saved"' $d/log.jsonl 2>/dev/null || true)
      [ "${n:-0}" -ge "$at" ] && break
      kill -0 $pid 2>/dev/null || break
      sleep 0.05
    done
    sleep $ext
    kill -9 $pid 2>/dev/null; wait $pid; rc=$?
    echo "{\"killed\": \"external kill -9 after $at saved + ${ext}s\"}" >> $d/log.jsonl
  fi
  echo "$rc" > $d/record_rc.txt
  rargs=""
  # info.json cut mid-write: features must come from another dataset recorded with the same setup
  [ "$name" = info7 ] && rargs="--info-from $OUT/ref/ds/meta/info.json"
  # video cut off mid-move: opt in to LeRobot's complete temporary copy, named as a file. This fixture's
  # private temp dir belongs to this one recording, so it must hold exactly one temporary mp4.
  if [ "$name" = move5 ]; then
    vc=$(find "$d/tmp" -maxdepth 1 -type f -name 'tmp*.mp4')
    nvc=$(printf '%s' "$vc" | grep -c .)
    if [ "$nvc" != 1 ]; then
      echo "move5: FAIL: expected exactly one temporary mp4 in $d/tmp, found $nvc${vc:+: $vc}; recovery not run" >&2
      echo '{"name": "move5", "result": "FAIL", "error": "expected exactly one temporary mp4"}' > $d/result.json
      echo "$name" >> $OUT/runner-failed.txt
      return 1
    fi
    rargs="--video-copy $vc"
  fi
  timeout 1500 $PY -u $K/check.py --name "$name" --crashed $d/ds --log $d/log.jsonl --work $d/chk \
      --recover $R --record $K/record_crash.py --record-args "$ARGS" --recover-args "$rargs" 2> $d/check.err | grep '^{' > $d/result.json
  echo "$name record_rc=$rc $(head -c 300 $d/result.json)"
}
export -f one

FIX=$(cat <<'EOF'
ref -
mid3 frame:3:15
mid11 frame:11:15
afterdata4 after_data:4
afterdata10 after_data:10
move5 in_move:5
beforemeta6 before_meta:6
beforemeta9 before_meta:9
info7 in_info:7
aftersave2 after_save:2
aftersave9 after_save:9
ext3 3 0.37
ext7 7 0.81
ext10 10 0.55
EOF
)
if [ $# -gt 0 ]; then FIX=$(echo "$FIX" | grep -E "^($(echo "$@" | tr ' ' '|')) "); fi
echo "$FIX" | while read -r name at; do
  case $name in
    ext*) set -- $at; echo "$name $1 $2" ;;
    *) [ "$at" = "-" ] && at=""; echo "$name ${at:-NONE}" ;;
  esac
done > $OUT/plan.txt
# columns: name, phase-or-saved-count, [external sleep]
# ref first (info7 borrows its info.json), then the rest in parallel
grep '^ref ' $OUT/plan.txt | tr '\n' '\0' | xargs -0 -I{} bash -c 'set -- {}; one "$1" ""'
grep -v '^ref ' $OUT/plan.txt | tr '\n' '\0' | xargs -0 -P ${PAR:-4} -I{} bash -c 'set -- {}; at=$2; [ "$at" = NONE ] && at=""; one "$1" "$at" "${3:-}"'

# tmpl11: mid11's crashed dataset with info.json path templates pointing outside it, at a decoy copy of
# its own files (absolute paths). The recovered dataset must name LeRobot's default templates, and
# recovery, the check and the resume must leave the decoy and the crashed dataset unchanged.
if grep -q '^mid11 ' $OUT/plan.txt && [ -d $OUT/mid11/ds ]; then
  d=$OUT/tmpl11
  mkdir -m 700 -- "$d" && mkdir -m 700 -- "$d/tmp" && export TMPDIR=$d/tmp
  cp -a $OUT/mid11/ds $d/ds && cp $OUT/mid11/log.jsonl $d/log.jsonl && mkdir $d/decoy && cp -a $d/ds/data $d/ds/videos $d/decoy/
  $PY -c '
import json, sys
p, dec = sys.argv[1], sys.argv[2]
i = json.load(open(p))
i["data_path"] = dec + "/data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
i["video_path"] = dec + "/videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
open(p, "w").write(json.dumps(i, indent=4))' $d/ds/meta/info.json $d/decoy
  state() { (cd -- "$1" && find . -printf '%p %y %s %T@\n' | LC_ALL=C sort | sha256sum | cut -c1-16); }
  b_dec=$(state $d/decoy); b_ds=$(state $d/ds)
  timeout 1500 $PY -u $K/check.py --name tmpl11 --crashed $d/ds --log $d/log.jsonl --work $d/chk \
      --recover $R --record $K/record_crash.py --record-args "$ARGS" --recover-args "" 2> $d/check.err | grep '^{' > $d/result.json
  $PY -c '
import json, sys
d, same_dec, same_ds = sys.argv[1], sys.argv[2] == sys.argv[3], sys.argv[4] == sys.argv[5]
try:
    i = json.load(open(d + "/chk/recovered/meta/info.json"))
    t = [i["data_path"], i["video_path"]]
except Exception as e:
    t = ["unreadable: %s" % e]
default = ["data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
           "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"]
print(json.dumps({"name": "tmpl11-layout", "recovered_templates": t, "default_templates": t == default,
                  "decoy_unchanged": same_dec, "crashed_unchanged": same_ds,
                  "result": "PASS" if (t == default and same_dec and same_ds) else "FAIL"}))' \
      $d $b_dec "$(state $d/decoy)" $b_ds "$(state $d/ds)" > $d/layout.json
  echo "tmpl11 $(head -c 300 $d/result.json)"
  echo "tmpl11-layout $(cat $d/layout.json)"
fi
if [ -s $OUT/runner-failed.txt ]; then
  echo "FAIL: the runner stopped these fixtures before recovery: $(tr '\n' ' ' < $OUT/runner-failed.txt)" >&2
  exit 1
fi
