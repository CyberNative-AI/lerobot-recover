#!/usr/bin/env bash
# Batch-encoding fixtures (lerobot#2404) for lerobot_recover 0.4.0's staged-frame salvage.
# Usage: run_salvage.sh PYTHON REPO_DIR OUT_DIR CONFIG     CONFIG: batch3 | cam2b3 | plain | plain2
# Same method as run_fixtures.sh: real lerobot-record on the mock arm, SIGKILL at a write phase or an
# outside kill -9, then check.py. With --dataset.video_encoding_batch_size=3, LeRobot 0.7.0 dies at the
# save of episode 2 (the first batch), so ref, mid4, aftersave4 and ext10 all end at that point; mid2 and
# aftersave1 are killed before the first batch. The resume runs WITHOUT batch encoding (the batch flag
# re-enters the same upstream bug); check.py records that the resume args differ.
# plain / plain2: the reference without batch encoding (1 / 2 cameras), for the codec's own level
# (input_mad_max: LeRobot's own encoding against the mock input).
set -u
[ $# -eq 4 ] || { echo "usage: run_salvage.sh PYTHON REPO_DIR OUT_DIR CONFIG" >&2; exit 2; }
PY=$1; SRC=$2; OUT=$3; CFG=$4
K=$SRC/crashkit; R=${RECOVER:-$SRC/lerobot_recover.py}
mkdir -p -- "$(dirname -- "$OUT")" && mkdir -m 700 -- "$OUT" || { echo "OUT_DIR $OUT must be new" >&2; exit 2; }
OUT=$(cd -- "$OUT" && pwd -P)
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_LEROBOT_HOME=$OUT/.hf HF_HOME=$OUT/.hf
BASE="--robot.type=crash_mock --robot.id=m --teleop.type=crash_mock_teleop --teleop.id=t --dataset.repo_id=local/crash --dataset.single_task=pick_the_cube --dataset.fps=30 --dataset.episode_time_s=1 --dataset.reset_time_s=0 --dataset.num_episodes=12 --dataset.push_to_hub=false --dataset.no_stamp=true --play_sounds=false --display_data=false"
case $CFG in
  batch3) CAM=""; B="--dataset.video_encoding_batch_size=3"
          FIX="ref -|mid4 frame:4:15|aftersave4 after_save:4|ext10 10 0.55|mid2 frame:2:15|aftersave1 after_save:1" ;;
  cam2b3) CAM="--robot.num_cameras=2"; B="--dataset.video_encoding_batch_size=3"
          FIX="ref -|mid2 frame:2:15|aftersave1 after_save:1|ext10 10 0.55" ;;
  plain)  CAM=""; B=""; FIX="ref -" ;;
  plain2) CAM="--robot.num_cameras=2"; B=""; FIX="ref -" ;;
  *) echo "unknown CONFIG $CFG" >&2; exit 2 ;;
esac
ARGS="$BASE $CAM $B"
RARGS="$BASE $CAM"
export PY K R OUT ARGS RARGS CFG

one() {
  name=$1; at=$2; ext=${3:-}
  d=$OUT/$name; mkdir -m 700 -- "$d" || return
  mkdir -m 700 -- "$d/tmp"; export TMPDIR=$d/tmp
  if [ -z "$ext" ]; then
    CRASH_LOG=$d/log.jsonl CRASH_AT=$at timeout 600 $PY -u $K/record_crash.py $ARGS --dataset.root=$d/ds > $d/record.txt 2>&1
    rc=$?
  else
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
  (cd $d/ds 2>/dev/null && { [ -d videos ] && find videos -name '*.mp4' | sort; [ -d images ] && find images -mindepth 2 -maxdepth 2 -type d | sort | while read -r e; do echo "$e $(ls "$e" | wc -l)"; done; }) > $d/leftovers.txt
  timeout 1500 $PY -u $K/check.py --name "$name" --crashed $d/ds --log $d/log.jsonl --work $d/chk \
      --recover $R --record $K/record_crash.py --record-args "$ARGS" --resume-args "$RARGS" 2> $d/check.err | grep '^{' > $d/result.json
  echo "$CFG $name record_rc=$rc $(head -c 600 $d/result.json)"
}
export -f one

echo "$FIX" | tr '|' '\n' > $OUT/plan.txt
one ref "" < /dev/null
grep -v '^ref ' $OUT/plan.txt | tr '\n' '\0' | xargs -0 -r -P ${PAR:-3} -I{} bash -c 'set -- {}; one "$1" "$2" "${3:-}"'
