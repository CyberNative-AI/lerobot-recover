#!/usr/bin/env bash
# lerobot#5308 - recording stopped by SIGTRAP at encoder close.  Usage: run_close.sh PYTHON REPO_DIR OUT_DIR
# Same method as run_fixtures.sh (real lerobot-record on the mock arm, crash at a phase, then check.py);
# the phase is encoder_close:E from record_crash.py, and each fixture carries its own setup:
# c1/c2 = 1/2 cameras, s1/s2 = the same with --dataset.streaming_encoding=true.
# Tested on Linux only (x86_64, in a network-disabled CPU container): CPython 3.12.16, PyAV 15.1.0.
# The c2 fixtures trap inside LeRobot's ProcessPoolExecutor worker, which sees record_crash.py's patches
# and state only if it is forked from the recording process. Python 3.14 changed the POSIX default start
# method from 'fork', so the runner refuses to start unless the default is 'fork'.
# OUT_DIR must not exist. Writes OUT_DIR/results.jsonl (one row per fixture, in plan order). Exits 0
# only if all 8 fixtures ran as close_expect.py expects, every file the runner writes was written
# without error, and close_expect.py --aggregate finds exactly the 8 rows, in plan order, each equal
# to its fixture's row.json. Otherwise exits 1; fixtures that failed are listed in
# OUT_DIR/runner-failed.txt.
set -uo pipefail
[ $# -eq 3 ] || { echo "usage: run_close.sh PYTHON REPO_DIR OUT_DIR" >&2; exit 2; }
PY=$1; SRC=$2; OUT=$3
K=$SRC/crashkit; R=${RECOVER:-$SRC/lerobot_recover.py}
sm=$("$PY" -c 'import multiprocessing as m; print(m.get_start_method())' 2>/dev/null)
[ "$sm" = fork ] || { echo "multiprocessing start method is '${sm:-unknown}', not fork: the c2 worker trap would not fire; nothing run" >&2; exit 2; }
mkdir -p -- "$(dirname -- "$OUT")" && mkdir -m 700 -- "$OUT" || { echo "OUT_DIR $OUT must be new" >&2; exit 2; }
OUT=$(cd -- "$OUT" && pwd -P)
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_LEROBOT_HOME=$OUT/.hf HF_HOME=$OUT/.hf
BASE="--robot.type=crash_mock --robot.id=m --teleop.type=crash_mock_teleop --teleop.id=t --dataset.repo_id=local/crash --dataset.single_task=pick_the_cube --dataset.fps=30 --dataset.episode_time_s=1 --dataset.reset_time_s=0 --dataset.num_episodes=12 --dataset.push_to_hub=false --dataset.no_stamp=true --play_sounds=false --display_data=false"
export PY K R OUT BASE

one() {
  name=$1; at=$2; cfg=$3
  fail() { echo "$name: $*" >&2; echo "$name" >> "$OUT/runner-failed.txt"; return 1; }
  case $cfg in
    c1) EXTRA="" ;;
    c2) EXTRA="--robot.num_cameras=2" ;;
    s1) EXTRA="--dataset.streaming_encoding=true" ;;
    s2) EXTRA="--robot.num_cameras=2 --dataset.streaming_encoding=true" ;;
    *) fail "unknown setup $cfg"; return 1 ;;
  esac
  # BASE and EXTRA are fixed option lists without paths: split on purpose
  ARGS="$BASE $EXTRA"
  d=$OUT/$name
  mkdir -m 700 -- "$d" && mkdir -m 700 -- "$d/tmp" || { fail "cannot create $d"; return 1; }
  export TMPDIR=$d/tmp
  ulimit -c 0
  CRASH_LOG=$d/log.jsonl CRASH_AT=$at timeout 600 "$PY" -u "$K/record_crash.py" $ARGS "--dataset.root=$d/ds" > "$d/record.txt" 2>&1
  rc=$?
  echo "$rc" > "$d/record_rc.txt" || { fail "cannot write record_rc.txt"; return 1; }
  # what the trap left: temp dirs inside the dataset (with mp4 sizes), staged PNG frames, temp mp4s in TMPDIR
  leftovers() {
    if [ -d "$d/ds" ]; then
      ( set -o pipefail
        cd -- "$d/ds" || exit 1
        find . -path ./images -prune -o -name 'tmp*' -print || exit 1
        find . -path ./images -prune -o -path '*/tmp*/*.mp4' -printf '%p %s\n' || exit 1
        if [ -d images ]; then
          # the count is assigned and checked before it is printed: inside echo, a failed ls would print 0
          find images -mindepth 2 -maxdepth 2 -type d | sort | while read -r e; do
            n=$(ls -- "$e" | wc -l) || exit 1
            echo "$e $n" || exit 1
          done || exit 1
        fi ) || return 1
    fi
    find "$d/tmp" -maxdepth 3 -name '*.mp4' -printf '%p %s\n'
  }
  leftovers > "$d/leftovers.txt" || { fail "cannot list or write leftovers.txt"; return 1; }
  timeout 1500 "$PY" -u "$K/check.py" --name "$name" --crashed "$d/ds" --log "$d/log.jsonl" --work "$d/chk" \
      --recover "$R" --record "$K/record_crash.py" --record-args "$ARGS" 2> "$d/check.err" > "$d/check.out"
  crc=$?
  # grep: 1 = no result line (close_expect.py reports it), 2 = read or write error
  grep '^{' "$d/check.out" > "$d/result.json"
  [ $? -le 1 ] || { fail "cannot write result.json"; return 1; }
  "$PY" -I -B "$K/close_expect.py" "$d" "$name" "$rc" "$crc" > "$d/row.json" 2> "$d/expect.err"
  erc=$?
  echo "$name record_rc=$rc check_rc=$crc expect_rc=$erc $(head -c 700 "$d/row.json")"
  if [ "$erc" != 0 ]; then cat -- "$d/expect.err" >&2; fail "not as expected"; return 1; fi
  return 0
}
export -f one

FIX="c1close0 encoder_close:0 c1|c1close6 encoder_close:6 c1|c2close0 encoder_close:0 c2|c2close6 encoder_close:6 c2|s1close0 encoder_close:0 s1|s1close6 encoder_close:6 s1|s2close0 encoder_close:0 s2|s2close6 encoder_close:6 s2"
printf '%s\n' "$FIX" | tr '|' '\n' > "$OUT/plan.txt" || { echo "run_close: cannot write plan.txt; nothing run" >&2; exit 1; }
tr '\n' '\0' < "$OUT/plan.txt" | xargs -0 -P "${PAR:-4}" -I{} bash -c 'set -- {}; one "$1" "$2" "$3"'
xrc=$?

ok=0; agg=0
: > "$OUT/results.jsonl" || agg=1
while read -r name _; do
  if [ -s "$OUT/$name/row.json" ]; then cat -- "$OUT/$name/row.json" >> "$OUT/results.jsonl" || agg=1; fi
  if ! grep -qx -- "$name" "$OUT/runner-failed.txt" 2>/dev/null && [ -s "$OUT/$name/row.json" ]; then ok=$((ok+1)); fi
done < "$OUT/plan.txt"
echo "run_close: $ok of 8 fixtures as expected"
bad=0
[ "$xrc" -eq 0 ] || { echo "run_close: fixture workers exited $xrc" >&2; bad=1; }
[ "$agg" -eq 0 ] || { echo "run_close: writing results.jsonl failed" >&2; bad=1; }
"$PY" -I -B "$K/close_expect.py" --aggregate "$OUT" || bad=1
if [ "$ok" -ne 8 ] || [ "$bad" -ne 0 ]; then echo "run_close: FAILED" >&2; exit 1; fi
echo "run_close: OK, results.jsonl holds the 8 rows in plan order"
