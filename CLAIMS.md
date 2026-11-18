# Claims and their sources

Every number and behaviour claim in README.md, TESTING.md and the `lerobot_recover.py` docstring/`--help`, with the result file or test that supports it. `R/` is `results/`. `070` and `main` are `R/lerobot-0.7.0/results.jsonl` and `R/lerobot-main-1696946/results.jsonl` (one JSON line per run). Upstream lines are LeRobot at commit 1696946 (`main` below). A claim with no source here is not made.

## Failure and cause

| claim | where | source |
|---|---|---|
| One possible error after a crash is `ArrowInvalid ... Parquet magic bytes not found in footer`: 4 of 13 staged crashes per version | README top, TESTING "Why", docstring | `plain.load` / `plain.resume` of mid11, afterdata10, aftersave9, ext10 in 070 and main |
| Below 10 saved episodes the error is `OfflineModeIsEnabled` (no `meta/episodes` yet): 8 of 13 | README top, TESTING "Why" and table, docstring | `plain` of mid3, afterdata4, move5, beforemeta6, beforemeta9, aftersave2, ext3, ext7 in 070 and main; buffer size 10: `dataset_metadata.py:81,640` (main) |
| Online it would be a Hub lookup error | README top, TESTING "Why" | inferred, labelled as not run |
| info7 plain load fails with JSONDecodeError (1 of 13) | README top, TESTING "Why" and table, docstring | `plain` of info7 in 070 and main |
| LeRobot keeps the current data and episode-metadata files open; Parquet writes the footer in `close()`; both writers close a file near its size limit and start a new one, and those files have footers; files still open at the stop have none | README top, TESTING "Why", docstring | `dataset_writer.py:416-441`, `dataset_metadata.py:568-574` (main); fixtures: footer errors above |
| Data file: one row group per episode; `meta/episodes` flushed every 10 episodes | TESTING "Why", README "What it keeps" | `dataset_metadata.py:81,640` (main); `R/*/` `*-recover.txt` row-group counts |
| In every staged crash the finished episodes' data rows are still on disk; video too except move5 (cut-off video) and info7 (`info.json` cut off) | README top, TESTING "Why", docstring | `kept.episodes` >= `saved` for all 13 staged crashes in 070 and main (move5 with `--video-copy`, info7 with `--info-from`) |
| `main` at 1696946: `dataset_writer.py`, `dataset_metadata.py`, `io_utils.py`, `lerobot_record.py` byte-identical to 0.7.0 | README Limits, TESTING Answer | `R/upstream-identical.txt` (sha256 of each file; `video_utils.py` differs and is not claimed) |
| Plain `main` fails on every staged crash | TESTING Answer | `plain` of the 13 staged crashes in main |
| `concatenate_video_files` writes a temp file in the system temp dir and `shutil.move`s it over the live file; across file systems the move is a copy, so a crash during it cuts the file off | README Limits, TESTING defect section, `find_complete_copy` docstring | `video_utils.py:762,796` (main); the crash itself is inferred from the code. Our test simulated it: `crashkit/record_crash.py` `_ShutilShim.move` writes half the bytes and dies. The complete temp copy *may* remain afterwards: it did in move5 (`R/*/move5-recover.txt`); no frequency is claimed |
| The temp copy is named `tmpXXXXXXXX.mp4` in `/tmp` or `$TMPDIR` | README Limits | `video_utils.py:762` `NamedTemporaryFile(suffix=".mp4")` (main); Python `tempfile` default prefix `tmp` |
| `lerobot-record` uploads to the Hub at session end unless `--dataset.push_to_hub=false` | README, TESTING, docstring | `configs/dataset.py:43` `push_to_hub: bool = True`, `scripts/lerobot_record.py:592-594` (main) |
| The shell does not expand `~` after `--dataset.root=`; LeRobot does not expand it | README | bash: `echo --dataset.root=~/x` prints `~/x` (checked 2026-11-18); no `expanduser` in `configs/dataset.py`, `datasets/lerobot_dataset.py`, `datasets/dataset_metadata.py`, `scripts/lerobot_record.py` (main) |

## What the tool does

| claim | where | source |
|---|---|---|
| Keeps the episodes in order up to the first one whose data or video is incomplete, which can include the episode being recorded | README, TESTING Answer and tool bullet, docstring | code: `Recovery.scan_data` and `scan_videos` stop at the first gap; `kept` vs `saved` in 070 and main |
| beforemeta6, beforemeta9, info7 and move5 (with `--video-copy`) keep one more than was saved, on both versions ("4 of our 13") | README, TESTING Answer and table | 070 and main: saved 6/9/7/5, kept 7/10/8/6 |
| Rebuilds footers with pages copied byte for byte; a cut-off row group is dropped | README, TESTING tool, docstring | `test_pqfooter.py` (5 tests, about 30 cut points each, against pyarrow's writer; footer re-serialises byte-equal) |
| An episode is kept only if every camera's video has all its frames; videos copied unchanged, trimmed (remux) only when holding frames of a dropped episode | README "What it keeps" | code: `scan_videos`, `Recovery.write`; `note: ... trimmed` lines in `R/*/*-recover.txt`; `max_pixel_diff_vs_crashed` 0 in 070 and main |
| Reuses readable metadata rows; recomputes rows still in memory (up to 9); camera stats differ by at most 0.024, timestamp stats by at most 3e-8 | README, TESTING tool and recompute control | `R/control-recompute.json` (`differ`); buffer size 10: `dataset_metadata.py:81,640` (main) |
| `images/` and temp dirs of the interrupted episode not copied | README | code `Recovery.leftovers`; "not copied" lines in `R/*/*-recover.txt` |
| Output must be new and outside the dataset (after symlinks); `--out` inside refused | README, TESTING, docstring, `--help` | `test_guards.OutputPlacement` (out inside, deeper, is source, through link, contains source, dry run) |
| The output's parent must exist; refused before anything is created, with and without `--dry-run` | README, TESTING, docstring, `--help` | `test_guards.OutputPlacement.test_missing_out_parent_refused` (control on 0.3.0 fails it: `R/control-new-tests-on-0.3.0.txt`) |
| Does not change the original (real run and `--dry-run`) | README, TESTING, docstring, `--help` | `test_guards.test_tmpdir_inside_source_not_probed`, `test_local_check.test_fresh_process_tmpdir_in_source_and_quoted_out` (names, sizes, mtimes), tmpl11 `crashed_unchanged` in `R/*/results.jsonl` |
| `--dry-run` is an estimate: it scans data and video without the old metadata and stops before the metadata replay and the check; a real run can keep fewer | README, TESTING, docstring, `--help`, log line | code `main` (`scan_videos({})` then return) vs `run` (`scan_videos(old_rows)`, replay, check); no test compares the two counts |
| Each run creates a private scratch dir `<out>.recover-tmp` (mode 700) next to the output and removes it; `--dry-run` too | README, TESTING, docstring, `--help` | code `own_tempdir`; `test_fresh_process_tmpdir_in_source_and_quoted_out` (no scratch left after either run), `test_leftover_scratch_refused`, `test_tempdir_restored_after_main` |
| No temp-dir discovery; `gettempdir()` would create a probe file; torch creates `torchinductor_<user>` in the temp dir | README, TESTING, docstring | `test_tmpdir_inside_source_not_probed` + control `test_control_tmpdir_probe_is_visible`; `test_control_torch_cache_write_is_visible` |
| Result uses LeRobot's default layout and templates whatever the original says; outside templates never carried over | README, TESTING, docstring | `test_input_templates_outside_not_carried`; tmpl11-layout rows in 070 and main; 0.2.0 control `R/control-tmpl11-r2-code.txt` |
| Final check: every path named in the new `info.json` must resolve inside the output, no links; refuses otherwise | README, TESTING, docstring | `test_check_refuses_video_template_outside`, `test_check_refuses_data_template_outside`, `test_check_refuses_link_out`, control `test_control_check_passes_with_default_templates` |
| No network: offline mode set before import; local-only load with Hub fallbacks replaced; a missing file is reported, nothing downloaded | README, TESTING, docstring | `test_local_check.LocalOnlyCheck` (socket guard and Hub spy; control: plain `LeRobotDataset` reaches a fallback) |
| A failed check exits 2 and keeps the files | TESTING | code `run` (`return 2` after `LocalCheckError`, output not removed); no test runs the CLI exit code |
| Videos opened as local MP4 only (file protocol, MP4 demuxer forced, no drefs) | README, TESTING | `test_local_check.PinnedReader` (concat script and HLS playlist named `*.mp4` not followed; control: unpinned FFmpeg follows the concat script) |
| Dataset inputs must be regular files inside the dataset | TESTING | `test_guards.DatasetInputs` |
| `--video-copy`: opt-in only, a regular file you own, not writable by others; links and directories refused; never searches | README, TESTING, `--help` | `test_guards.VideoCopyOptIn` (directories private and shared, group/other-writable, link, missing; control accepted) |
| `--video-copy` is opened once, checked on the open file and copied into scratch; only the copy is read | README, TESTING, docstring | `test_guards.VideoCopyOptIn.test_replaced_after_check_not_read` (control on 0.3.0 fails it); move5 PASS in 070 and main uses the copy |
| The packet check confirms the named file (first packets byte-equal); two matching named files stop the run | README, TESTING | `test_local_check.VideoCopyChoice` (two refused; control one used); move5 note in `R/*/move5-recover.txt` (packets matched) |
| Without `--video-copy` move5 keeps 2 of 5 saved episodes | README, TESTING | `R/move5-without-video-copy.txt` |
| info7 needs `--info-from` | README, TESTING | info7 in 070 and main (run with `--info-from` the ref `info.json`) |
| The resume line is printed with the path shell-quoted | README, TESTING | `test_guards.ResumeHint` (shlex and bash round trip; control unquoted splits), `test_fresh_process_tmpdir_in_source_and_quoted_out` |

## Test kit and results

| claim | where | source |
|---|---|---|
| Per version: 13 staged crashes, 1 intact control (ref), 1 derived layout case (tmpl11); all pass on 0.7.0 and `main` 1696946 | TESTING | 070 and main: 15 `result: PASS` rows plus the tmpl11-layout row |
| Mock arm: 12 episodes of 1 s at 30 fps, one 128x96 camera, default encoder | TESTING | `crashkit/run_fixtures.sh` ARGS, `crashkit/mockdev.py` |
| Crash points: SIGKILL at a write phase; outside `kill -9` 0.37-0.81 s after the Nth save | TESTING, README Limits | `crashkit/record_crash.py`, `crashkit/run_fixtures.sh` FIX list |
| Every frame read; state/action byte-equal; compared camera frames max diff 0; minimum alignment margin 2.58 grey levels; resume rc 0 with 2 appended | TESTING | `kept`, `after_resume`, `resume_rc` in 070 and main |
| move5: first 84 packets matched; 6 kept (5 saved + the one being saved) | TESTING defect section | note line in `R/*/move5-recover.txt` |
| move5 frames not in the cut-off file and not compared: 96 of 180 on 0.7.0 and 96 of 180 on `main` | TESTING | `kept.not_in_crashed_file` / `kept.frames` of move5 in 070 and main |
| move5 runner fails before recovery without exactly one temporary mp4 | TESTING | `test_guards.KitScratch.test_move5_runner_stops_without_exactly_one_copy` + control (control on 0.3.0 fails it) |
| 56 unit tests on each version, none skipped | TESTING | `R/unit-tests-lerobot-0.7.0.txt`, `R/unit-tests-lerobot-main-1696946.txt` |
| Controls: the 56 tests give 3 failures on 0.3.0 (the 3 new tests) and 15 failures + 3 errors on 0.2.0 | TESTING | `R/control-new-tests-on-0.3.0.txt`, `R/control-new-tests-on-0.2.0.txt` |
| No robot arm, no network in the test container, nothing written to the Hub | TESTING | contained `agent-run --agent shell` (no network); `--dataset.push_to_hub=false` in ARGS |
| Apache-2.0, copyright 2026 CyberNative AI LLC; no LeRobot source included | README | `LICENSE`; file list of this directory |
