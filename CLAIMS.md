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
| beforemeta6, beforemeta9, info7 and move5 (with `--video-copy`) keep one more than was saved, on both versions; since 0.4.0 afterdata4 and afterdata10 too, from staged PNGs ("6 of our 13") | README, TESTING Answer and table | 070 and main: saved 6/9/7/5, kept 7/10/8/6; `R/0.4.0/fix14-*/results.jsonl`: afterdata4 and afterdata10 saved 4/10, kept 5/11 |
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
| 56 unit tests on each version, none skipped (0.3.1); 78 in 0.4.0; 88 in this tree (the encoder-close kit added 10 to `test_guards.py`) | TESTING | `R/unit-tests-lerobot-0.7.0.txt`, `R/unit-tests-lerobot-main-1696946.txt`; 0.4.0: `R/0.4.0/unit-final-070.txt`, `R/0.4.0/unit-final-main.txt`; encoder-close tree: `R/0.4.0/encoder-close/unit-070.txt`, `R/0.4.0/encoder-close/unit-main.txt`; this tree: `R/0.4.0/lerobot-0.7.1/unit-lerobot-*.txt` |
| 0.4.0 rerun: 15 of 15 pass per version, same kept counts except afterdata4/10 (+1); margin 2.58; resume rc 0 with 2; salvaged afterdata frames vs PNG 3.85/3.83 (0.7.0), 3.80/3.66 (main), single pixel up to 117 (0.7.0) and 121 (main); LeRobot's own ref 4.66 (both); move5 87 of 160 and 89 of 166 not compared | TESTING | `R/0.4.0/fix14-*/results.jsonl`: `result`, `kept`, `kept.vs_png`, `kept.input_mad_max` of ref, `kept.not_in_crashed_file`, `kept.frames` of move5; encoder settings in `R/0.4.0/fix14-*/afterdata10-recover.txt` |
| Controls: the 56 tests give 3 failures on 0.3.0 (the 3 new tests) and 15 failures + 3 errors on 0.2.0 | TESTING | `R/control-new-tests-on-0.3.0.txt`, `R/control-new-tests-on-0.2.0.txt` |
| No robot arm, no network in the test container, nothing written to the Hub | TESTING | contained `agent-run --agent shell` (no network); `--dataset.push_to_hub=false` in ARGS |
| Apache-2.0, copyright 2026 CyberNative AI LLC; no LeRobot source included | README | `LICENSE`; file list of this directory |

## Batch-encoding sessions (lerobot#2404), since 0.4.0

`B/` is `R/0.4.0/`. Result files are `B/<version>-<config>-<fixture>.json` (`070` or `main`; config `batch3`, `cam2b3`, `plain` or `plain2`).

| claim | where | source |
|---|---|---|
| With `video_encoding_batch_size=3`, 0.7.0 and `main` stop at the first batch with `TypeError: 'NoneType' object is not subscriptable` in `_batch_save_episode_video` | README batch section, TESTING | `B/070-batch3-ref-record.txt`, `B/main-batch3-ref-record.txt`; `logged_eps` 3, `saved` 2 in ref, mid4, aftersave4, ext10 |
| The crashed dataset holds data rows, staged PNGs in `images/<camera>/episode-NNNNNN/`, no video | README batch section, TESTING | `check.py` vs_png reads the PNGs from the crashed dataset; plain load `KeyError: 'videos/.../chunk_index'` |
| Plain load fails: `KeyError` (ref, mid4, aftersave4, ext10), `OfflineModeIsEnabled` (mid2, aftersave1); plain resume opens the first four at 3 episodes | TESTING | `plain.load` / `plain.resume` in `B/*-batch3-*`, `B/*-cam2b3-*` |
| Staged-frame rule: exactly `frame-000000.png` .. `frame-(length-1).png`, whole PNGs of the camera's size; the first episode that fails and every later one is dropped | README batch section, TESTING, `--help` | `lerobot_recover.py` staged-frame scan; `B/controls-*.jsonl` missing1, extra1, trunc2, size1 |
| Encoder: LeRobot's `encode_video_frames` with the camera's `info.json` video settings, LeRobot's defaults when there are none | README batch section | `lerobot_recover.py` staged-frame encode |
| Only codec, pixel format, GOP, CRF, preset and fast-decode come from `info.json`, each type- and range-checked; `video.extra_options` and the backend are never passed on; the output lists what was not used | README batch section, TESTING | `lerobot_recover.py` `encoder_kwargs`; `test_guards.EncoderFields`; `test_local_check.StagedEncoderBoundary` (a recorder around the real `encode_video_frames`); `B/controls-*.jsonl` codecopt |
| Staged directories and frames are opened from the dataset root without following a link at any level; a link drops the episode | README batch section, TESTING | `lerobot_recover.py` `staged_dir_fd`, `read_frame_at`; `test_guards.StagedInputs`; `B/controls-*.jsonl` link0, plink0 |
| The root is opened once per run and both the plan and the copy open staged directories from that handle; replacing the root pathname (by a link or another directory) afterwards does not change what they read; the CLI resolves the dataset path it is given (following a link given as that path) and pins the resulting directory; `open_root()` refuses a link (tested by calling it directly) | README batch section, TESTING | `lerobot_recover.py` `open_root`, `Recovery.staged_dir`; `test_guards.StagedInputs.test_recovery_plan_and_copy_use_the_pinned_root`, `test_root_replaced_after_pin_reads_pinned_tree`, `test_root_link_refused` |
| Mutation control: without `O_NOFOLLOW` on the directory opens, with `extra_options` let through and with the root opened again by pathname, 7 guard tests (8 cases) fail on an assertion; the frame-link test still passes | TESTING | `B/control-mutation-guards.txt` |
| batch3: ref, mid4, aftersave4, ext10 keep 3 of 3; mid2, aftersave1 keep 2; cam2b3 ref, ext10 keep 3, mid2, aftersave1 keep 2; all PASS on 070 and main | TESTING | `kept.episodes`, `result` in `B/*-batch3-*`, `B/*-cam2b3-*` |
| Largest per-frame mean abs diff to the PNG: 4.19 one camera, 4.83 two cameras; largest single-pixel diff 131 / 210; PNGs equal the mock input | TESTING | `kept.vs_png.mad_max`, `max_pixel_diff`, `png_vs_mock_input_max_diff` |
| Level: LeRobot's own encoding, 4.20 one camera, 4.92 two cameras | TESTING | `kept.input_mad_max` in `B/*-plain-ref`, `B/*-plain2-ref` |
| Minimum alignment margin 2.95; resume without batch encoding appends 2 with rc 0 | TESTING | `kept.align_margin_min`, `resume_rc`, `after_resume.episodes` |
| Controls 10 of 10 on each version (0.3.1 and `--no-staged-frames` keep 0, dry run, frame link, camera-directory link, codec options naming a side file, missing, extra, cut-off, wrong size), dataset unchanged in each | TESTING | `B/controls-070.jsonl`, `B/controls-main.jsonl` |
| Intact-footer defect in 0.3.1: when keeping fewer episodes means shortening an otherwise intact Parquet data file, `TypeError`; original unchanged; the command fails and leaves an unusable partial `--out` with the replayed metadata and possibly earlier data files; fixed in 0.4.0 | TESTING, README "Changes in 0.4.0" | `test_pqfooter.TestRebuild.test_intact_file_cut_to_fewer_groups` passes on 0.4.0 and fails with the `TypeError` against 0.3.1's `pqfooter.py` (`B/control-intact-footer-on-0.3.1.txt`); the write order (`--out` created, metadata moved in, then data files rebuilt one by one) and "only when an intact file is shortened" are read from 0.3.1's `lerobot_recover.py` and `pqfooter.py`, not run end to end |
| Resume with batch encoding after recovery still fails upstream | README batch section, TESTING | `resume_rc` 1 in `B/ref-resume-batch3-*.json`; `IndexError` in `_batch_save_episode_video` in `B/ref-resume-batch3-*-resume.txt` |

## Encoder-close trap (lerobot#5308), since 0.4.0

`E/` is `R/0.4.0/encoder-close/<version>/` (`lerobot-0.7.0` or `lerobot-main-1696946`); one JSON line per fixture in `E/results.jsonl`, and per fixture `-trap.jsonl`, `-leftovers.txt`, `-recover.txt`, `-record-tail.txt`. The tool tested is 0.4.0 unchanged.

| claim | where | source |
|---|---|---|
| The report: on macOS the trap is SIGTRAP, exit 133, no Python traceback, in `svt_av1_enc_deinit_handle` (SVT-AV1 3.0.0 bundled in PyAV 15.1.0), about 0.1-0.4% of closes; fixed in SVT-AV1 4.3.0, which no PyAV release bundles yet | TESTING encoder-close section, attributed to the report | huggingface/lerobot#5308 (crash log, figures and packaging status there); not reproduced or checked here |
| `container.close()` writes the trailer and closes the file; the codec context is freed when the stream object is released | TESTING, `record_crash.py` docstring | read from PyAV 15.1.0 `av/container/output.py`, `av/codec/context.pyx` (source read, not traced) |
| The two Linux hook points: right after `encode_video_frames` returns (default encoding; inside the `ProcessPoolExecutor` worker with 2 cameras) and right after `_CameraEncoderThread.run` returns, after it has put its result on its queue (streaming); an approximation chosen from source, not a native trap; disk state not compared with a Mac | TESTING, `record_crash.py` docstring | `crashkit/record_crash.py` `encode_video_frames`, `thread_run`; LeRobot `video_utils.py` |
| Core dumps are turned off and read back before the signal; if not, no signal, a `fixture_error` line and exit 86, and the runner fails the fixture | TESTING | `crashkit/selftrap.py`; `test_guards.SelfTrap`; `crashkit/close_expect.py`; `R/0.4.0/encoder-close/control-mutation-kit.txt` |
| The log line is written and flushed, then SIGTRAP goes to the hook's own process; Linux ends it with exit 133 | TESTING table | `crashkit/selftrap.py` `trap()`; `record_rc` 133 in c1, s1, s2 rows of `E/results.jsonl` |
| 2 cameras with default encoding: `lerobot-record` stops with `BrokenProcessPool` (exit 1); both worker hooks logged; the outcome of each worker's signal is not recorded | TESTING table | `record_rc` 1 of c2close0/c2close6; `E/c2close*-record-tail.txt`; two lines in `E/c2close*-trap.jsonl` |
| 2 cameras with streaming: both camera threads logged before the process ended, in all 4 runs | TESTING | two lines in `E/s2close0-trap.jsonl`, `E/s2close6-trap.jsonl` on both versions |
| Tested on Linux x86_64, CPython 3.12.16, PyAV 15.1.0, start method `fork`; the runner refuses another start method | TESTING | `R/0.4.0/encoder-close/env.txt`; `crashkit/run_close.sh`; `test_guards.CloseRunner` |
| Runner exit 0 on both versions: every fixture's record exit, trap line, single result row and outcome as expected, every runner write succeeded, and `E/results.jsonl` holds the 8 rows in plan order, each equal to its fixture's row | TESTING | `run_close_*_rc` and the final `run_close: OK` line in `R/0.4.0/encoder-close/close-<version>.txt`; `crashkit/close_expect.py` (`--aggregate`) |
| The runner exits 1 when `results.jsonl` cannot be written in full, and `--aggregate` refuses a cut, short, reordered or altered aggregate or a short plan | TESTING | `test_guards.CloseRunner.test_aggregate_write_failure_fails`, `test_aggregate_check_rejects_incomplete_or_reordered_rows`; `R/0.4.0/encoder-close/control-mutation-aggregate.txt` |
| The runner exits 1 when a fixture's staged-frame listing fails (failing `ls`; unreadable episode directory, non-root only) instead of listing 0 frames | TESTING | `test_guards.CloseRunner.test_failed_frame_listing_fails`; `R/0.4.0/encoder-close/control-mutation-listing.txt` |
| Plain load: `OfflineModeIsEnabled` (c1close6, s1close6, s2close6), `ArrowInvalid` (c1close0, s1close0, s2close0), `TypeError` (c2close0); c2close6 loads with 6 episodes | TESTING table | `plain.load` in `E/results.jsonl` |
| Kept: c1close6 7 (6 saved + the trapped one from its PNGs), c2close6, s1close6, s2close6 6, c1close0 1; c2close0, s1close0, s2close0 none, the tool exits 1 with "no complete episode ... nothing to write" | TESTING table | `kept.episodes`, `saved`, `recover_rc`, `recover_err` in `E/results.jsonl`; `E/*-recover.txt` |
| Same episode outcomes and exit codes on both versions; frame totals and individual margins differ | TESTING | `record_rc`, `recover_rc`, `kept.episodes`, `kept.frames`, `kept.align_margin_min` in both `E/results.jsonl` |
| In every fixture that keeps episodes: state and action hashes match the log after the checker's normalization (float64 cast to float32, first 16 hex digits of SHA-256), max pixel diff 0 to the crashed file, alignment margin at least 2.95 (minimum across these fixtures), resume rc 0 with 2 appended | TESTING | `kept.bad`, `kept.max_pixel_diff_vs_crashed`, `kept.align_margin_min`, `resume_rc`, `after_resume.episodes`; normalization in `crashkit/check.py` and `record_crash.py` `sha()` |
| Trapped episode from PNGs: mean abs diff 4.10 and single pixel 101 (c1close0, both versions); 4.12 and 113 (c1close6, 0.7.0), 3.68 and 108 (c1close6, `main`); PNGs equal to the mock input | TESTING | `kept.vs_png.mad_max`, `max_pixel_diff`, `png_vs_mock_input_max_diff` of c1close6, c1close0 in both `E/results.jsonl` |
| With streaming, `-leftovers.txt` lists the trapped episode's temporary MP4s (one per camera, with size) in `tmpXXXXXXXX/` inside the dataset in all 8 runs; not decoded or checked for frame completeness; 0.4.0 does not use them | TESTING "What this does not cover" | `E/s*-leftovers.txt`; `kept.episodes` 6 with `logged_eps` 7 in s1close6, s2close6 |
| Not tested: macOS and libdispatch, the worker hook under `spawn` or `forkserver`, a trap at a later close (second camera, `finalize`), a power cut at the same time | TESTING, README Limits | no Mac available; only `encoder_close:E` at the first close was staged, under `fork` |

## LeRobot 0.7.1

`N/` is `R/0.4.0/lerobot-0.7.1/`. The tool tested is 0.4.0 unchanged.

| claim | where | source |
|---|---|---|
| Tested on 0.7.1: 13 staged crashes, ref and tmpl11 pass; same kept episode counts as the 0.4.0 rerun on 0.7.0 | README Limits, TESTING | 15 `result: PASS` rows in `N/results.jsonl`, `N/tmpl11-layout.json`; `kept.episodes` equal to `R/0.4.0/fix14-lerobot-0.7.0/results.jsonl` for every name |
| Max pixel diff 0, minimum alignment margin 2.58, resume rc 0 with 2 appended | TESTING | `kept`, `after_resume`, `resume_rc` in `N/results.jsonl` |
| move5: 84 of 156 recovered frames not compared | TESTING | `kept.not_in_crashed_file` / `kept.frames` of move5 in `N/results.jsonl` |
| Frames from staged PNGs: 3.61 and 121 (afterdata4), 4.00 and 131 (afterdata10) | TESTING | `kept.vs_png.mad_max`, `max_pixel_diff` in `N/results.jsonl` |
| Plain 0.7.1 fails to load and to resume all 13: `OfflineModeIsEnabled` 8, `ArrowInvalid` 4, `JSONDecodeError` 1 | TESTING | `plain.load`, `plain.resume` in `N/results.jsonl` |
| `dataset_writer.py` identical in 0.7.0 and 0.7.1; `dataset_metadata.py`, `io_utils.py`, `lerobot_record.py`, `video_utils.py` not | README Limits, TESTING | `N/upstream-vs-0.7.0.txt` |
| Fresh install of `lerobot==0.7.1` with CPU torch | TESTING | `N/pip-freeze.txt` |
| 88 tests pass on 0.7.1, 0.7.0 and `main` 1696946, none skipped | TESTING | `N/unit-lerobot-*.txt` |
| The changed test fails on all three versions when the restore step is removed; the previous test errors on 0.7.1 and passes on the other two | TESTING | `N/control-hub-restore.txt` |
| Batch encoding, encoder close and `--recompute` were not run on 0.7.1 | README Limits, TESTING | no result file for them in `N/` |
