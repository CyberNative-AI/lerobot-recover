# lerobot_recover: keep the finished episodes of an interrupted `lerobot-record`

> **Recorded with `--dataset.streaming_encoding=true`? Check your recording log before you use this tool.** Search the log for "Encoder queue full". If it is there, LeRobot dropped camera frames, and version 0.4.0 can match the video of later episodes to the wrong robot data without a warning.
>
> In that case, use only the recovered episodes before the first one that lost frames. LeRobot logs "Episode finished with N dropped frame(s)" when such an episode ends. If you no longer have the log, treat the recovered video as unchecked.
>
> Streaming encoding is off by default. We found this fault by reading the code and have not yet reproduced it on a real recording. Your original recording is not changed.

If `lerobot-record` stops part-way through a session (a crash or `kill -9`),
the dataset may no longer load, and `--resume=true` may fail. One possible
error is:

    pyarrow.lib.ArrowInvalid: ... Parquet magic bytes not found in footer.

In our 13 staged crashes (per LeRobot version) it was this error in 4.
In 8, fewer than 10 episodes had been saved, LeRobot had not yet written
`meta/episodes`, and the error was `OfflineModeIsEnabled` (our runs were
offline; online we expect a Hub lookup error, not tested). In the one crash
that cut off `info.json`, it was `JSONDecodeError`. See TESTING.md.

LeRobot keeps the current data file and the current episode-metadata file
open while it records. It writes a Parquet file's footer when it closes the
file: when the file nears its size limit and LeRobot starts a new one, or when
the session ends. The files that are still open when the process stops have no
footer. In every crash we staged, the data rows of the episodes LeRobot had
finished were still on disk. This script rebuilds the missing footers, keeps the
episodes in order up to the first one whose data or video is incomplete, and
regenerates the metadata with LeRobot's own writer. It writes the result to a new directory
outside the original (an `--out` inside the dataset is refused) and does not
change the original. The result uses LeRobot's default file layout and path
templates, whatever the original `info.json` says, and the final check refuses
any file path that leads outside the new directory.

```bash
python lerobot_recover.py "$HOME/.cache/huggingface/lerobot/<user>/<dataset>" --dry-run
python lerobot_recover.py "$HOME/.cache/huggingface/lerobot/<user>/<dataset>"
lerobot-record <your usual arguments> \
  --dataset.root="$HOME/.cache/huggingface/lerobot/<user>/<dataset>-recovered" --resume=true \
  --dataset.push_to_hub=false
```

The first line estimates how many episodes would be kept, from the data and
video files only. A real run also reads the old metadata and checks the
result, so it can keep fewer. The second line writes
`<dataset>-recovered` next to the original and checks that it loads with
`LeRobotDataset`. The third continues recording into the recovered dataset.
Write `$HOME`, not `~`, in `--dataset.root=`: the shell does not expand `~`
after `=`, and LeRobot does not expand it either. Keep the quotes in case the
path has a space. When the script finishes, it prints the resume line with your
output path already quoted.

`lerobot-record` uploads the dataset to the Hugging Face Hub when the session
ends, unless `--dataset.push_to_hub=false` is set. Keep it off until you have
checked the recovered dataset.

The script does not use the network. It turns on Hugging Face offline mode,
and its final check loads the result from local files only: if a file is
missing, it reports it and does not download anything. It does not look for a
temp directory. Each run creates a new private scratch directory next to the
output, `<output>.recover-tmp`, points Python's and torch's temp and cache
directories at it, and removes it at the end. The output's parent directory must
already exist; if it does not, the script stops and asks you to create it.
`--dry-run` gives an estimate of what would be kept (before the metadata
replay and the check) and does not change the original. Like a real run, it
creates a private scratch directory `<out>.recover-tmp` next to the
output and removes it at the end.

Files: `lerobot_recover.py` and `pqfooter.py`, kept in the same directory. Run
the script in the Python environment that recorded the dataset (it imports
`lerobot`).

## What it keeps and what it drops

It keeps the episodes in order up to the first one whose data or video is
incomplete. That can include the episode that was being recorded, if its data
and video were fully written before the crash: in 6 of our 13 staged crashes
(one of them with `--video-copy`, two from staged PNG frames; see TESTING.md) the result has one more
episode than LeRobot had saved.

- Data rows: LeRobot writes one Parquet row group per episode. Every complete
  row group is kept with its pages copied byte for byte. A row group that the
  crash cut off is dropped.
- Video: an episode is kept only if, for every camera, a video file holds all of
  its frames or (see the next section) its staged PNG frames are complete. The
  video files are copied unchanged. A file is trimmed (remuxed, not re-encoded)
  only when it holds frames of a dropped episode.
- Episode metadata: rows that can still be read from the cut-off
  `meta/episodes` file are reused as they are (statistics and video
  timestamps). For episodes whose rows were still in LeRobot's memory buffer
  (up to 9 of them), the script recomputes the statistics with LeRobot's
  `compute_episode_stats`. For cameras it uses frames decoded from the video,
  so the result is close to the original value but not identical.
- `images/` and the temporary directories of the interrupted episode are not
  copied. They stay in the original directory.

## Sessions recorded with batch encoding (lerobot#2404)

With `--dataset.video_encoding_batch_size` above 1, LeRobot saves each
episode's data rows at once but keeps its camera frames as PNG files in
`images/<camera>/episode-NNNNNN/` until a batch is full, then encodes them. On
LeRobot 0.7.0 (and `main` at commit 1696946) that encoding step fails on a new
dataset (`TypeError: 'NoneType' object is not subscriptable` in
`_batch_save_episode_video`, lerobot#2404), so the session stops at its first
batch with finished episodes, staged frames and no video. A crash or kill
before a batch is encoded leaves the same kind of files.

Since 0.4.0 the script encodes those staged frames itself. For each camera, the
episodes after the last one its video files hold are encoded from
`images/<camera>/episode-NNNNNN/`, in order, as long as the directory holds
exactly the episode's frames (`frame-000000.png` up to the episode length minus
one, nothing missing or extra), each a whole PNG of the camera's size. The first
episode that does not meet this, and every episode after it, is dropped, as with
an incomplete video. Each staged directory is opened one directory at a time
from a handle on the dataset root that the run opens once, and each frame
through its directory, without following a link: a link anywhere on that path (`images/`, the camera directory, the episode
directory or a frame) drops the episode. The encoder is LeRobot's own
`encode_video_frames`, with the settings `info.json` records for that camera, or
LeRobot's defaults when it records none (the case after #2404, because no episode
was ever encoded). Only codec name, pixel format, GOP, CRF, preset and
fast-decode are taken from `info.json`, each only with an expected type and
range. Free-form codec options (`video.extra_options`) are never passed on,
because some codec options name files the encoder would read or write; the
script's output lists any setting it did not use. If you recorded with
non-default encoder options, the salvaged episodes use the defaults for those.
Each salvaged episode gets its own video file per camera. These
frames are re-encoded, so they are as close to the PNGs as LeRobot's own
encoding would have been, not identical. `--no-staged-frames` turns this off.

Resume the recovered dataset without `--dataset.video_encoding_batch_size`
until the upstream fix (PR #4359) is in your LeRobot version.

## Changes in 0.4.0

- Encodes the staged frames of batch-encoding sessions (above).
- Fixes a defect in 0.3.1 (published 2026-11-18): when keeping fewer episodes
  means shortening a Parquet data file that is otherwise intact (for example, a
  complete data file followed by a cut-off video), 0.3.1 stops with a TypeError.
  It does not change the original dataset, but the command fails after it has
  created `--out` and written the replayed metadata, and possibly earlier data
  files, into it. That `--out` is an unusable partial output: remove it or choose
  a new `--out` before you run 0.4.0.

## Limits

- Tested on LeRobot 0.7.0, 0.7.1 and `main` at commit 1696946, dataset format
  v3.0, Linux. On 0.7.1 we ran the 13 staged crashes, the uncrashed control, the
  path-template case and the test suite. We did not run the batch-encoding and
  encoder-close cases on 0.7.1. At commit 1696946 the writer, metadata and
  `lerobot-record` code is identical to 0.7.0. In 0.7.1 the data writer is
  identical, but the metadata and `lerobot-record` code changed (see TESTING.md).
- The crashes were simulated by a SIGKILL of the process, and by a SIGTRAP
  sent right after a video encoder returns, a Linux approximation of the macOS
  SVT-AV1 crash of lerobot#5308 that was not run on a Mac (see TESTING.md).
  A power cut can also
  lose data that the operating system had not yet written to disk. The script
  keeps whatever is readable, but this case was not tested.
- If `meta/info.json` itself was cut off mid-write, pass
  `--info-from <info.json of a dataset recorded with the same robot, cameras and fps>`.
- If the crash hit while LeRobot was moving a joined video file into place
  across file systems, that video file may be cut off (we read this from
  LeRobot's code; in our test we simulated a move across file systems and
  stopped it partway). By default the script
  keeps the frames that can still be read and drops the episodes after them.
  LeRobot's complete temporary copy may still be in the temp directory
  (`/tmp`, or `$TMPDIR` if set), named `tmpXXXXXXXX.mp4`; `ls -lt /tmp/tmp*.mp4`
  lists them, newest first. To use it, name that one file:
  `--video-copy "/tmp/tmpXXXXXXXX.mp4"` (one file per cut-off camera video). It
  must be a regular file you own that other users cannot write to; links and
  directories are refused. You choose the file: the temp directory can hold
  copies from other recordings, so make sure it comes from the session that
  crashed. The time of the crash and the script's check that its first packets
  are byte-equal to the readable part of the cut-off file confirm the file, but
  they do not identify it. If two named files match, the script stops and asks
  for one. It never searches a directory, and it opens videos as local MP4
  files only. The script opens the named file once, checks it, and copies it
  into its scratch directory; it reads only that copy, so a file put in place
  of the name after the check is not used.

## Licence

Apache-2.0 (`LICENSE`), copyright 2026 CyberNative AI LLC. The script calls
LeRobot's API at run time; it does not include LeRobot source code.
