# lerobot_recover: keep the finished episodes of an interrupted `lerobot-record`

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
and video were fully written before the crash: in 4 of our 13 staged crashes
(one of them with `--video-copy`; see TESTING.md) the result has one more
episode than LeRobot had saved.

- Data rows: LeRobot writes one Parquet row group per episode. Every complete
  row group is kept with its pages copied byte for byte. A row group that the
  crash cut off is dropped.
- Video: an episode is kept only if every camera's video file holds all of its
  frames. The video files are copied unchanged. A file is trimmed (remuxed, not
  re-encoded) only when it holds frames of a dropped episode.
- Episode metadata: rows that can still be read from the cut-off
  `meta/episodes` file are reused as they are (statistics and video
  timestamps). For episodes whose rows were still in LeRobot's memory buffer
  (up to 9 of them), the script recomputes the statistics with LeRobot's
  `compute_episode_stats`. For cameras it uses frames decoded from the video,
  so the result is close to the original value but not identical.
- `images/` and the temporary directories of the interrupted episode are not
  copied. They stay in the original directory.

## Limits

- Tested on LeRobot 0.7.0 and on `main` at commit 1696946, dataset format
  v3.0, Linux. At that commit the writer, metadata and `lerobot-record` code is
  identical to 0.7.0 (see TESTING.md).
- The crashes were simulated by a SIGKILL of the process. A power cut can also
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
