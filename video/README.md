# video/ - from a phone video to a MuJoCo room

`run_video.py` is the one program of the pipeline. It chains every step, writes one log per step and continues where it stopped. The other
files here are the scripts of its steps; `stage1/run/` holds the stage-1 launcher and `harness/` the room builder.
`run.sh` at the repo root calls it for you. Use it directly to run single steps or change values.

```
python3 video/run_video.py --check                                         # which configured tools are found / missing, and which step needs them
python3 video/run_video.py <work> --video room.MOV --scene Room_0001       # first call; <work> = a new folder; stops before the first paid part
python3 video/run_video.py <work> --list                                   # which steps are done
python3 video/run_video.py <work> --plan                                   # print every command, run nothing
python3 video/run_video.py <work> --paid --to harness                      # goes on; stage 1 may now make its Codex calls
python3 video/run_video.py <work> --only scan                              # one step; also --from STEP, --to STEP
python3 video/run_video.py <work> --set keyframes=300 --set mem_gsam=40G   # change stored run values or HARNESS_* settings
```

A step whose outputs exist is skipped. Exit code 0 = done, 10 = stopped before a paid part, anything else = failure with the log path.
Scene name = `<Word>_<id>`. Only portrait phone video (rotation tag -90) is accepted. Film slowly, and walk while you turn: a turn on the
spot splits the camera reconstruction.

| # | step | what it does | output (in `<work>/` unless stated) | paid |
|---|---|---|---|---|
| 1 | decode | ffmpeg, every frame | `frames_all/`, `video_meta.json` | |
| 2 | select | drop blurred and duplicate frames, pick keyframes (500) | `select.json`, `colmap/keyframes.txt` | |
| 3 | focal | one focal length from Depth Pro 2 (`--set focal=<px>` overrides it) | `focal.json` | |
| 4 | features | COLMAP features and matches | `colmap/db.db` | |
| 5 | map | COLMAP camera poses of the keyframes; more frames are added when the model splits | `map.json`, `coverage.json`, maybe `COVERAGE_WARNING.txt` | |
| 6 | depth | Depth Pro 2 on the keyframes | `pro2_raw/` | |
| 7 | scan | metric scan: poses, depth, gravity; joins split models; flags frames with an unreliable pose | `scan/<scene>__ALL`, `scan/<scene>__A` (usable frames), `scan_report/` | |
| 8 | cloud | point cloud of the scan | `gsam_cloud_pro2.pcd` | |
| 9 | gsam | Grounded-SAM masks and 3D mask clusters | `gsam/<scene>/` | |
| 10 | stage1 | object list, boxes, walls, openings | `<ROOMTWIN_RUNS>/<work>_<scene>_stage1/` | Codex calls, only with `--paid` |
| 11 | pack | input pack of the harness | `pack/` | |
| 12 | judge | photos kept back for the final judge | `judge_frames/frames.json` | |
| 13 | harness | writes the run folder and prints the start command | `<ROOMTWIN_RUNS>/<work>_<scene>_harness/` | when you start it |
| 14 | visuals | orbit videos, photo / MuJoCo / Blender walkthrough, object sheets | `video/` | |

After step 13 start the harness by hand (it is paid), then run the driver again for the videos:

```
(cd <ROOMTWIN_RUNS>/<work>_<scene>_harness && PREFLIGHT_ONLY=1 bash launch.sh && bash launch.sh)
python3 video/run_video.py <work> --only visuals
```

The same `bash launch.sh` resumes a stopped run. Its result is `room/build/v<N>/mjcf/scene.xml` (highest N) with
`LOOP_REPORT.md` and `JUDGE_SUMMARY.md`.

Settings of one run are plain files in its run folder: `settings.env`, made from `settings_stage1_template.env` or `settings_template.env`
(every key is explained there: models, call limits, wall time, meshes, small props).

Limits: scale comes from monocular depth and is an estimate. Mirrors, dark screens and fast pans can give wrong camera poses; such frames are
flagged and left out of the harness, but stage 1 still reads them. Frames that COLMAP cannot place are missing from the room
(`scan_report/scan_report.json`, `video_seconds`).
