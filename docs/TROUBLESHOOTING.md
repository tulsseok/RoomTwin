# Troubleshooting

First: `python3 video/run_video.py --check`, then the log named in the message (`<work>/logs/<NN>_<step>.log`).

## Setup

| what you see | cause and fix |
|---|---|
| `setup.sh` stops with `FAILED: <part>` | fix the message above it and run `bash setup.sh` again; finished parts are skipped |
| `<KEY> is not set` / `does not exist` | a tool of this step is missing in `config.env` |
| `MISSING PACKAGES` in `--check` | install the packages into the Python of that line |
| `ModuleNotFoundError` in a log | packages are missing in the Python of that step. Run `--check`; when `ROOMTWIN_PY` is not set, the Python that started the driver is used |
| `not a KEY=value line` | quote values that have spaces; no spaces around `=` |
| `a path with spaces does not work here` | move the repository, work folder or run folder |
| `systemd-run --user does not work here` | only a warning: steps run without a memory limit |
| `REFUSED: _C build failed` | the CUDA toolkit does not fit the torch of `ROOMTWIN_GSAM_PY`. Set `CUDA_HOME` to a matching version and run `bash video/setup_gsam.sh` |
| cannot open `NotoSansCJK-*.ttc` | `sudo apt install fonts-noto-cjk` |
| EGL or OpenGL error from MuJoCo | NVIDIA driver or `libegl1` is missing. Test: `MUJOCO_GL=egl <python> -c "import mujoco; mujoco.GLContext(64, 64)"` |

## Video and scan

| what you see | cause and fix |
|---|---|
| `video rotation ...: ... portrait phone video` | film with the phone upright. Re-encoded videos often lose the rotation tag; use the original file |
| `COVERAGE_WARNING.txt`, many seconds "out" in `scan_report.json` | the camera path broke, mostly at a turn on the spot, a fast pan, or a blank wall. Film again, walking while turning. More keyframes (`--set keyframes=800`) in a new work folder may help; that is a guess, not a tested cure |
| `focal differs > 15 %` | zoomed or cropped video. Film with the 1x lens or set `--set focal=<px>` |
| CUDA out of memory in `depth` | about 28 GB is needed for 1080p with the default window of 32 frames. On a smaller or shared GPU: `--set depth_window=4 --set depth_overlap=2` used 12 GB in the smoke test (less context between frames; the effect on quality was not measured). 4K video was never tried |
| `gsam: no .../atoms.npz` | a part was killed, mostly by the memory limit. See the log and `journalctl --user`, then `--set mem_gsam=40G` and run again |
| first `focal` step is very slow | 3.5 GB of weights are read from disk; the next call is faster |

## Stage 1

| what you see | cause and fix |
|---|---|
| exit code 10 | not an error: the driver stopped before the paid part. Add `--paid` |
| `do not close into a room outline`, `no ceiling points` | the video does not show all walls up to the ceiling. Film the whole room |
| Codex limit or login error | log in again or wait for the limit, then run the same command. Finished answers are kept |
| stopped at `T3_PREP_CAP` | raise it in the stage-1 `settings.env` and run again |

## Harness

| what you see | cause and fix |
|---|---|
| file `STOPPED` | a limit was reached (calls or time). Raise it in `settings.env`, then `bash launch.sh` |
| file `DIED` | an error. It holds the end of the log; the whole log is `logs/run_NN.log` |
| `meshes are on but OPENAI_API_KEY is not in ...` | fill in `.env`, or set `HARNESS_MESH=off` and `HARNESS_PROPS=off` in `settings.env` |
| refuses to download DINOv3 | put the weights into `<LITEREALITY_WEIGHTS>/dinov3` ([INSTALL.md](INSTALL.md#trellis2-optional)) |
| P4 takes very long | Blender found no usable GPU and renders on the CPU without an error. Check `ROOMTWIN_GPU` and the driver |
| walls and floor have one plain colour | the texture folder is empty (`bash setup.sh textures`) |
| `sub-scene job ... failed` in the log | the physics tests of an object crashed. The loop goes on without them, so read these lines before you trust P3 |
| an object is missing | see the object table in `LOOP_REPORT.md`; it gives the reason |

`visuals` stops with `no room/build/...`: the harness has not finished a settled room yet.

## Stop a run

Use Ctrl-C in the terminal of the run. For a run in the background, stop only its own process ids. Stage 1 writes them to
`s1/_logs/chain/step.pid` and `launch.pid` (stop them in this order). Then start again with the same command.
