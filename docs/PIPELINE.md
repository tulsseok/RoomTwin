# Pipeline

`video/run_video.py` runs 14 steps. `<work>` is the folder you give it, `<scene>` the name (`<Word>_<id>`, for example `Room_0001`).
A step is skipped when its proof file exists; delete the outputs of a step to run it again. Logs: `<work>/logs/<NN>_<step>.log`.
No step contains the name or the coordinates of a room.

## Steps and files handed over

| # | step | script | proof file (in `<work>/`) | read by |
|---|---|---|---|---|
| 1 | decode | ffmpeg | `video_meta.json`, `frames_all/f_NNNNN.jpg` | select, map, depth, scan |
| 2 | select | `video/select_frames.py` | `select.json`, `colmap/keyframes.txt` | focal ... scan |
| 3 | focal | `video/focal_pro2.py` | `focal.json` | features, map |
| 4 | features | `video/run_colmap.sh` | `colmap/features.done` | map |
| 5 | map | `video/run_colmap_keyframes.sh`, `coverage.py`, `densify_keyframes.py` | `map.json`, `coverage.json`, perhaps `COVERAGE_WARNING.txt` | scan |
| 6 | depth | `video/infer_pro2_video.py` | `pro2_raw/inv_NNNNN.npy`, `pro2_raw/meta.json` | scan |
| 7 | scan | `video/build_scan.py`, `bridge_models.py` | `scan/<scene>__ALL/metadata.json`, `scan/<scene>__A`, `scan_report/` | all later steps |
| 8 | cloud | `stage1/run/pro2_cloud.py` | `gsam_cloud_pro2.pcd` | gsam |
| 9 | gsam | `video/setup_gsam.sh`, `stage1/run/build_gsam_all_pro2.sh` | `gsam/<scene>/gsam/atoms.npz` | stage1, pack |
| 10 | stage1 | `stage1/run/launch_stage1.sh` | `inventory_list.json` in the stage-1 run folder | pack |
| 11 | pack | `video/make_pack.py` | `pack/stage1_pack/pack.json`, `pack/cameras.json`, `pack/room_frame.json` | harness, visuals |
| 12 | judge | `tools/visual_judge.py` (frame choice only) | `judge_frames/frames.json` | harness, final judge |
| 13 | harness | `harness/orchestrate/loop.py`, started by you | `launch.sh` in the harness run folder | visuals |
| 14 | visuals | `video/orbit_render.py`, `video/walk/` | `video/abc.mp4`, `video/walk_photo_mujoco_blender.mp4`, `video/objcheck/` | you |

Run folders: `<ROOMTWIN_RUNS>/<work name>_<scene>_stage1` and `..._harness`, in lower case.

## Video to scan (steps 1-8)

- Frames are kept when they are sharp and differ from the last kept one. 500 keyframes are spread over them.
- COLMAP gets one fixed focal length, the median of what Depth Pro 2 estimates on 8 keyframes.
- When fewer than 90 % of the keyframes end up in one COLMAP model, more frames are added around the gaps and the mapping runs again. Models that
  are still separate are joined in step 7 through frame pairs close in time; frames in no model are lost and listed in
  `scan_report/scan_report.json`.
- The scale comes from comparing COLMAP depth with Depth Pro 2 depth, and gravity from the floor plane. Both are estimates.
- `<scene>__ALL` holds every placed frame. `<scene>__A` leaves out runs of frames whose pose contradicts the depth of the other frames. The
  harness and the judge use `__A`; stage 1 uses `__ALL`.
- Scan folder format (as in LiteReality-Agent): `frame_NNNNN.jpg`, `frame_NNNNN.json` (camera to world, OpenGL axes, Y up, metres; intrinsics),
  `depth_NNNNN.png` (millimetres), `conf_NNNNN.png`.

## Stage 1 (step 10)

| part | what it does | paid |
|---|---|---|
| c0, c1 | inputs, point cloud with Z up | |
| c2, c3 | CuTR boxes per frame, fused into 3D boxes | |
| c4 | glass and structure points from the masks; reasons to drop a box | |
| c5a | photo evidence per box | |
| c6 | walls, floor, ceiling and the closed room outline | |
| c7 | doors, windows and holes from masks | |
| **c5b** | is this box a real object, and what is it? One Codex call per batch, at most one retry each | Codex |
| c5c, c8 | apply the answers, assemble the first list | |
| **g** | names, pairs, counts, openings; build the final list. At most `T3_PREP_CAP` calls | Codex |

The free parts run first ("DRY"). The number of c5b calls is known and printed before anything is paid.

## Harness (step 13)

`harness/orchestrate/loop.py` owns the order, the gates and the state. All facts live in one file, `room/state.json`; every change is a
patch by a named role, and every version is kept in `room/state_history/`. Agents never write the state: they answer in a fixed JSON form or
write a program in their own folder, and code checks it first.

| stage | detail |
|---|---|
| P0 | reads `pack.json`; objects get ids. The small-prop detector (GroundingDINO + SAM) starts in the background when meshes are on |
| P1 | measures every object from its own points and rays; planner agent makes groups and asks for missing or doubtful boxes |
| P2 | a coding agent per group writes a small geometry program per object and may look at one render of its work. Code compiles it to MJCF, makes colliders (CoACD) and joints. Optional: reference image (image API) and mesh (TRELLIS.2) |
| gate | P4 must refuse to run before P3 has settled this version |
| P3 | the room runs in MuJoCo: settle, pull and push tests, test of support relations. The outcome decides what is fixed, free or hinged |
| P4 | light powers and colours are fitted to photos with Blender Cycles; a material agent picks a texture class for each wall, floor and ceiling; the result is written back into the MJCF |
| P5 | walk through the photo cameras, compare, write repair requests to the stage that caused the problem |

P3-P5 repeat up to `HARNESS_ROUNDS_MAX` times. No new round starts after `HARNESS_WALL_TARGET_S`. The agents do not see the photos that the final
judge uses.

Agent roles (`harness/orchestrate/roles/`): planner, group builder (or builder, one per object), physics tester, material reader. The
photo-checker role file must exist, but the current loop does not call it.

Skills (`harness/skills/`): s1 measuring and small props, s2 parts and MJCF, s3 physics behaviour, s4 colliders, s6 sprung joints, s7 cloth, s8 soft cushions,
s11 light and materials, s12 photo comparison, s14 generated meshes. Each has a `SKILL.md`.

## Harness run folder

```
launch.sh  settings.env  launch.stdout
logs/steps.json            finished stages (a resume starts after the last one)
logs/run_NN.log            log of each start
logs/agent_calls.json      number of agent calls so far
room/state.json            the room: objects, relations, lights
room/source/               programs, shell, lights, meshes
room/build/v<N>/mjcf/      physics output: scene.xml for MuJoCo and its assets
room/build/v<N>/blend/     output to look at: Blender renders of the same room
room/evidence/             measurements, agent answers, physics tests, renders
judge_final/               pairs of photo and render, marked regions
LOOP_REPORT.md  JUDGE_SUMMARY.md
END | STOPPED | DIED       how the last start ended
```

A finished agent answer is stored and never asked again after a resume.
