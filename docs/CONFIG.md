# Configuration

| file | made from | content | git |
|---|---|---|---|
| `config.env` | `config.example.env` | paths of your tools, GPU, run folder | ignored |
| `.env` | `.env.example` | `OPENAI_API_KEY` only | ignored |
| `<work>/run_video.json` | the command line | values of one video | in your work folder |
| `<run>/settings.env` | templates in `video/` | models, call limits, time limits of one run | in the run folder |

**Never commit** `config.env`, `.env`, run folders, scans or videos. Before you publish a fork, look at `git status --ignored`.

## `config.env`

Plain `KEY=value` lines. A variable that is already exported in your shell wins. `ROOMTWIN_CONFIG=<file>` uses another file.

| key | meaning | when unset |
|---|---|---|
| `ROOMTWIN_RUNS` | folder for run folders | `<repo>/runs` |
| `ROOMTWIN_PY` | main Python (3.12) | the Python that runs the driver |
| `ROOMTWIN_GPU` | GPU index for every GPU step | `0` |
| `ROOMTWIN_MIN_FREE_GB` | warn when the disk has less free space | `20` |
| `ROOMTWIN_DEPTH_PY` | Python with Depth Pro 2 | error naming the key |
| `ROOMTWIN_DEPTH_TORCH_HOME` | its `TORCH_HOME` (holds `hub/checkpoints/depthpro2-*.pt`) | `~/.cache/torch` |
| `ROOMTWIN_GSAM_PY` | Python for Grounded-SAM | error |
| `GROUNDED_SAM_ROOT` | clone of Grounded-Segment-Anything (made by `video/setup_gsam.sh` when absent) | error |
| `GROUNDED_SAM_CKPT` | file `sam_vit_h_4b8939.pth` | error |
| `GROUNDING_DINO_CKPT` | file `groundingdino_swint_ogc.pth` | error |
| `ROOMTWIN_BOXES_PY` | Python with torch and PyTorch3D | error |
| `MC_DIR` | clone of MaskClustering | error |
| `CUBIFY_ROOT` | clone of ml-cubifyanything | error |
| `CUTR_CKPT` | file `cutr_rgbd.pth` | error |
| `ROOMTWIN_MUJOCO_PY` | Python with MuJoCo | error |
| `BLENDER_BIN` | Blender 5.x | `blender` on `PATH` |
| `LITEREALITY_TEXCACHE` | folder with Poly Haven textures | `~/.litereality_texcache` |
| `ROOMTWIN_CODEX_HOME` | Codex home for the agent calls | your own login, `~/.codex` |
| `LITEREALITY_TRELLIS_PYTHON`, `TRELLIS_ROOT`, `LITEREALITY_WEIGHTS` | TRELLIS.2 Python, clone, weights folder. Set all three or none | meshes and small props off |
| `LITEREALITY_DINOV3` | local DINOv3 folder | `<LITEREALITY_WEIGHTS>/dinov3` |

The error comes when a step needs the tool, not before. `python3 video/run_video.py --check` shows everything at once.

## `.env`

`OPENAI_API_KEY`: used by the image API for reference images of generated meshes. Not needed when meshes are off. The harness launcher reads it, does not
print it, and the code removes API keys from the environment of every Codex call, so agent calls run on the Codex login.

## Command line of `run_video.py`

| option | meaning |
|---|---|
| `--check` | list tools as found / missing |
| `--video`, `--scene` | needed on the first call |
| `--from`, `--to`, `--only` | choose steps |
| `--list`, `--plan` | show finished steps; print the commands without running them. Both need `<work>`; on a new folder also `--video` and `--scene` (`--plan` reads the real video file) |
| `--paid` | allow the Codex calls of stage 1. The harness is never started by the driver |
| `--set key=value` | change a stored value (below) or a `HARNESS_*` setting. Set `HARNESS_*` before step 13 writes its settings file; after that, edit `<run>/settings.env` |

Exit code: 0 done, 10 stopped before a paid part, 64 wrong arguments, other = failed (the message names the log).

| `--set` key | default | meaning |
|---|---|---|
| `keyframes` | 500 | number of keyframes |
| `focal` | empty | focal length in pixels; empty = estimated |
| `focal_n` | 8 | keyframes used for that estimate |
| `gpu` | empty | GPU of this work folder; empty = `ROOMTWIN_GPU` |
| `colmap_threads`, `nb` | 8, 15 | COLMAP threads; neighbours in matching |
| `min_share` | 0.9 | share of keyframes in one model below which more frames are added |
| `depth_window`, `depth_overlap` | 32, 8 | frames the depth network sees together, and shared by two groups. Smaller = less GPU memory |
| `mem_colmap`, `mem_map`, `mem_pro2`, `mem_scan`, `mem_pack`, `mem_blender` | 16, 12, 20, 16, 16, 16 | memory limits in GB |
| `mem_gsam` | `32G` | memory limit of masks and clustering (with the letter G) |
| `judge_anchors`, `judge_offset` | 10, 2 | areas of the final judge; photos before and after each |
| `s1_run`, `s1_settings`, `harness_run`, `harness_settings`, `harness_label`, `harness_launch_template` | empty / `harness` / template | other places for the run folders and files |
| `room_xml`, `room_qpos` | empty | show another `scene.xml` and its settled positions in step 14 |

## Harness settings (`<harness run>/settings.env`)

Template with comments: [`video/settings_template.env`](../video/settings_template.env). These decide cost, time and safety:

| key | default | meaning |
|---|---|---|
| `HARNESS_AGENT_MODEL`, `HARNESS_AGENT_EFFORT` | `gpt-6.2-sol`, `medium` | model of all agents in the loop |
| `HARNESS_JUDGE_MODEL`, `HARNESS_JUDGE_EFFORT` | `gpt-6.2-sol`, `medium` | model of the final judge |
| `HARNESS_AGENT_CALLS_MAX` | 150 | limit of agent calls over all starts of the run; the loop stops there |
| `HARNESS_AGENT_PARALLEL` | 4 | agents at the same time |
| `HARNESS_AGENT_TIMEOUT_S`, `HARNESS_BUILDER_TIMEOUT_S`, `HARNESS_PROGRAM_TIMEOUT_S` | 900, 1800, 300 | time limits: one call, one building session, one object program |
| `HARNESS_BUILDER_SANDBOX` | `danger-full-access` | [rights of the coding agent](#agent-rights) |
| `HARNESS_ARM` | `unit` | one session per group of objects; `perobject` = one per object, many more calls |
| `HARNESS_BUILDER_REVIEWS` | 1 | looks at its own renders per session |
| `HARNESS_ROUNDS_MAX`, `HARNESS_FIX_MAX_PER_ROUND` | 2, 6 | repair rounds; repairs per round |
| `HARNESS_WALL_TARGET_S`, `HARNESS_WALL_CAP_S` | 14400, 21600 | no new round after the first; hard stop at the second |
| `HARNESS_MESH`, `HARNESS_MESH_MAX` | on when TRELLIS.2 is configured, 8 | generated meshes (paid images) |
| `HARNESS_PROPS`, `HARNESS_PROPS_MAX` | same, 20 | small props, one paid image each; needs `HARNESS_MESH=on` |
| `HARNESS_IMAGE_MODEL` | `gpt-image-2` | image model |
| `HARNESS_P3_BUDGET_S`, `HARNESS_P3_WORKERS` | 3600, 4 | time and processes of one physics pass |
| `HARNESS_RENDER_WH`, `HARNESS_RENDER_SAMPLES`, `HARNESS_FIT_SAMPLES` | 640x480, 64, 32 | size and quality of the Blender renders |

When the loop stops at a limit, raise the limit in `<run>/settings.env` and run `bash launch.sh` again.

### Agent rights

The builder is a coding agent: it writes and runs Python. With `danger-full-access`, Codex does not restrict it. It has the rights of your user account,
can read `.env` and every other file of yours, and can use the network. In our runs builder sessions did read files outside their own folder.
`HARNESS_BUILDER_SANDBOX=workspace-write` limits writing to the agent's folder. The code accepts this value, but **we have not tested** whether
MuJoCo rendering works inside that sandbox. Safer: a separate user account, a container or a virtual machine without your private files.

Text that is visible in the photos reaches the agents as well. Treat a video from someone else as untrusted input.

## Stage-1 settings (`<stage-1 run>/settings.env`)

Template with comments: [`video/settings_stage1_template.env`](../video/settings_stage1_template.env).

| key | default | meaning |
|---|---|---|
| `T3_PREP_CAP` | 110 | most Codex calls of part g |
| `LR_CODEX_MODEL`, `LR_CODEX_EFFORT` | `gpt-6.1-sol`, `high` | model of the object questions |
| `LR_CODEX_LAYOUT_MODEL`, `LR_CODEX_LAYOUT_EFFORT` | `gpt-6.1-terra`, `high` | model of the layout and merge questions |
| `T3_RP_DIR`, `T3_DOORWIN` | empty | extra input from an iPhone RoomPlan scan; leave empty for a plain video |

The other keys are paths that the driver fills in.
