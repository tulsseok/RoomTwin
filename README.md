# RoomTwin

Turn a phone video of a room into a room you can look at and simulate.

![Video, depth and masks, points, objects, then the room in Blender and in MuJoCo](docs/overview.png)
<sub>Overview</sub>

**Blender** gives the pictures and videos to look at. **MuJoCo** gives the physics: objects rest, collide and open.

## Quick start

**1. System packages** (Ubuntu, NVIDIA GPU, CUDA toolkit 12.x)

```bash
sudo apt install git curl xz-utils ffmpeg colmap build-essential fonts-dejavu-core fonts-noto-cjk \
  libegl1 libgl1 libsm6 libice6 libxext6 libxi6 libxrender1 libxfixes3 libxkbcommon0
npm install -g @openai/codex && codex login        # the agents run on your Codex login
```

**2. Install everything else** (about 30 GB, half an hour plus downloads; environments, code, weights, Blender, `config.env`)

```bash
git clone https://github.com/tulsseok/RoomTwin.git && cd RoomTwin
bash setup.sh
python3 video/run_video.py --check                 # should end with "all required tools found"
```

**3. Film the room.** Phone upright, 1080p. Walk slowly once around the room while you turn, and show every wall up to the ceiling.

**4. Run**

```bash
bash run.sh room.MOV bedroom                       # free part, about 2 hours; stops before anything is paid
bash run.sh room.MOV bedroom --paid                # goes on to the finished room, about 6 hours
```

If it stops, run the same command again: it goes on where it ended.

## Result

Everything is in `runs/bedroom/`:

| | where |
|---|---|
| **Look at it** (Blender) | `work/video/` walkthrough and orbit videos · `room_run/judge_final/` photo next to render |
| **Simulate it** (MuJoCo) | `room_run/room/build/v<N>/mjcf/scene.xml`, highest `N` |
| **Report** | `room_run/LOOP_REPORT.md` what was built and what was left out |

Open the simulation: `third_party/envs/mujoco/bin/python -m mujoco.viewer --mjcf=<path to scene.xml>`

## Good to know

| | |
|---|---|
| GPU / RAM | 28 GB GPU memory and 64 GB RAM. Smaller GPU: see [troubleshooting](docs/TROUBLESHOOTING.md) |
| Cost of one room | about 180 Codex calls, counted against your Codex plan |
| Privacy | the paid part sends photos of the room to OpenAI |
| Safety | the coding agent runs with your full user rights; use a separate account or container, or [change it](docs/CONFIG.md#agent-rights) |
| Small objects | need TRELLIS.2: `bash setup.sh trellis` and an OpenAI API key in `.env` |
| Quick test, nothing paid | `bash tests/smoke/smoke.sh room.MOV /tmp/smoke`, about 10 minutes |

**Limits:** research code, tried end to end on one room so far. Small objects can be missing, and each wall or floor gets a single material.

## How it works

| part | what it does |
|---|---|
| `video/` | picks sharp frames, camera poses (COLMAP), metric depth (Depth Pro 2), masks (Grounded-SAM), scan |
| `stage1/` | finds objects, walls, doors and windows; an agent names them from the photos |
| `harness/` | agents write one program per object; the loop builds the room, tests it in MuJoCo, fits light and colour in Blender, compares with the photos and repairs |

More: [install by hand](docs/INSTALL.md) · [stages and files](docs/PIPELINE.md) · [settings](docs/CONFIG.md) · [troubleshooting](docs/TROUBLESHOOTING.md)

## Credits

Built on [LiteReality-Agent](https://github.com/LiteReality/LiteReality-Agent) ([paper](https://arxiv.org/abs/2610.01863), [BibTeX](citation.bib)); please cite it.
Code: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Some weights that `setup.sh` downloads are for non-commercial research only ([list](THIRD_PARTY.md)).
