# Install

`bash setup.sh` does all of this. Read on if you want to know what it does, install one part again, or use tools you already have.

## Before setup.sh

| needed | note |
|---|---|
| Ubuntu packages | the `apt install` line in the [README](../README.md#quick-start). COLMAP without CUDA is enough |
| NVIDIA driver | for CUDA 12.8 packages, 570 or newer |
| CUDA toolkit 12.x | builds two extensions; found in `/usr/local/cuda*` or through `CUDA_HOME` |
| Codex CLI | `npm install -g @openai/codex && codex login`. We used 0.177.4 |

## Parts of setup.sh

```bash
bash setup.sh                      # all required parts
bash setup.sh gsam                 # one part; FORCE=1 repeats a finished one
TOOLS=/big/disk/tools bash setup.sh
```

| part | installs into `third_party/` | keys in `config.env` |
|---|---|---|
| `main` | `envs/main` (Python 3.12) | `ROOMTWIN_PY` |
| `depth` | `envs/depth` (3.11), Depth Pro 2, weights 3.6 GB | `ROOMTWIN_DEPTH_PY`, `ROOMTWIN_DEPTH_TORCH_HOME` |
| `gsam` | `envs/gsam` (3.10), Grounded-Segment-Anything with one compiled extension, weights 3.3 GB | `ROOMTWIN_GSAM_PY`, `GROUNDED_SAM_ROOT`, `GROUNDED_SAM_CKPT`, `GROUNDING_DINO_CKPT` |
| `boxes` | `envs/boxes` (3.10), PyTorch3D compiled from source, MaskClustering, CuTR, weights 0.4 GB | `ROOMTWIN_BOXES_PY`, `MC_DIR`, `CUBIFY_ROOT`, `CUTR_CKPT` |
| `mujoco` | `envs/mujoco` (3.13) | `ROOMTWIN_MUJOCO_PY` |
| `blender` | Blender 5.1.2 | `BLENDER_BIN` |
| `textures` | 21 wall, floor and ceiling textures from Poly Haven | `LITEREALITY_TEXCACHE` |
| `config` | `runs/` as output folder, an empty `.env` | `ROOMTWIN_RUNS` |

**Tools you already have:** put their paths into `config.env` and run only the other parts. `setup.sh` never changes a path you set yourself.
The exact package versions are in `setup.sh`.

## TRELLIS.2 (optional)

Adds generated meshes and small props. It needs 20 GB of free GPU memory, 36 GB of RAM, about 25 GB of disk, and paid reference images.

1. Accept the licence of [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) on its page.
2. `bash setup.sh trellis` (when it asks for a login, run the command it prints and start it again)
3. Put `OPENAI_API_KEY=...` into `.env`.

Two of its libraries are for non-commercial use ([THIRD_PARTY.md](../THIRD_PARTY.md)). This part of the script has not been tested on a clean machine.

## Check

```bash
python3 video/run_video.py --check
bash tests/smoke/smoke.sh room.MOV /tmp/smoke      # every stage once, 10 minutes, nothing paid
```
