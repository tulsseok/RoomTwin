#!/bin/bash
# setup.sh - installs everything RoomTwin needs into one folder and writes config.env.
#   bash setup.sh                 all required parts (about 30 GB, half an hour plus downloads)
#   bash setup.sh depth gsam      only these parts
#   bash setup.sh trellis         optional: generated meshes and small props (about 25 GB more)
# Parts: main depth gsam boxes mujoco blender textures config | trellis
# A finished part is skipped, so after an error run the same command again. FORCE=1 repeats a part.
# Settings: TOOLS=<folder> (default ./third_party)   YES=1 (do not ask)   CUDA_HOME=<CUDA 12.x toolkit>
set -euo pipefail
REPO=$(cd "$(dirname "$0")" && pwd -P); TOOLS=$(readlink -m "${TOOLS:-$REPO/third_party}")
ALL=(main depth gsam boxes mujoco blender textures config); PARTS=("$@"); [ $# -gt 0 ] || PARTS=("${ALL[@]}")
TORCH=https://download.pytorch.org/whl; CKPT=$TOOLS/checkpoints
case "$REPO$TOOLS" in *" "*) echo "A path with spaces does not work: $REPO, $TOOLS"; exit 2 ;; esac
for p in "${PARTS[@]}"; do case " ${ALL[*]} trellis " in *" $p "*) ;; *) echo "unknown part: $p (parts: ${ALL[*]} trellis)"; exit 2 ;; esac; done

# ---- checks ----
miss=(); for c in git curl ffmpeg ffprobe colmap gcc g++ tar xz; do command -v $c > /dev/null || miss+=("$c"); done
[ -f /usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc ] || miss+=(fonts-noto-cjk); [ -f /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf ] || miss+=(fonts-dejavu-core)
if [ ${#miss[@]} -gt 0 ]; then
  echo "Missing on this machine: ${miss[*]}"; echo "Install the system packages first, then run this script again:"
  echo "  sudo apt install git curl xz-utils ffmpeg colmap build-essential fonts-dejavu-core fonts-noto-cjk libegl1 libgl1 libsm6 libice6 libxext6 libxi6 libxrender1 libxfixes3 libxkbcommon0"; exit 2
fi
command -v nvidia-smi > /dev/null || { echo "No NVIDIA driver found (nvidia-smi)."; exit 2; }
cuda() {  # finds the CUDA 12 toolkit that builds two small extensions
  local d; for d in "${CUDA_HOME:-}" /usr/local/cuda /usr/local/cuda-12.8 /usr/local/cuda-12.* "$(dirname "$(dirname "$(readlink -f "$(command -v nvcc || echo /x/x)")")")"; do
    [ -n "$d" ] && [ -x "$d/bin/nvcc" ] && "$d/bin/nvcc" --version | grep -q "release 12\." && { export CUDA_HOME=$d; echo "CUDA toolkit: $d"; return; }; done
  echo "CUDA toolkit 12.x not found. Install 12.8 (https://developer.nvidia.com/cuda-12-8-0-download-archive), or set CUDA_HOME."; exit 2; }
for p in "${PARTS[@]}"; do case $p in gsam|boxes|trellis) cuda; break ;; esac; done
if [ "${YES:-0}" != 1 ]; then
  echo "This downloads third-party code and weights into $TOOLS."
  echo "The Depth Pro 2 and CuTR weights are for non-commercial research only (THIRD_PARTY.md lists all licences)."
  read -r -p "Continue? [y/N] " a; [[ "$a" =~ ^[Yy] ]] || exit 1
fi
mkdir -p "$TOOLS/envs" "$CKPT" "$TOOLS/.done"
if ! command -v uv > /dev/null; then echo "== uv (Python package manager) -> $TOOLS/bin"; curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$TOOLS/bin" UV_NO_MODIFY_PATH=1 sh > /dev/null; export PATH="$TOOLS/bin:$PATH"; fi

# ---- helpers ----
env_() { [ -x "$TOOLS/envs/$1/bin/python" ] || uv venv -q --python "$2" "$TOOLS/envs/$1"; P=$TOOLS/envs/$1/bin/python; }   # <name> <python version>: sets P
pip_() { uv pip install -q --python "$P" "$@"; }
get() { [ -s "$2" ] || { echo "   download $(basename "$2")"; curl -fL --retry 3 -C - -# -o "$2.part" "$1"; mv "$2.part" "$2"; }; }                      # <url> <file>
clone() { [ -d "$2/.git" ] || git clone -q "$1" "$2"; git -C "$2" checkout -q "$3"; }                                                                  # <url> <dir> <commit>
key() {  # <KEY> <value>: writes the key into config.env; a value you set yourself is kept
  local f=$REPO/config.env; [ -f "$f" ] || cp "$REPO/config.example.env" "$f"
  if grep -qE "^$1=" "$f" && ! grep -qE "^$1=(/path/to/.*)?$" "$f"; then return; fi
  if grep -qE "^#?$1=" "$f"; then sed -i -E "0,/^#?$1=.*/s||$1=$2|" "$f"; else echo "$1=$2" >> "$f"; fi; }

# ---- parts ----
main() { env_ main 3.12
  pip_ numpy==2.5.0 scipy==1.18.0 pillow==12.2.0 opencv-python==4.13.0.92 open3d==0.19.0 matplotlib==3.11.0 networkx==3.6.1 pydantic==2.13.4 \
    pydantic-settings==2.14.2 python-dotenv==1.2.2 rich==15.0.0 tqdm==4.68.3 trimesh==4.12.2 scikit-learn==1.9.0 openai==2.45.0
  key ROOMTWIN_PY "$P"; }
depth() { clone https://github.com/apple-aiml-research/ml-depth-pro-2.git "$TOOLS/ml-depth-pro-2" aa389cbb; env_ depth 3.11
  pip_ torch==2.8.0 torchvision==0.23.0 --index-url $TORCH/cu128; pip_ timm==1.0.31 -e "$TOOLS/ml-depth-pro-2"
  echo "   weights (3.6 GB)"; TORCH_HOME=$TOOLS/depth_weights "$P" -I -c 'from depth_pro_2.model import create_model_and_transforms as c; c("depthpro2-h", "cpu", None)'
  key ROOMTWIN_DEPTH_PY "$P"; key ROOMTWIN_DEPTH_TORCH_HOME "$TOOLS/depth_weights"; }
gsam() { env_ gsam 3.10
  pip_ torch==2.9.1 torchvision==0.24.1 --index-url $TORCH/cu128
  pip_ transformers==4.57.6 timm==1.0.28 supervision==0.30.0 pycocotools==2.0.11 addict==2.4.0 yapf==0.43.0 numpy==2.2.6 scipy==1.15.3 opencv-python \
    pillow==12.2.0 huggingface_hub==0.36.2 setuptools
  get https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth "$CKPT/groundingdino_swint_ogc.pth"
  get https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth "$CKPT/sam_vit_h_4b8939.pth"
  key ROOMTWIN_GSAM_PY "$P"; key GROUNDED_SAM_ROOT "$TOOLS/Grounded-Segment-Anything"; key GROUNDED_SAM_CKPT "$CKPT/sam_vit_h_4b8939.pth"
  key GROUNDING_DINO_CKPT "$CKPT/groundingdino_swint_ogc.pth"
  bash "$REPO/video/setup_gsam.sh"
  "$P" -c '
from huggingface_hub import snapshot_download as d
k = dict(allow_patterns=["*.json", "*.txt", "model.safetensors"])
try: d("bert-base-uncased", local_files_only=True, **k)      # already in the cache: no network
except Exception: d("bert-base-uncased", **k)'; }
boxes() { env_ boxes 3.10
  pip_ torch==2.10.0 torchvision==0.25.0 --index-url $TORCH/cu128
  pip_ numpy==2.2.6 scipy==1.15.3 open3d==0.19.0 opencv-python-headless scikit-learn==1.7.2 networkx==3.4.2 timm==1.0.28 tqdm pillow==12.2.0 \
    matplotlib==3.10.9 tifffile webdataset iopath ninja setuptools wheel
  echo "   building PyTorch3D (a few minutes)"
  FORCE_CUDA=1 pip_ --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47"
  clone https://github.com/PKU-EPIC/MaskClustering.git "$TOOLS/MaskClustering" eb2d41c
  clone https://github.com/apple/ml-cubifyanything.git "$TOOLS/ml-cubifyanything" 0808123
  get https://ml-site.cdn-apple.com/models/cutr/cutr_rgbd.pth "$CKPT/cutr_rgbd.pth"
  key ROOMTWIN_BOXES_PY "$P"; key MC_DIR "$TOOLS/MaskClustering"; key CUBIFY_ROOT "$TOOLS/ml-cubifyanything"; key CUTR_CKPT "$CKPT/cutr_rgbd.pth"; }
mujoco() { env_ mujoco 3.13
  pip_ mujoco==4.0.1 numpy==2.5.5 scipy==1.18.1 trimesh==5.2.2 pillow==13.0.0 scikit-image==0.26.0 coacd==1.0.14 tetgen==0.8.4 fast-simplification==0.2.0 \
    networkx==3.7 rtree==1.4.1
  MUJOCO_GL=egl "$P" -c 'import mujoco; mujoco.GLContext(64, 64)' || { echo "MuJoCo cannot render without a screen: install libegl1 and check the NVIDIA driver"; return 1; }
  key ROOMTWIN_MUJOCO_PY "$P"; }
blender() { local d=$TOOLS/blender-5.1.2-linux-x64
  if [ ! -x "$d/blender" ]; then get https://download.blender.org/release/Blender5.1/blender-5.1.2-linux-x64.tar.xz "$TOOLS/blender.tar.xz"; tar -xJf "$TOOLS/blender.tar.xz" -C "$TOOLS"; rm "$TOOLS/blender.tar.xz"; fi
  "$d/blender" -b --version | head -1; key BLENDER_BIN "$d/blender"; }
textures() { local out=$TOOLS/textures s url f; mkdir -p "$out"   # wall / floor / ceiling textures from Poly Haven (CC0)
  for s in brick_wall_10 beige_wall_001 white_plaster_02 white_stucco concrete_wall_001 smooth_concrete_floor concrete_floor_worn_001 ceiling_interior wooden_panels \
    oak_wood_planks plank_flooring laminate_floor_02 grey_tiles large_grey_tiles floor_tiles_08 terrazzo_tiles marble_mosaic_tiles linoleum_brown dirty_carpet \
    rubber_tiles corrugated_iron; do
    curl -fsS --retry 3 -A roomtwin-setup "https://api.polyhaven.com/files/$s" | python3 -c "import json, sys; d = json.load(sys.stdin); [print(d[m]['1k']['jpg']['url']) for m in ('Diffuse', 'Rough', 'nor_gl')]" > "$out/.urls"
    while read -r url; do f="$out/$(printf %s "$url" | sha1sum | cut -c1-16)_${url##*/}"; [ -s "$f" ] || curl -fsS --retry 3 -A roomtwin-setup -o "$f" "$url"; done < "$out/.urls"
  done; rm -f "$out/.urls"; key LITEREALITY_TEXCACHE "$out"; }
config() { key ROOMTWIN_RUNS "$REPO/runs"; [ -f "$REPO/.env" ] || cp "$REPO/.env.example" "$REPO/.env"; }
trellis() { local w=$TOOLS/trellis_weights hf; mkdir -p "$w/hub"
  [ -d "$TOOLS/TRELLIS.2/.git" ] || git clone -q --recursive https://github.com/microsoft/TRELLIS.2.git "$TOOLS/TRELLIS.2"
  git -C "$TOOLS/TRELLIS.2" checkout -q 75fbf018; git -C "$TOOLS/TRELLIS.2" submodule -q update --init --recursive
  env_ trellis 3.10; pip_ pip setuptools wheel huggingface_hub torch==2.6.0 torchvision==0.21.0 --index-url $TORCH/cu124 --extra-index-url https://pypi.org/simple
  ( set +eu; . "$TOOLS/envs/trellis/bin/activate"; cd "$TOOLS/TRELLIS.2"; . ./setup.sh --basic --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm )
  pip_ xformers==0.0.29.post3 --index-url $TORCH/cu124; pip_ transformers==4.57.5
  "$P" -c 'import torch, nvdiffrast, cumesh, o_voxel, flex_gemm, xformers' || { echo "a TRELLIS.2 extension did not build (see the output above)"; return 1; }
  hf=$TOOLS/envs/trellis/bin/hf
  HF_HUB_CACHE=$w/hub "$hf" download microsoft/TRELLIS.2-4B > /dev/null; HF_HUB_CACHE=$w/hub "$hf" download microsoft/TRELLIS-image-large --include "ckpts/ss_dec_conv3d_16l8_fp16.*" > /dev/null
  "$hf" download IDEA-Research/grounding-dino-tiny > /dev/null
  "$hf" download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir "$w/dinov3" > /dev/null || {
    echo "DINOv3 needs your consent: accept its licence on https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m, run  $hf auth login  and start this part again"; return 1; }
  key LITEREALITY_TRELLIS_PYTHON "$P"; key TRELLIS_ROOT "$TOOLS/TRELLIS.2"; key LITEREALITY_WEIGHTS "$w"
  echo "   put your OpenAI API key into $REPO/.env (reference images are paid)"; }

# ---- run ----
i=0
for p in "${PARTS[@]}"; do i=$((i + 1))
  if [ -f "$TOOLS/.done/$p" ] && [ -f "$REPO/config.env" ] && [ "${FORCE:-0}" != 1 ]; then echo "[$i/${#PARTS[@]}] $p: already done"; continue; fi
  echo "[$i/${#PARTS[@]}] $p ($(date +%H:%M))"; rc=0
  ( set -euo pipefail; "$p" ) & wait $! || rc=$?
  [ $rc = 0 ] || { echo "FAILED: $p. Fix the message above and run the same command again (finished parts are skipped)."; exit $rc; }
  touch "$TOOLS/.done/$p"
done
command -v codex > /dev/null || echo "Still to do: the Codex CLI (needs Node.js):  npm install -g @openai/codex && codex login"
echo; echo "Done. Next:  python3 video/run_video.py --check"
