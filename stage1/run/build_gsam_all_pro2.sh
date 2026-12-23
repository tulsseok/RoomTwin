#!/usr/bin/env bash
# build_gsam_all_pro2.sh - the all-frame Grounded-SAM / MaskClustering evidence of a scan (0 model calls; GroundingDINO, SAM and
# MaskClustering are local nets): convert -> gsam masks -> cluster. Output <E>/gsam = LR_T3_PERSON_MASK and LR_AUDIT_E of the settings file.
#   - the scene points (<E>/scannet/<seq>_vh_clean_2.ply) = the cloud of stage1/run/pro2_cloud.py (Depth Pro 2 depth of the scan);
#   - mc_adapter.py convert needs <A>/pointcloud.pcd, and the scan itself carries none on purpose. So the adapter reads a "view" of the scan at
#     <E>/_src/<scan name> (symlinks of every entry + pointcloud.pcd -> the cloud). The view keeps the scan's dir name because stage 1
#     compares the recorded name with its scan name;
#   - BOXES=<boxes.json> cuts the clusters by prior boxes (RoomPlan); BOXES=none -> run_masks.py cluster --no-boxes (video: no RoomPlan).
# MEM: the cluster step peaked at 11 GB for 217 frames and a cloud of 2.3 million points; longer videos need more (run_video.py: 32G).
# usage: BOXES=<boxes.json|none> [MEM=16G] bash build_gsam_all_pro2.sh <scan dir> <cloud.pcd> <E out dir (new)>
#   pythons, GPU, MaskClustering and checkpoints: config.env (ROOMTWIN_GSAM_PY, ROOMTWIN_BOXES_PY, ROOMTWIN_PY, ROOMTWIN_GPU, MC_DIR, GROUNDED_SAM_*).
set -euo pipefail
A0=$(cd "${1:?pro2 scan copy}" && pwd -P); PCD=$(readlink -f "${2:?pro2 cloud .pcd}"); E=${3:?E out dir}
REPO=$(cd "$(dirname "$0")/../.." && pwd -P); T=$REPO/stage1/audit_masks
. "$REPO/video/common.sh"
need ROOMTWIN_GSAM_PY "Grounded-SAM python"; need ROOMTWIN_BOXES_PY "MaskClustering python"; need MC_DIR "MaskClustering clone"
need GROUNDED_SAM_ROOT "Grounded-SAM clone"; need GROUNDED_SAM_CKPT "SAM ViT-H checkpoint"; need GROUNDING_DINO_CKPT "GroundingDINO checkpoint"
GS=$ROOMTWIN_GSAM_PY; SG=$ROOMTWIN_BOXES_PY; VP=${ROOMTWIN_PY:?set ROOMTWIN_PY in config.env}; BOXES=${BOXES:?boxes.json or none}; MEM=${MEM:-16G}
SEQ=$(basename "$A0" | sed 's/__.*//')
[ -e "$E" ] && { echo "REFUSED: $E exists (never overwritten)"; exit 3; }
[ -f "$PCD" ] || { echo "REFUSED: no cloud $PCD"; exit 3; }
[ -e "$A0/pointcloud.pcd" ] && { echo "REFUSED: $A0 has its own pointcloud.pcd (a sensor / GT cloud?); a Pro2 copy has none"; exit 3; }
head -1 "$PCD" | grep -q "pro2_cloud.py" || { echo "REFUSED: $PCD was not written by stage1/run/pro2_cloud.py"; exit 3; }
export CUDA_VISIBLE_DEVICES=${ROOMTWIN_GPU:-0}
cap "$MEM"; scope() { "${CAP[@]}" "$@"; }
mkdir -p "$E/_src/$(basename "$A0")"; A=$E/_src/$(basename "$A0")
for p in "$A0"/*; do ln -s "$(readlink -f "$p")" "$A/$(basename "$p")"; done
ln -s "$PCD" "$A/pointcloud.pcd"
cd /tmp
echo "== $SEQ convert $(date +%T) (A view = $A)"
scope "$VP" -I "$T/mc_adapter.py" convert "$A" "$E/scannet" --seq "$SEQ"
if [ "$BOXES" = none ]; then BARG=(--no-boxes); else cp -a "$BOXES" "$E/boxes.json"; BARG=(--boxes "$E/boxes.json"); fi
echo "== $SEQ gsam masks $(date +%T)"
scope "$GS" "$T/gsam_masks.py" "$A" "$E/scannet" "$E/gsam" --mask_out "$E/scannet/output/mask_gsam"
echo "== $SEQ cluster $(date +%T) (${BARG[*]})"
scope "$SG" "$T/run_masks.py" cluster "$E/scannet" "$E/gsam" --mask_dir "$E/scannet/output/mask_gsam" --mask_source gsam \
  "${BARG[@]}" --extra_config "$E/gsam/config_masks.json"
echo "== DONE $SEQ $(date +%T): LR_T3_PERSON_MASK=LR_AUDIT_E=$E/gsam"
"$VP" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print("adapter meta:", {k: m[k] for k in ("seq","source","n_frames","jpg_wh","depth_wh","n_points","pcd_header")})' "$E/scannet/mc_adapter_meta.json"
