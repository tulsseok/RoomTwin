#!/usr/bin/env bash
# The run's own frame-set-A G-SAM input (0 calls, copy + checks): <dst>/<scene>/{scannet/mc_adapter_meta.json, scannet/output/mask_gsam/,
# gsam/reconcile/detections_full.json} from <src>/<scene> (stage1/run/build_gsam_all_pro2.sh; photo-only GroundingDINO + SAM).
# Checks: meta new_to_src / jpg_wh = frame ids / photo size regenerated from the frame-set-A copy (mc_adapter.src_ids); with
# T3_GSAM_RECORD_DIR set also meta sha256 = <T3_GSAM_RECORD_DIR>/<scene>/gsam_doorwin/config_masks.json adapter_meta_sha256.
# usage: make_gsam_copy.sh <src root> <dst root> <scene> <A copy> <code tree>
set -euo pipefail
SRC=$1; DST=$2; SC=$3; A=$4; CT=$5
[ -e "$DST/$SC" ] && { echo "REFUSED: $DST/$SC exists"; exit 3; }
mkdir -p "$DST/$SC/scannet/output" "$DST/$SC/gsam/reconcile"
cp -a "$SRC/$SC/scannet/mc_adapter_meta.json" "$DST/$SC/scannet/"
cp -a "$SRC/$SC/scannet/output/mask_gsam" "$DST/$SC/scannet/output/"
cp -a "$SRC/$SC/gsam/reconcile/detections_full.json" "$DST/$SC/gsam/reconcile/"
REC=${T3_GSAM_RECORD_DIR:-/nonexistent}/$SC/gsam_doorwin/config_masks.json   # optional record of an earlier copy
got=$(sha256sum < "$DST/$SC/scannet/mc_adapter_meta.json" | cut -c1-64)
if [ -f "$REC" ]; then
  want=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["adapter_meta_sha256"])' "$REC")
  [ "$got" = "$want" ] || { echo "FAIL: meta sha256 $got != record $want"; exit 4; }
  RECNOTE="(= record)"
else
  RECNOTE="(no earlier record to compare)"
fi
"${T3_PYV:-${ROOMTWIN_PY:-python3}}" -I -c '
import sys, json; from pathlib import Path; from PIL import Image
sys.path.insert(0, sys.argv[3] + "/stage1/audit_masks"); import mc_adapter as M
A = Path(sys.argv[2]); m = json.load(open(sys.argv[1])); ids = M.src_ids(A)
sz = {Image.open(A / f"frame_{f:05d}.jpg").size for f in ids}
ok = ids == m["new_to_src"] and sz == {tuple(m["jpg_wh"])}
print("meta read fields regenerated from the frame-set-A copy: new_to_src", ids == m["new_to_src"], len(ids), "jpg_wh", sz == {tuple(m["jpg_wh"])})
sys.exit(0 if ok else 4)' "$DST/$SC/scannet/mc_adapter_meta.json" "$A" "$CT"
n=$(ls "$DST/$SC/scannet/output/mask_gsam" | wc -l)
echo "G-SAM copy OK: $DST/$SC meta sha256 ${got:0:8} $RECNOTE, masks $n, detections sha256 $(sha256sum < "$DST/$SC/gsam/reconcile/detections_full.json" | cut -c1-8)"
