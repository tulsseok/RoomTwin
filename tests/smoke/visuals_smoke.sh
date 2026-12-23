#!/bin/bash
# visuals_smoke.sh <work dir of run_video.py> <run dir of the harness> <out> - the scripts of the driver's visuals step with FEW frames
# (the driver itself renders 720 orbit frames x 3 states + every 2nd scan frame; it has no key to shorten that).
set -euo pipefail
W=$1; HR=$2; V=$3; PKG=$(cd "$(dirname "$0")/../../video" && pwd -P); PYV=${ROOMTWIN_PY:?}; MJ=${ROOMTWIN_MUJOCO_PY:?}; BL=${BLENDER_BIN:?}; mkdir -p "$V"; N=${N:-4}
t() { local a=$(date +%s.%N); "${@:2}" >> "$V/log.txt" 2>&1 || { echo "FAIL $1"; tail -5 "$V/log.txt"; exit 1; }; printf '  ok %-34s %5.1f s\n' "$1" "$(echo "$(date +%s.%N) - $a" | bc)"; }
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=${ROOMTWIN_GPU:-0}
v=$(ls -d "$HR"/room/build/v[0-9]* | sed 's/.*v//' | sort -n | tail -1); XML=$HR/room/build/v$v/mjcf/scene.xml; Q=$HR/room/evidence/tests/_room/settled_qpos.v$v.npy
SEC=$(python3 -c "print(($N+0.5)/30)"); O="--seconds $SEC --wh 320x180 --samples 2 --max-points 200000"
t a_points_render "$BL" -b -P "$PKG/orbit_render.py" -- --out "$V/a_points" --cam "$V/cam_orbit.json" --make-cam --points "$W/scan_report/cloud_xyz.npy" "$W/scan_report/cloud_rgb.npy" --arkit $O
t a_points_mp4 bash "$PKG/make_video.sh" "$V/a_points" "smoke points"
t b_seed_boxes "$PYV" -I "$PKG/seed_boxes.py" "$W/pack/stage1_pack/pack.json" "$V/seed_boxes.json"
t b_seed_render "$BL" -b -P "$PKG/orbit_render.py" -- --out "$V/b_seed" --cam "$V/cam_orbit.json" --boxes "$V/seed_boxes.json" $O
t b_seed_mp4 bash "$PKG/make_video.sh" "$V/b_seed" "smoke seed"
t c_mkrec "$MJ" "$PKG/walk/mkrec.py" "$XML" "$Q" "$V/rec" 45.7
t c_export "$MJ" "$PKG/walk/export_walk.py" "$V/rec"
t c_orbit_path "$PYV" -I "$PKG/walk/orbit_path.py" "$V/cam_orbit.json" "$V/cam_orbit_path.json" "$N"
L=$(python3 -c "import sys,xml.etree.ElementTree as E; print(';'.join(','.join(l.get('pos').split()) for l in E.parse(sys.argv[1]).iter('light') if (l.get('name') or '').startswith('light/ceil')))" "$XML")
export ROOM_LIGHTS=$L KEY_W=130 AMB=0.3
CAM_PATH=$V/cam_orbit_path.json t c_room_render "$BL" -b --factory-startup --python "$PKG/walk/blend_walk.py" -- "$V/rec/blend/job.json" "$V/c_room/frames" 320 180 4
t c_room_mp4 bash "$PKG/make_video.sh" "$V/c_room" "smoke room"
t abc_combine bash "$PKG/make_video.sh" combine "$V/abc.mp4" "$V/a_points/orbit.mp4" "$V/b_seed/orbit.mp4" "$V/c_room/orbit.mp4"
t photo_cams "$PYV" -I "$PKG/walk/photo_cams.py" "$W/pack/cameras.json" "$V/cam_photo.json" "${STEP:-10}"
t photo_mujoco "$MJ" "$PKG/walk/mj_photo.py" "$XML" "$Q" "$V/cam_photo.json" "$V/mjp" 640 360
CAM_C2W_PATH=$V/cam_photo.json t photo_blender "$BL" -b --factory-startup --python "$PKG/walk/blend_walk.py" -- "$V/rec/blend/job.json" "$V/blp" 640 360 4
t photo_compose "$PYV" -I "$PKG/walk/compose.py" cmp "$V/cam_photo.json" "$V/mjp" "$V/blp" "$V/walk_photo_mujoco_blender.mp4"
t object_sheets "$PYV" -I "$PKG/walk/object_sheets.py" "$HR/room/state.json" "$V/cam_photo.json" "$V/mjp" "$V/objcheck" 8
for f in abc.mp4 walk_photo_mujoco_blender.mp4; do test -s "$V/$f" || { echo "FAIL no $f"; exit 1; }; done; ls "$V"/objcheck/sheet_*.jpg > /dev/null
