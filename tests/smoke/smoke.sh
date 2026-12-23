#!/bin/bash
# smoke.sh - does every pipeline stage start and hand over to the next one? ZERO paid calls (stand-in answers), about 10 minutes.
#   phone video -> 8 s thinned clip -> decode select focal features map depth scan cloud gsam -> stage 1 (real code, stand-in answers) -> pack judge
#   -> harness run folder -> harness P0..P5 (real code, stand-in answers) -> the scripts of the visuals step with a few frames.
# It checks the chain, NOT quality: names come from box sizes, objects are small table-like programs, meshes and small props are off.
# usage: bash tests/smoke/smoke.sh <phone video> <new output folder>      (config.env must be filled in: python3 video/run_video.py --check)
#   env: START (4) SECS (8) FPS (8) = the clip; KEYFRAMES (24) DEPTH_WINDOW (4) OBJECTS (3) SKIP_VISUALS=1
#   The clip must move sideways while it turns (a pure turn on the spot splits the camera solution).
# Resume: the same command again (finished steps are kept). Stop: Ctrl-C, or kill the pid printed first.
set -euo pipefail
MOV=$(readlink -f "${1:?usage: smoke.sh <phone video> <output folder>}"); O=$(readlink -m "${2:?output folder}"); D=$(cd "$(dirname "$0")" && pwd -P); R0=$(cd "$D/../.." && pwd -P)
. "$R0/video/common.sh"
export ROOMTWIN_PY=${ROOMTWIN_PY:-$(command -v python3)} BLENDER_BIN=${BLENDER_BIN:-blender} ROOMTWIN_GPU=${ROOMTWIN_GPU:-0} PYTHONDONTWRITEBYTECODE=1
need ROOMTWIN_MUJOCO_PY "harness"
SC=Smoke_0001; W=$O/work; S1=$O/s1run; HR=$O/harness_run; mkdir -p "$O/in" "$O/bin" "$O/no_seed"
echo "pid $$  output $O"
# 0 calls, enforced: no provider key in the environment, and codex / claude on PATH are stubs that write a file and fail
for v in $(compgen -e | grep -E '^(OPENAI|ANTHROPIC|CODEX|GEMINI|GOOGLE)_' || true); do unset "$v"; done
for t in codex claude; do printf '#!/bin/bash\necho "$(date +%%T) %s" >> "%s/bin/CALLED"\nexit 97\n' $t "$O" > "$O/bin/$t"; chmod +x "$O/bin/$t"; done
export PATH="$O/bin:$PATH"; T0=$(date +%s); : > "$O/table.txt"
row() { printf '%-28s %-6s %5s s  %s\n' "$1" "$2" "$3" "$4" | tee -a "$O/table.txt"; }
st() {  # <name> <the file that proves the hand-over> <cmd...>
  local n=$1 f=$2 t rc=0; t=$(date +%s); shift 2; "$@" > "$O/log_$n.txt" 2>&1 || rc=$?
  if [ $rc -ne 0 ] || ! compgen -G "$f" > /dev/null; then row "$n" FAIL $(( $(date +%s) - t )) "rc $rc, log $O/log_$n.txt"; tail -12 "$O/log_$n.txt"; exit 1; fi
  row "$n" ok $(( $(date +%s) - t )) "$(basename "$f")"; }
[ -f "$O/in/clip.mov" ] || st clip "$O/in/clip.mov" bash "$D/mkclip.sh" "$MOV" "$O/in/clip.mov" "${START:-4}" "${SECS:-8}" "${FPS:-8}"
# small memory limits: a short clip needs far less than a full scan
A=(python3 "$R0/video/run_video.py" "$W" --video "$O/in/clip.mov" --scene $SC)
for kv in keyframes=${KEYFRAMES:-24} focal_n=2 depth_window=${DEPTH_WINDOW:-4} depth_overlap=2 s1_run="$S1" harness_run="$HR" colmap_threads=12 \
  mem_pro2=12 mem_colmap=6 mem_map=6 mem_scan=6 mem_gsam=12G mem_pack=6 judge_anchors=2 judge_offset=1 \
  HARNESS_PROPS=off HARNESS_MESH=off HARNESS_SETTLE_S=1.0 HARNESS_SETTLE_ROOM_S=0.5 HARNESS_RENDER_WH=320x240 HARNESS_FIT_SAMPLES=4 HARNESS_RENDER_SAMPLES=4 \
  HARNESS_FIT_N=2 HARNESS_FIGURE_N=1; do A+=(--set "$kv"); done
st decode   "$W/video_meta.json"                 "${A[@]}" --only decode
st select   "$W/select.json"                     "${A[@]}" --only select
st focal    "$W/focal.json"                      "${A[@]}" --only focal
st features "$W/colmap/features.done"            "${A[@]}" --only features
st map      "$W/map.json"                        "${A[@]}" --only map
st depth    "$W/pro2_raw/meta.json"              "${A[@]}" --only depth
st scan     "$W/scan/${SC}__ALL/metadata.json"   "${A[@]}" --only scan
st cloud    "$W/gsam_cloud_pro2.pcd"             "${A[@]}" --only cloud
st gsam     "$W/gsam/$SC/gsam/atoms.npz"         "${A[@]}" --only gsam
# stage 1: the driver writes the run folder, runs the 0-call part and stops before the paid part (rc 10 by design); then the same launcher goes on
# with stand-in answers.
C1="$S1/s1/_logs/chain"; SET1="$S1/settings.env"
s1_dry() { local rc=0; grep -q "DRY END" "$S1/launch_dry.stdout" 2>/dev/null && return 0
  "${A[@]}" --only stage1 || rc=$?; [ $rc = 10 ] && return 0
  grep -q "do not close into a room outline" "$C1/c6_walls.log" || { tail -5 "$S1/launch_dry.stdout"; return 5; }
  echo "c6: the clip shows no closed room outline -> four plain test walls are added to the c1 cloud, c6 runs again"
  "$ROOMTWIN_PY" -I "$D/add_walls.py" "$C1" || return 5      # then the same driver command again: it must go on after the failed step
  rc=0; "${A[@]}" --only stage1 || rc=$?; [ $rc = 10 ]; }
s1_go() { "$ROOMTWIN_PY" -I "$D/mock_c5b.py" "$C1/vlm28/evidence" "$O/c5b" && (cd "$S1" && S1_RESUME=1 STANDIN=1 STANDIN_C5B="$O/c5b" \
  STANDIN_G="$D/standin_g_smoke.py" STANDIN_G_SEED="$O/no_seed" bash launch.sh); }
INV="$S1/s1/_logs/t3_input/$SC/inventory_list.json"
[ -f "$INV" ] || { st stage1_dry "$C1/vlm28/evidence/evidence_index.json" s1_dry; st stage1_standin "$INV" s1_go; }
st pack     "$W/pack/stage1_pack/pack.json"      "${A[@]}" --only pack
st judge    "$W/judge_frames/frames.json"        "${A[@]}" --only judge
hdir() { "${A[@]}" --only harness && PREFLIGHT_ONLY=1 bash "$HR/launch.sh"; }
st harness_dir "$HR/launch.sh"                   hdir
# harness P0..P5: one call per stage = every hand-over is also a resume from logs/steps.json
h() { cd "$R0" && cap 8G && "${CAP[@]}" env MUJOCO_GL=egl PYTHONPATH="$R0" "$ROOMTWIN_MUJOCO_PY" "$D/smoke_harness.py" "$HR" --objects "${OBJECTS:-3}" "$@"; }
R=$HR/room
st P0 "$R/state.json"                            h --until p0
st P1 "$R/evidence/measure/INDEX.json"           h --until p1
st P2 "$R/build/v*/mjcf/scene.xml"               h --until gate
st P3 "$R/evidence/tests/_room/settled_qpos.v*.npy" h --until p3_r1
! grep -q "sub-scene job .* failed" "$O/log_P3.txt" || { echo "FAIL P3: physics sub-scenes failed (the loop goes on without them)"; exit 1; }
st P4 "$R/build/v*/blend/r1_top_room.png"        h --until p4_r1
st P5_report "$HR/LOOP_REPORT.md"                h
st mujoco_loads "$R/state.json"                  env MUJOCO_GL=egl "$ROOMTWIN_MUJOCO_PY" -c "
import glob,re,sys,mujoco as mj
x=max(glob.glob('$R/build/v[0-9]*/mjcf/scene.xml'),key=lambda p:int(re.search(r'/v(\d+)/',p)[1])); m=mj.MjModel.from_xml_path(x); d=mj.MjData(m)
[mj.mj_step(m,d) for _ in range(200)]; print(x,'bodies',m.nbody,'geoms',m.ngeom,'dof',m.nv); sys.exit(0 if m.nv>0 and abs(d.qpos).max()<1e3 else 1)"
[ "${SKIP_VISUALS:-0}" = 1 ] || { rm -rf "$O/visuals"; st visuals "$O/visuals/walk_photo_mujoco_blender.mp4" bash "$D/visuals_smoke.sh" "$W" "$HR" "$O/visuals"; }
[ ! -e "$O/bin/CALLED" ] || { echo "FAIL: a stage tried to call codex / claude:"; cat "$O/bin/CALLED"; exit 1; }
python3 -c "import json;c=json.load(open('$HR/logs/agent_calls.json'));print('real agent calls',c['total'],'stand-in answers',c['mock']);assert c['total']==0"
echo "SMOKE OK: every stage started and handed over; total $(( $(date +%s) - T0 )) s; table $O/table.txt"
