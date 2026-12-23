#!/bin/bash
# launch.sh - harness run of the scene @@SCENE@@ (MuJoCo room from the stage-1 pack). Written by video/run_video.py (step harness) from
# video/launch_harness_template.sh. PAID: Codex calls on your Codex login (at most HARNESS_AGENT_CALLS_MAX in the run + 10 judge calls
# after it); with HARNESS_MESH=on also the OpenAI image API (OPENAI_API_KEY in .env).
# The builder agent runs with the sandbox of HARNESS_BUILDER_SANDBOX (danger-full-access = full rights of your user account).
# Usage: PREFLIGHT_ONLY=1 bash launch.sh   checks only
#        bash launch.sh                    run, or resume (finished steps are in logs/steps.json); output is also written to launch.stdout
#        SKIP_FINAL_JUDGE=1                no judge calls after the run; other arguments go to harness.orchestrate.loop (e.g. --until p2)
set -euo pipefail
RUN=@@RUN@@
REPO=@@REPO@@
SET=@@SET@@
# provider and pipeline variables of the caller never reach the run; what it needs comes from the settings file, config.env and .env
for v in $(compgen -e | grep -E '^(LR_|T3_|OPENAI_|CODEX_|ANTHROPIC_|GEMINI_|GOOGLE_|PYTHONPATH$|CUDA_VISIBLE_DEVICES$)' || true); do unset "$v"; done
export ROOMTWIN_CONFIG=${ROOMTWIN_CONFIG:-@@CONFIG@@}
. "$REPO/video/common.sh"
set -a; . "$SET"; set +a
PY=${HARNESS_PY:?$SET has no HARNESS_PY}
[ -z "${HARNESS_AGENT_MOCK:-}${HARNESS_MESH_MOCK:-}" ] || { echo "ERROR: a mock key is set: this launcher is for real agents and meshes"; exit 2; }
command -v codex >/dev/null || { echo "ERROR: codex (Codex CLI) not found on PATH"; exit 2; }
for f in "$HARNESS_PACK/pack.json" "$HARNESS_CAMERAS" "$HARNESS_JUDGE_FRAMES_FROM/frames.json" "$PY" "$HARNESS_JUDGE_PY"; do
  [ -e "$f" ] || { echo "ERROR: missing $f ($SET)"; exit 2; }; done
command -v "${BLENDER_BIN:-blender}" >/dev/null || { echo "ERROR: Blender not found: set BLENDER_BIN in config.env"; exit 2; }
for r in planner builder group_builder physics_tester photo_checker material_reader; do test -f "$REPO/harness/orchestrate/roles/$r.md" || { echo "ERROR: role file $r.md missing"; exit 2; }; done
warn_disk "$RUN"
if [ "${HARNESS_PROPS:-off}" = "on" ]; then
  [ "${HARNESS_MESH:-off}" = "on" ] || { echo "ERROR: HARNESS_PROPS=on needs HARNESS_MESH=on (small props are generated meshes)"; exit 2; }
  for f in "$HARNESS_PROPS_PY" "$HARNESS_SAM_SRC/segment_anything" "$HARNESS_SAM_CKPT"; do [ -e "$f" ] || { echo "ERROR: small props: missing $f ($SET)"; exit 2; }; done
fi
if [ "${HARNESS_MESH:-off}" = "on" ]; then
  need LITEREALITY_TRELLIS_PYTHON "meshes"; need TRELLIS_ROOT "meshes"; need LITEREALITY_WEIGHTS "meshes"; test -x "$HARNESS_MESH_PY" || { echo "ERROR: HARNESS_MESH_PY=$HARNESS_MESH_PY is not executable"; exit 2; }
  [ -f "$REPO/.env" ] && { set -a; . <(grep -E '^OPENAI_API_KEY=' "$REPO/.env" || true); set +a; }
  [ -n "${OPENAI_API_KEY:-}" ] || { echo "ERROR: meshes are on but OPENAI_API_KEY is not in $REPO/.env (image API); or set HARNESS_MESH=off and HARNESS_PROPS=off in $SET"; exit 2; }
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$HARNESS_TRELLIS_GPU" 2>/dev/null | head -1 || true)
  [ "${FREE:-0}" -ge 20000 ] || echo "WARNING: GPU $HARNESS_TRELLIS_GPU has ${FREE:-?} MiB free; TRELLIS needs about 20000"
  AVAIL=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$AVAIL" -ge 46 ] || echo "WARNING: ${AVAIL}G RAM available; the loop (10G) and TRELLIS (36G) need about 46G"
fi
# the image key stays in the environment of the loop only for the mesh step; every Codex child gets an environment without API keys
test -e "$RUN/logs/steps.json" && echo "steps done before: $(cat "$RUN/logs/steps.json") (resume)" || echo "fresh start (no logs/steps.json)"
echo "agents $HARNESS_AGENT_MODEL $HARNESS_AGENT_EFFORT (at most $HARNESS_AGENT_CALLS_MAX calls), builder sandbox $HARNESS_BUILDER_SANDBOX; meshes ${HARNESS_MESH:-off}, small props ${HARNESS_PROPS:-off}; wall target ${HARNESS_WALL_TARGET_S}s, cap ${HARNESS_WALL_CAP_S}s"
[ "${PREFLIGHT_ONLY:-0}" = "1" ] && { echo "checks OK"; exit 0; }
exec > >(tee -a "$RUN/launch.stdout") 2>&1
mkdir -p "$RUN/logs"
date '+%F %T launcher start' >> "$RUN/logs/wall.txt"
N=$(ls "$RUN/logs" | grep -c '^run_.*\.log$' || true); LOG="$RUN/logs/run_$(printf '%02d' $((N + 1))).log"
[ -e "$RUN/DIED" ] && mv "$RUN/DIED" "$RUN/DIED.before_run_$(printf '%02d' $((N + 1)))"
cap 16G
set +e
cd "$REPO"     # python -m puts the current directory first on sys.path
"${CAP[@]}" env MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REPO" "$PY" -m harness.orchestrate.loop "$RUN" "$@" > "$LOG" 2>&1
RC=$?
set -e
echo "loop exit $RC (log $LOG)"; tail -3 "$LOG"
date '+%F %T loop end rc '$RC >> "$RUN/logs/wall.txt"
if [ $RC -ne 0 ]; then   # a loop that ended early leaves a file in the run dir
  case $RC in 4|5) F="$RUN/STOPPED"; W="STOPPED by budget" ;; *) F="$RUN/DIED"; W="DIED" ;; esac
  { echo "$(date '+%F %T') launcher: loop $W, exit $RC, log $LOG"; tail -20 "$LOG" | cut -c1-300; echo; } >> "$F"
  echo "STOPPED (loop exit $RC, $W; written $F): resume with the same command after the cause is read in $LOG"; exit $RC
fi
grep -q '"report"' "$RUN/logs/steps.json" || { echo "stopped by --until: no judge"; exit 0; }
[ "${SKIP_FINAL_JUDGE:-0}" = "1" ] && { echo "final judge skipped"; exit 0; }
unset OPENAI_API_KEY   # the judge needs no key (Codex login)
# one whole-room judge on the judge frames; 10 Codex calls
cap 8G
"${CAP[@]}" "$HARNESS_JUDGE_PY" "$REPO/tools/visual_judge.py" \
  --room "$RUN" --frames-from "$HARNESS_JUDGE_FRAMES_FROM" --out "$RUN/judge_final" --name "$(basename "$RUN")_judge" \
  --label "RoomTwin on @@SCENE@@, role agents $HARNESS_AGENT_MODEL $HARNESS_AGENT_EFFORT" > "$RUN/logs/judge_final.log" 2>&1 || { echo "STOPPED: FINAL JUDGE FAILED: $RUN/logs/judge_final.log"; echo "$(date '+%F %T') final judge failed: $RUN/logs/judge_final.log" >> "$RUN/DIED"; exit 5; }
python3 - "$RUN/judge_final/regions.json" "$RUN/JUDGE_SUMMARY.md" <<'PYEOF'
import json, sys
ours = json.load(open(sys.argv[1]))
so = {a["g"]: a.get("similarity") for a in ours["areas"]}
vals = [v for v in so.values() if isinstance(v, (int, float))]
mean = sum(vals) / len(vals) if vals else None
L = ["# Judge after the run (model verdicts, not a measurement: compare the room with the photos yourself)", "",
     f"mean similarity {mean if mean is None else round(mean, 2)} over {len(vals)} areas", "", "| area | frames | similarity |", "|---|---|---|"]
for a in ours["areas"]:
    L.append(f"| g{a['g']:02d} | {a.get('frames')} | {a.get('similarity')} |")
L.append(f"\nregions marked: {len(ours['regions'])} (severity 3: {sum(r['severity'] == 3 for r in ours['regions'])}); list: judge_final/regions.md")
open(sys.argv[2], "w").write("\n".join(L) + "\n"); print("\n".join(L[:3]))
PYEOF
date '+%F %T judge end' >> "$RUN/logs/wall.txt"
echo "$(date '+%F %T') END run: finished + judged ($RUN/JUDGE_SUMMARY.md)" > "$RUN/END"
echo "END run: finished + judged. Next: LOOP_REPORT.md, JUDGE_SUMMARY.md, then run_video.py step visuals."
