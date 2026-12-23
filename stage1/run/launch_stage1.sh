#!/usr/bin/env bash
# launch_stage1.sh <settings.env> <run_dir> - STAGE 1 (object list + boxes + relations) of any scene: the chain c0-c8, then step g
#   (prep_inputs: names / openings / pairs / count / floor / desks + judge + judged build) -> the stage-1 result dir IN of the settings file.
# Settings: a filled copy of video/settings_stage1_template.env. Every T3_* key of it is passed into each step. Code = this repo.
# Calls: c0-c5a, c6, c7, c5c, c8 = 0 model calls. PAID: c5b = one Codex call per evidence batch (count printed before it, + at most 1 retry
#   each); step g <= T3_PREP_CAP Codex calls. No image API, no TRELLIS. No wall-time limit: a step runs until it ends.
# DRY=1 stops before the first paid call and names it.
# S1_RESUME=1 continues THIS run dir after a stop (e.g. the Codex usage limit): every step whose rc=0 line is in run.log is kept (not rerun);
#   c5b asks only the batches without an answer; step g moves its unfinished call dirs (no parsed.json) aside to
#   prep_work/_unfinished_<time>/ and reruns the same command (finished calls are reused).
# STANDIN=1 (tests) = the same command lines with stored answers, 0 model calls: c5b = the answers in STANDIN_C5B copied into vlm28/vlm;
#   step g = the script STANDIN_G around the same prep_inputs.py argv + --seed-calls STANDIN_G_SEED.
# T3_INVENTORY_LIST=1 (settings) -> step g runs with --inventory-list (names from the per-frame list question; the harness reads this list).
# Usage: DRY=1 bash launch_stage1.sh <settings.env> <run_dir>   (0 calls: codex / claude shimmed; stops before c5b, prints its plan)
#        bash launch_stage1.sh <settings.env> <run_dir> >> <run_dir>.stdout 2>&1
# Stop: kill "$(cat <run_dir>/_logs/chain/step.pid)" (running step), then kill "$(cat <run_dir>/_logs/chain/launch.pid)".
set -euo pipefail
SETTINGS=${1:?usage: launch_stage1.sh <settings.env> <run_dir>}; N=${2:?usage: launch_stage1.sh <settings.env> <run_dir>}
DRY=${DRY:-0}
[ -f "$SETTINGS" ] || { echo "REFUSED: settings missing: $SETTINGS"; exit 3; }
if [ "${S1_RESUME:-0}" = 1 ]; then [ -d "$N/_logs/chain" ] || { echo "REFUSED: S1_RESUME=1 needs the stopped run dir $N"; exit 3; }
else [ -e "$N" ] && { echo "REFUSED: $N exists (a run dir is written once; take a new name)"; exit 3; }; fi

# ---- env: inherited LR_* / T3_* / provider variables dropped, then the settings file only
for v in $(compgen -e | grep -E '^(LR_|T3_)' || true); do unset "$v"; done
unset CODEX_HOME ANTHROPIC_API_KEY OPENAI_API_KEY CODEX_API_KEY GEMINI_API_KEY GOOGLE_API_KEY
set -a; . "$SETTINGS"; set +a
S=$(cd "$(dirname "$0")/../.." && pwd -P); . "$S/video/common.sh"; SC=${SCENE:?settings SCENE missing}
PYV=${T3_PYV:?settings T3_PYV (main pipeline python) missing}; PYC=${T3_PYC:?settings T3_PYC (CuTR python) missing}
GPU=${T3_GPU:-${ROOMTWIN_GPU:-0}}
need CUBIFY_ROOT "ml-cubifyanything clone, step c2"; need CUTR_CKPT "CuTR checkpoint, step c2"
TOOLENV=("CUBIFY_ROOT=$CUBIFY_ROOT" "CUTR_CKPT=$CUTR_CKPT" "ROOMTWIN_GPU=$GPU" "ROOMTWIN_PY=$PYV")   # config keys the steps read (they run under env -i)
C27=$S/stage1/rgbd_scene/t3chain/code_1027; C28=$S/stage1/rgbd_scene/t3chain/code_1028; C30=$S/stage1/rgbd_scene/t3chain/code_1030
OUT=$N/_logs/chain; IR=$OUT/in_root; L=$OUT/run.log

# ---- checks (0 calls)
echo "== checks $(date '+%F %T') $(basename "$N") scene $SC (DRY=$DRY)"
[ "$SCAN" = "$T3_SCAN" ] || { echo "FAIL: SCAN != T3_SCAN (chain and step g must read the same depth)"; exit 3; }
[ "$(basename "$T3_SCAN" | sed 's/__.*//')" = "$SC" ] || { echo "FAIL: T3_SCAN dir name must start with SCENE"; exit 3; }
for kv in LRA_FORMAT=room_vertical/lra_format OPENINGS=openings_v2/results.json BOXES=glass/$SC/boxes_F1F2.json VLM=vlm28/eval/results.json; do
  k=LR_T3_SRC_${kv%%=*}; [ "${!k:-}" = "$OUT/${kv#*=}" ] || { echo "FAIL: $k=${!k:-<unset>} (must be this run's $OUT/${kv#*=})"; exit 3; }
done
case "$T3_V1" in "$OUT"/v1/*) ;; *) echo "FAIL: T3_V1 is not under $OUT/v1"; exit 3 ;; esac
case "$IN" in "$N"/_logs/t3_input/*) ;; *) echo "FAIL: IN is not under $N/_logs/t3_input"; exit 3 ;; esac
for f in "$PYV" "$PYC" "$T3_SCAN" "$T3_GSAM_SRC/$SC" "$T3_FRAMESET_A"; do [ -e "$f" ] || { echo "FAIL: missing $f"; exit 3; }; done
for k in T3_RP_DIR T3_DOORWIN T3_ROOMPLAN T3_LRA_RUN T3_ANSWER_LIST T3_TALLY T3_S0_FROM; do
  [ -z "${!k:-}" ] || [ -e "${!k}" ] || { echo "FAIL: $k=${!k} does not exist (leave it empty when the scene has none)"; exit 3; }
  [ -n "${!k:-}" ] || echo "  $k empty = absent for this scene (recorded by the chain)"
done
for kv in LR_SEED_ASK_PROVIDER=codex LR_AGENT_PROVIDER=codex; do
  k=${kv%%=*}; [ "${!k:-}" = "${kv#*=}" ] || { echo "FAIL: $k=${!k:-} (need ${kv#*=})"; exit 3; }; done
[ -n "${LR_CODEX_MODEL:-}" ] && [ -n "${LR_CODEX_EFFORT:-}" ] && [ -n "${T3_PREP_CAP:-}" ] || { echo "FAIL: LR_CODEX_MODEL / LR_CODEX_EFFORT / T3_PREP_CAP missing"; exit 3; }
echo "CHECKS OK; Codex $LR_CODEX_MODEL $LR_CODEX_EFFORT (layout / merge ${LR_CODEX_LAYOUT_MODEL:-unset})"

# ---- launch
mkdir -p "$OUT/_shim" "$IR"; cp "$SETTINGS" "$N/settings_used${S1_RESUME:+_resume}.env"
for t in claude codex; do
  printf '#!/usr/bin/env bash\necho "$(date "+%%F %%T") $(basename "$0") REFUSED (chain shim) args=$*" | cut -c1-300 >> %s\nexit 97\n' "$OUT/_shim/refused.log" > "$OUT/_shim/$t"
  chmod +x "$OUT/_shim/$t"
done
[ "${S1_RESUME:-0}" = 1 ] || : > "$OUT/_shim/refused.log"; echo $$ > "$OUT/launch.pid"
kept() { [ "${S1_RESUME:-0}" = 1 ] && grep -A1 "^== $1 " "$L" | grep -q "^   rc=0 "; }   # S1_RESUME: finished steps
T3ENV=(); for v in $(compgen -e | grep '^T3_' | sort); do T3ENV+=("$v=${!v}"); done   # every T3_* key of the settings, into every step
{ echo "# $(date '+%F %T') stage-1 (DRY=$DRY) scene $SC code $S; settings $SETTINGS (md5 $(md5sum < "$SETTINGS" | cut -c1-8))"
  printf '# step env %s\n' "${T3ENV[@]}"; } >> "$L"
T0=$(date +%s); cap 12G
say() { echo "$*" | tee -a "$L"; }
stop() { say "STOPPED: $* ($(( $(date +%s) - T0 )) s)"; say "END run rc=$1 elapsed=$(( $(date +%s) - T0 ))s $(date '+%F %T')"; exit $1; }
step() {  # <label> <gpu> <cmd...>: one 0-call step with a 12G memory limit, codex / claude shimmed, provider variables not passed, T3_* passed
  local lab=$1 gpu=$2 t rc; shift 2; t=$(date +%s)
  if kept "$lab"; then say "== $lab kept (S1_RESUME: rc=0 earlier)"; return 0; fi
  say "== $lab $(date '+%F %T')"; set +e
  bash -c 'echo $$ > "$0"; exec "$@"' "$OUT/step.pid" "${CAP[@]}" \
    env -i HOME="$HOME" LANG=C.UTF-8 PATH="$OUT/_shim:/usr/bin:/bin" CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    "${T3ENV[@]}" "${TOOLENV[@]}" T3_GSAM="$IR/gsam" "$@" > "$OUT/$lab.log" 2>&1
  rc=$?; set -e; say "   rc=$rc $(( $(date +%s) - t )) s; $(grep -v -i 'warn' "$OUT/$lab.log" | tail -1 | cut -c1-300)"; return $rc
}
paid() {  # <label> <cmd...>: one PAID step = step() with the Codex provider variables and the launcher's PATH (real codex)
  local lab=$1 t rc; shift; t=$(date +%s); say "== $lab (PAID) $(date '+%F %T')"; set +e
  bash -c 'echo $$ > "$0"; exec "$@"' "$OUT/step.pid" "${CAP[@]}" \
    env -i HOME="$HOME" LANG=C.UTF-8 PATH="$PATH" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    "${T3ENV[@]}" "${TOOLENV[@]}" T3_GSAM="$IR/gsam" LR_CODEX_HOME="${LR_CODEX_HOME:-}" LR_SEED_ASK_PROVIDER="$LR_SEED_ASK_PROVIDER" LR_AGENT_PROVIDER="$LR_AGENT_PROVIDER" \
    LR_CODEX_MODEL="$LR_CODEX_MODEL" LR_CODEX_EFFORT="$LR_CODEX_EFFORT" LR_USAGE_LOG="${LR_USAGE_LOG:-}" "$@" > "$OUT/$lab.log" 2>&1
  rc=$?; set -e; say "   rc=$rc $(( $(date +%s) - t )) s; $(grep -v -i 'warn' "$OUT/$lab.log" | tail -1 | cut -c1-300)"; return $rc
}
if [ -d "$IR/s0" ] && [ "${S1_RESUME:-0}" = 1 ]; then say "== c0 s0 kept (S1_RESUME)"
elif [ -n "${T3_S0_FROM:-}" ]; then cp -a "$T3_S0_FROM" "$IR/s0" && say "== c0 s0 copied from $T3_S0_FROM"
else step c0_inputs "" "$PYV" -I "$C27/s12_inputs.py" "$SC" "$IR" || stop 5 "c0 inputs rc != 0"; fi
step c1_cloud "" "$PYV" -I "$C27/s12_cloud.py" "$SC" "$IR" || stop 5 "c1 cloud rc != 0"
step c2_cutr "$GPU" "$PYC" -I "$C27/s12_cutr.py" "$SC" "$IR" || stop 5 "c2 cutr rc != 0"
step c3_eval "" "$PYV" -I "$C27/s12_eval.py" "$SC" "$IR" "$IR/eval" || stop 5 "c3 eval rc != 0"
if [ "${S1_RESUME:-0}" = 1 ] && grep -q "G-SAM copy OK" "$OUT/c4a_gsam.log" 2>/dev/null; then say "== c4a_gsam kept (S1_RESUME)"; else
say "== c4a_gsam $(date '+%F %T')"
env "${T3ENV[@]}" "${TOOLENV[@]}" bash "$S/stage1/rgbd_scene/t3chain/make_gsam_copy.sh" "$T3_GSAM_SRC" "$IR/gsam" "$SC" "$T3_FRAMESET_A" "$S" > "$OUT/c4a_gsam.log" 2>&1 \
  || stop 5 "c4a G-SAM copy failed ($OUT/c4a_gsam.log)"
say "   $(tail -1 "$OUT/c4a_gsam.log" | cut -c1-200)"
fi
step c4_glass "" "$PYV" -I "$C27/s13_glass.py" "$SC" "$IR" "$IR/eval" "$OUT/glass/$SC" || stop 5 "c4 glass rc != 0"
step c4b_cause "" "$PYV" -I "$C27/s13_cause.py" "$SC" "$IR" "$OUT/glass/$SC" || stop 5 "c4b cause rc != 0"
step c5a_evidence "" "$PYV" -I "$C27/s14_evidence.py" "$OUT/vlm28/evidence" "$SC" "$IR" "$IR/eval" "$OUT/glass" || stop 5 "c5a evidence rc != 0"
if [ -e "$OUT/room_vertical" ] && ! kept c6_walls; then mv "$OUT/room_vertical" "$OUT/room_vertical.failed_$(date +%H%M%S)"; fi   # resume after a failed c6
step c6_walls "" "$PYV" -I "$C30/s15_walls_1030.py" vertical "$SC" "$IR" "$OUT/glass/$SC" "${T3_RP_DIR:-}" "$OUT/room_vertical" || stop 5 "c6 walls rc != 0"
step c7_openings "" "$PYV" -I "$C28/s17_mask_openings.py" "$SC" "$IR" "$OUT/room_vertical" "${T3_DOORWIN:-}" "${T3_RP_DIR:-}" "$OUT/openings_v2" partition_first \
  || stop 5 "c7 openings rc != 0"
[ "$(grep -c REFUSED "$OUT/_shim/refused.log" || true)" = 0 ] || stop 5 "a 0-call step tried a model call"
NC5=$("$PYV" -I -c "import json,sys; print(len(json.load(open(sys.argv[1]))['batches']))" "$OUT/vlm28/evidence/evidence_index.json")
PLAN=$("$PYV" -I -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: len(v) for k, v in d['batches'].items()})" "$OUT/vlm28/evidence/evidence_index.json")
say "   NEXT = first paid call: c5b s14_ask_vlm.py, $NC5 Codex call(s) $PLAN on $LR_CODEX_MODEL $LR_CODEX_EFFORT (+ at most 1 retry each); then step g <= T3_PREP_CAP=$T3_PREP_CAP calls"
[ "$DRY" = 1 ] && stop 0 "DRY END before the first paid call (c5b: $NC5 Codex call(s) $PLAN); c0-c7 outputs in $OUT"
if [ "${STANDIN:-0}" = 1 ]; then   # stand-in answers, 0 calls
  mkdir -p "$OUT/vlm28/vlm" && cp -p "${STANDIN_C5B:?STANDIN needs STANDIN_C5B}"/* "$OUT/vlm28/vlm/"
  say "== c5b_ask STAND-IN (0 calls): stored answers of $STANDIN_C5B copied ($(ls "$OUT/vlm28/vlm" | wc -l) files); evidence index md5 $(md5sum < "$OUT/vlm28/evidence/evidence_index.json" | cut -c1-8) vs stored $(md5sum < "$STANDIN_C5B/../evidence/evidence_index.json" 2>/dev/null | cut -c1-8)"
elif [ "$NC5" -gt 0 ]; then
  C5B_ONLY=""
  if [ "${S1_RESUME:-0}" = 1 ] && [ -f "$OUT/vlm28/vlm/answers.json" ]; then   # only the batches without an answer
    C5B_ONLY=$("$PYV" -I -c "import json,sys; idx=json.load(open(sys.argv[1])); a=json.load(open(sys.argv[2])); done={v.get('_batch') for v in a.values()}; print(','.join(b for b in idx['batches'] if b not in done))" "$OUT/vlm28/evidence/evidence_index.json" "$OUT/vlm28/vlm/answers.json")
    say "   c5b resume: batches still to ask: ${C5B_ONLY:-none}"
  fi
  [ "${S1_RESUME:-0}" = 1 ] && [ -f "$OUT/vlm28/vlm/answers.json" ] && [ -z "$C5B_ONLY" ] || \
  paid c5b_ask "$PYV" -I "$C27/s14_ask_vlm.py" "$OUT/vlm28/evidence" "$OUT/vlm28/vlm" ${C5B_ONLY:+--only "$C5B_ONLY"} \
    || stop 5 "c5b ask rc != 0 ($OUT/c5b_ask.log) (a limit, outage or login error: fix it, then run the same command again; finished answers are kept)"
fi
step c5c_eval "" "$PYV" -I "$C27/s14_eval.py" "$OUT/vlm28" "$SC" "$IR" "$IR/eval" "$OUT/glass" || stop 5 "c5c eval rc != 0"
mkdir -p "$(dirname "$T3_V1")"
step c8_v1 "" LR_T3_SRC_LRA_FORMAT="$LR_T3_SRC_LRA_FORMAT" LR_T3_SRC_OPENINGS="$LR_T3_SRC_OPENINGS" LR_T3_SRC_BOXES="$LR_T3_SRC_BOXES" \
  LR_T3_SRC_VLM="$LR_T3_SRC_VLM" "$PYV" -I "$S/stage1/rgbd_scene/build_inputs.py" "$SC" "$T3_V1" || stop 5 "c8 v1 assembly rc != 0"
# ---- step g (PAID): the real codex (launcher PATH), at most T3_PREP_CAP calls
T3_DIR=$(dirname "$IN"); mkdir -p "$T3_DIR"
if [ "${S1_RESUME:-0}" = 1 ] && [ -d "$T3_DIR/prep_work/calls" ]; then   # unfinished call dirs aside, finished ones reused
  UF="$T3_DIR/prep_work/_unfinished_$(date +%H%M%S)"
  for d in "$T3_DIR"/prep_work/calls/*/ "$T3_DIR"/prep_work/calls/*/second/; do
    [ -d "$d" ] && [ ! -f "$d/parsed.json" ] && { mkdir -p "$UF"; mv "$d" "$UF/$(echo "${d%/}" | sed "s#.*/calls/##; s#/#__#g")"; }
  done
  [ -d "$IN" ] && mv "$IN" "$UF.out_partial" 2>/dev/null || true
  say "== g_prep resume: unfinished call dirs moved to ${UF:-none}"
fi
say "== g_prep (PAID, cap $T3_PREP_CAP Codex calls) $(date '+%F %T')"
cap "${T3_PREP_MEM:-8G}"; set +e
( cd "$T3_DIR" && bash -c 'echo $$ > "$0"; exec "$@"' "$OUT/step.pid" "${CAP[@]}" \
    env -i "${TOOLENV[@]}" HOME="$HOME" LANG=C.UTF-8 PATH="$PATH" PYTHONPATH="$S/src" UV_NO_SYNC=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
    LR_T3_EMBED_KEEP_DEPTH="${LR_T3_EMBED_KEEP_DEPTH:-}" LR_T3_INTERIOR_WALLS="${LR_T3_INTERIOR_WALLS:-}" LR_T3_PERSON_MASK="${LR_T3_PERSON_MASK:-}" \
    LR_CODEX_HOME="${LR_CODEX_HOME:-}" LR_SEED_ASK_PROVIDER="$LR_SEED_ASK_PROVIDER" LR_AGENT_PROVIDER="$LR_AGENT_PROVIDER" \
    LR_CODEX_MODEL="$LR_CODEX_MODEL" LR_CODEX_EFFORT="$LR_CODEX_EFFORT" LR_CODEX_LAYOUT_MODEL="${LR_CODEX_LAYOUT_MODEL:-}" LR_CODEX_LAYOUT_EFFORT="${LR_CODEX_LAYOUT_EFFORT:-}" \
    ${STANDIN_G:+"$PYV" "$STANDIN_G" "$S"} \
    "$PYV" "$S/stage1/rgbd_scene/prep_inputs.py" run "$T3_V1" "$SCAN" "$T3_DIR/prep_work" "$IN" --workers 3 --cap "$T3_PREP_CAP" ${STANDIN_G:+--seed-calls "$STANDIN_G_SEED"} ${T3_INVENTORY_LIST:+--inventory-list} ) > "$T3_DIR/build.log" 2>&1
brc=$?; set -e
spent=$(grep -c '"event": "start"' "$T3_DIR/prep_work/calls.jsonl" 2>/dev/null || true)
say "   rc=$brc; Codex calls $spent (cap $T3_PREP_CAP); log $T3_DIR/build.log"
[ $brc = 0 ] || stop 5 "step g rc=$brc (a limit, outage or login error: fix it, then run the same command again; finished answers are kept)"
(cd "$IN" && sha256sum -c --quiet SHA256SUMS.txt) || stop 5 "$IN differs from its SHA256SUMS.txt"
say "END stage-1 input built: $IN; next = run_video.py step pack"
say "END run rc=0 elapsed=$(( $(date +%s) - T0 ))s $(date '+%F %T')"
