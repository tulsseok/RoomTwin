#!/bin/bash
# launch.sh - stage 1 of the scene @@SCENE@@. Written by video/run_video.py (step stage1) from video/launch_stage1_template.sh.
# PAID part (Codex login): c5b (one call per evidence batch, count printed by DRY=1, + at most 1 retry each) + step g (<= T3_PREP_CAP calls).
# Usage: DRY=1 bash launch.sh             0 calls: stops before c5b and prints the call count
#        PREFLIGHT_ONLY=1 bash launch.sh  checks only
#        S1_RESUME=1 bash launch.sh       PAID: goes on after the DRY part or after a stop
# Stop: kill "$(cat s1/_logs/chain/step.pid)", then kill "$(cat s1/_logs/chain/launch.pid)".
set -euo pipefail
RUN=@@RUN@@
REPO=@@REPO@@
SET=@@SET@@
export ROOMTWIN_CONFIG=${ROOMTWIN_CONFIG:-@@CONFIG@@}
. "$REPO/video/common.sh"
warn_disk "$RUN"
( set -a; . "$SET"; set +a
  for f in "$T3_SCAN" "$T3_GSAM_SRC/$SCENE" "$LR_T3_PERSON_MASK" "$T3_PYV" "$T3_PYC"; do [ -e "$f" ] || { echo "ERROR: missing $f ($SET)"; exit 2; }; done )
[ "${DRY:-0}" = 1 ] || command -v codex >/dev/null || { echo "ERROR: codex (Codex CLI) not found on PATH"; exit 2; }
echo "[launch] checks OK"
[ "${PREFLIGHT_ONLY:-0}" = 1 ] && exit 0
DRY=${DRY:-0} bash "$REPO/stage1/run/launch_stage1.sh" "$SET" "$RUN/s1"
