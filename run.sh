#!/bin/bash
# run.sh - one room from a phone video, start to end.
#   bash run.sh <video> <name>          free part (about 2 hours): poses, depth, masks, boxes. Stops before the first paid call.
#   bash run.sh <video> <name> --paid   everything: the free part, then the room and the videos (Codex calls, about 6 more hours)
# <name> = letters and digits, e.g. bedroom. Everything goes to <runs>/<name>/. Stopped or failed? The same command goes on where it ended.
set -euo pipefail
REPO=$(cd "$(dirname "$0")" && pwd -P); . "$REPO/video/common.sh"
usage() { sed -n '2,6s/^# \{0,1\}//p' "$0"; exit 2; }
[ $# -ge 2 ] || usage; VIDEO=$(readlink -m "$1"); NAME=$2; PAID=${3:-}
[ -z "$PAID" ] || [ "$PAID" = --paid ] || usage
[ -f "$VIDEO" ] || { echo "video not found: $VIDEO"; exit 2; }
[[ "$NAME" =~ ^[A-Za-z][A-Za-z0-9]*$ ]] || { echo "name: letters and digits only, starting with a letter"; exit 2; }
OUT=${ROOMTWIN_RUNS:-$REPO/runs}/$NAME; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd -P)
DRV=(python3 "$REPO/video/run_video.py" "$OUT/work" --video "$VIDEO" --scene "${NAME^}_1" --set "s1_run=$OUT/stage1" --set "harness_run=$OUT/room_run")

if [ -z "$PAID" ]; then
  rc=0; "${DRV[@]}" --to harness || rc=$?
  [ $rc = 10 ] && { echo; echo "Free part done. The next part is paid (Codex). To go on:"; echo "  bash run.sh $1 $NAME --paid"; exit 0; }
  exit $rc
fi
"${DRV[@]}" --paid --to harness
[ -f "$OUT/room_run/END" ] || bash "$OUT/room_run/launch.sh"
"${DRV[@]}" --from visuals
echo; echo "Done: $NAME"
echo "  look at it (Blender):  $OUT/work/video/   and   $OUT/room_run/judge_final/"
echo "  physics (MuJoCo):      $(ls -d "$OUT"/room_run/room/build/v*/mjcf/scene.xml | sort -V | tail -1)"
echo "  report:                $OUT/room_run/LOOP_REPORT.md"
