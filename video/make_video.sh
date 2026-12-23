#!/bin/bash
# Encode rendered frames to mp4 with a small corner label, and a frames.png contact sheet (8 evenly spaced frames).
# usage: make_video.sh <render_dir with frames/NNNN.png> "<label>" [fps]
#        make_video.sh combine <out.mp4> <a.mp4> <b.mp4> [<c.mp4> ...]   (side by side, same height; shortest length)
set -euo pipefail
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
if [ "$1" = combine ]; then
  OUT=$2; shift 2; n=$#; IN=(); for f in "$@"; do IN+=(-i "$f"); done
  ffmpeg -v error -y "${IN[@]}" -filter_complex "hstack=inputs=$n" -c:v libx264 -pix_fmt yuv420p -crf 20 "$OUT"
  ffmpeg -v error -y -i "$OUT" -vf "select='not(mod(n\,90))',scale=iw/2:-2,tile=2x4" -frames:v 1 "${OUT%.mp4}_frames.png"
  echo "$OUT"; exit 0
fi
D=$1; LAB=${2:-}; FPS=${3:-30}
ffmpeg -v error -y -framerate "$FPS" -i "$D/frames/%04d.png" \
  -vf "drawtext=fontfile=$FONT:text='$LAB':x=12:y=h-th-12:fontsize=20:fontcolor=black:box=1:boxcolor=white@0.6:boxborderw=4" \
  -c:v libx264 -pix_fmt yuv420p -crf 20 "$D/orbit.mp4"
N=$(ls "$D/frames" | wc -l); STEP=$(( N / 8 > 0 ? N / 8 : 1 ))
ffmpeg -v error -y -i "$D/orbit.mp4" -vf "select='not(mod(n\,$STEP))',scale=640:-2,tile=4x2" -frames:v 1 "$D/frames.png"
echo "$D/orbit.mp4 $D/frames.png"
