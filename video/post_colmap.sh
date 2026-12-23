#!/bin/bash
# Helper (not called by run_video.py): pick the COLMAP model with the most registered images, undistort to PINHOLE, export both as text.
# usage: post_colmap.sh <colmap_dir> [models dir, default sparse]   -> <colmap_dir>/sparse_txt (distorted model), <colmap_dir>/undistorted/{images,sparse_txt}
set -euo pipefail
C=$1; SP=${2:-sparse}; cd "$C"
best=""; bn=0
for m in "$SP"/*/; do n=$(colmap model_analyzer --path "$m" 2>&1 | grep -oP 'Registered images: \K[0-9]+' || echo 0); echo "model $m registered $n"; [ "$n" -gt "$bn" ] && { bn=$n; best=$m; }; done
echo "best $best ($bn registered)"
mkdir -p sparse_txt
colmap model_converter --input_path "$best" --output_path sparse_txt --output_type TXT
colmap image_undistorter --image_path images --input_path "$best" --output_path undistorted --output_type COLMAP
mkdir -p undistorted/sparse_txt
colmap model_converter --input_path undistorted/sparse --output_path undistorted/sparse_txt --output_type TXT
colmap model_analyzer --path "$best" 2>&1 | grep -E "Cameras|Images|Registered|Points|Observations|Mean" | sed 's/.*\] //'
