#!/bin/bash
# mkclip.sh <phone .MOV> <out.mov> <start s> <seconds> [fps 10] - short, thinned test clip of a portrait phone video. Pixels stay sensor-landscape and the
# rotation tag (-90) is written back, as run_video.py decode needs it. No metadata is copied (the original file holds a location tag).
set -euo pipefail
R=$(ffprobe -v error -select_streams v:0 -show_entries stream_side_data=rotation -of default=nw=1:nk=1 "$1" | head -1)
ffmpeg -v error -y -noautorotate -ss "$3" -t "$4" -i "$1" -map 0:v:0 -map_metadata -1 -vf "fps=${5:-10}" -c:v libx264 -crf 14 -pix_fmt yuv420p "$2.tmp.mov"
ffmpeg -v error -y -display_rotation:v:0 "$R" -i "$2.tmp.mov" -map 0:v:0 -map_metadata -1 -c copy "$2"; rm "$2.tmp.mov"
ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames,width,height,avg_frame_rate:stream_side_data=rotation -of default=nw=1 "$2"
