#!/bin/bash
# Video step 5: map on the KEYFRAMES only, reusing the features / matches of run_colmap.sh.
# = copy of db.db (the full mapper may still read the original) + extra matches between each keyframe and its next NB keyframes
# (matches_importer pairs; existing pairs are skipped, so the sequential matches stay) + mapper --image_list_path keyframes.
# The non-keyframes are optional: register them later into the keyframe model with `colmap image_registrator` (+ point_triangulator).
# FIX_F="f,cx,cy,k" (optional env): the shared camera of the db copy is set to these values and the mapper does NOT refine the focal
#   (in one test two keyframe sub-models self-calibrated to f = 1024 and 1655 px on the same phone -> focal unconstrained by a forward-walking
#   video; a fixed focal from an independent estimate keeps one geometry). Radial k is still refined.
# DB_SRC=<db file> (optional env): copy that db (e.g. the db of an earlier keyframe run, with its fixed camera + keyframe matches) and
#   skip the camera fix and the matching (used after densify_keyframes.py).
# usage: run_colmap_keyframes.sh <colmap_dir> <keyframes.txt (one image name per line)> <out name, e.g. sparse_k500> [threads 8] [NB 8]
set -euo pipefail
C=$1; KL=$2; OUTN=$3; T=${4:-8}; NB=${5:-8}
cd "$C"
date '+%T copy db'; cp "${DB_SRC:-db.db}" "db_$OUTN.db"
REF=1
[ -n "${DB_SRC:-}" ] && [ -n "${FIX_F:-}" ] && REF=0
if [ -n "${FIX_F:-}" ] && [ -z "${DB_SRC:-}" ]; then
  python3 - "db_$OUTN.db" "$FIX_F" <<'PY'
import sqlite3, struct, sys
v = [float(x) for x in sys.argv[2].split(",")]
db = sqlite3.connect(sys.argv[1]); n = db.execute("select count(*) from cameras").fetchone()[0]; assert n == 1, n
db.execute("update cameras set params=?, prior_focal_length=1", (struct.pack("<%dd" % len(v), *v),)); db.commit(); print("camera fixed", v)
PY
  REF=0
fi
if [ -z "${DB_SRC:-}" ]; then
python3 - "$KL" "$NB" > "pairs_$OUTN.txt" <<'PY'
import sys
k = [l.strip() for l in open(sys.argv[1]) if l.strip()]; nb = int(sys.argv[2])
for i in range(len(k)):
    for j in range(i + 1, min(len(k), i + 1 + nb)):
        print(k[i], k[j])
PY
date "+%T match $(wc -l < pairs_$OUTN.txt) keyframe pairs"
colmap matches_importer --database_path "db_$OUTN.db" --match_list_path "pairs_$OUTN.txt" --match_type pairs \
  --SiftMatching.use_gpu 0 --SiftMatching.num_threads "$T"
fi
date '+%T mapper start'; mkdir -p "$OUTN"
colmap mapper --Mapper.ba_refine_focal_length $REF --database_path "db_$OUTN.db" --image_path images --image_list_path "$KL" \
  --output_path "$OUTN" --Mapper.num_threads "$T" --Mapper.ba_global_images_ratio 1.2 --Mapper.ba_global_points_ratio 1.2 --Mapper.ba_global_max_num_iterations 30
date '+%T mapper end'
for m in "$OUTN"/*/; do echo "model $m"; colmap model_analyzer --path "$m" 2>&1 | grep -E "Registered|Points|Mean reprojection" | sed 's/.*\] //'; done
