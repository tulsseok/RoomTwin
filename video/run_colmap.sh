#!/bin/bash
# Video step 4: COLMAP 3.9.1 (CPU) SfM on the kept frames. One shared SIMPLE_RADIAL camera; sequential matcher (video order).
# NO_MAPPER=1 (run_video.py default): stop after the matching (features + matches in db.db for run_colmap_keyframes.sh); the full
#   incremental mapper on every kept frame took > 1.5 h on a 2200-frame video and split at the same place as the keyframe mapper.
set -e
C=$1   # colmap dir with images/
T=20
PRIOR=${PRIOR:?focal prior f,cx,cy,k}
cd $C
date '+%T extract start'
colmap feature_extractor --database_path db.db --image_path images --ImageReader.single_camera 1 --ImageReader.camera_model SIMPLE_RADIAL --ImageReader.camera_params "$PRIOR" \
  --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads $T --SiftExtraction.max_image_size 1280 --SiftExtraction.max_num_features 4096
date '+%T match start'
colmap sequential_matcher --database_path db.db --SiftMatching.use_gpu 0 --SiftMatching.num_threads $T --SequentialMatching.overlap 12 \
  --SequentialMatching.quadratic_overlap 1 --SequentialMatching.loop_detection 0
[ "${NO_MAPPER:-0}" = 1 ] && { date '+%T done (NO_MAPPER)'; exit 0; }
date '+%T mapper start'
mkdir -p sparse
colmap mapper --Mapper.ba_refine_focal_length 1 --database_path db.db --image_path images --output_path sparse --Mapper.num_threads $T --Mapper.ba_global_images_ratio 1.2 \
  --Mapper.ba_global_points_ratio 1.2 --Mapper.ba_global_max_num_iterations 30
date '+%T mapper end'
for m in sparse/*/; do colmap model_analyzer --path $m 2>&1 | tail -12; done
date '+%T done'
