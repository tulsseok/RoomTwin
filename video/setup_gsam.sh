#!/bin/bash
# The Grounded-SAM source that the gsam step needs, cloned and built once (0 model calls; safe to run again).
# Why a patch: GroundingDINO's CUDA extension _C does not build with recent torch until the two AT_DISPATCH lines use value.scalar_type()
# instead of value.type() (torch API change; the kernel stays the same). The original file is kept as ms_deform_attn_cuda.cu.orig_126abe63.
# Steps (each skipped when already done): 1 clone + checkout 126abe63 (only if DIR is absent); 2 the patch (only if the .orig file is
# absent; refuses when the file differs from the expected original lines); 3 build _C in place (only if no _C*.so);
# 4 verify: import groundingdino._C and segment_anything (always).
# usage: [CUDA_HOME=/usr/local/cuda] [MEM=12G] bash setup_gsam.sh [DIR, default GROUNDED_SAM_ROOT of config.env]
#   CUDA_HOME = the CUDA toolkit used for the build; its version should match the torch of ROOMTWIN_GSAM_PY.
#   VERIFY_ONLY=1 -> step 4 only (never clones / builds).   Prints "GSAM OK <DIR>" on success.
set -euo pipefail
. "$(dirname "$0")/common.sh"
DIR=${1:-${GROUNDED_SAM_ROOT:?set GROUNDED_SAM_ROOT in config.env (see config.example.env)}}
need ROOMTWIN_GSAM_PY "Grounded-SAM python"; GS=$ROOMTWIN_GSAM_PY
COMMIT=126abe633ffe333e16e4a0a4e946bc1003caf757
CU=GroundingDINO/groundingdino/models/GroundingDINO/csrc/MsDeformAttn/ms_deform_attn_cuda.cu
if [ "${VERIFY_ONLY:-0}" != 1 ]; then
  if [ ! -d "$DIR" ]; then
    echo "== clone Grounded-Segment-Anything -> $DIR @ ${COMMIT:0:8}"
    git clone -q https://github.com/IDEA-Research/Grounded-Segment-Anything.git "$DIR"
    git -C "$DIR" checkout -q "$COMMIT"
  fi
  [ "$(git -C "$DIR" rev-parse HEAD)" = "$COMMIT" ] || { echo "REFUSED: $DIR is not at $COMMIT"; exit 3; }
  if [ ! -f "$DIR/$CU.orig_126abe63" ]; then
    n=$(grep -c 'AT_DISPATCH_FLOATING_TYPES(value.type(),' "$DIR/$CU" || true)
    [ "$n" = 2 ] || { echo "REFUSED: expected 2 AT_DISPATCH value.type() lines in $CU, found $n"; exit 3; }
    cp "$DIR/$CU" "$DIR/$CU.orig_126abe63"
    sed -i 's/AT_DISPATCH_FLOATING_TYPES(value.type(),/AT_DISPATCH_FLOATING_TYPES(value.scalar_type(),/' "$DIR/$CU"
    echo "== patched 2 lines value.type() -> value.scalar_type() (original kept: $CU.orig_126abe63)"
  fi
  if ! ls "$DIR"/GroundingDINO/groundingdino/_C*.so >/dev/null 2>&1; then
    echo "== build GroundingDINO _C ($(date +%T))"
    cap "${MEM:-12G}"
    ( cd "$DIR/GroundingDINO" && "${CAP[@]}" env CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" "$GS" setup.py build_ext --inplace ) \
        > "$DIR/../gdino_build_$(date +%m%d_%H%M%S).log" 2>&1 \
      || { echo "REFUSED: _C build failed (log $DIR/../gdino_build_*.log; CUDA_HOME=${CUDA_HOME:-/usr/local/cuda})"; exit 4; }
  fi
fi
cd /tmp
GROUNDED_SAM_ROOT="$DIR" "$GS" -c "
import sys, os; r = os.environ['GROUNDED_SAM_ROOT']
sys.path[:0] = [os.path.join(r, 'GroundingDINO'), os.path.join(r, 'segment_anything'), r]
import torch; import groundingdino._C as c; import segment_anything as s
print('GSAM OK', r, os.path.basename(c.__file__), os.path.dirname(s.__file__))"
