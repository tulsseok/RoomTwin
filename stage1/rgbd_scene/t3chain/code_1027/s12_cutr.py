"""Step c2: CuTR (rgbd weights, local) on ALL frames of the scene + the cross-frame fusion.
Runs s1_cutr.main() (b2b_fuse.FUSE: score >= 0.25, assoc IoU 0.25, kept >= 3 frames)
with the scene name / scan dir / frame count of s12_scene.setup. 0 LLM calls; GPU (CUDA_VISIBLE_DEVICES), CUBIFY_ROOT, CUTR_CKPT.
usage: <python with torch> -I s12_cutr.py <scene> <out_root>   (writes <out_root>/cutr)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_cutr as S1  # noqa: E402
import s12_scene as SC  # noqa: E402


def main():
    scene, root = sys.argv[1], Path(sys.argv[2])
    cfg = SC.setup(scene, root)
    S1.SCENE = scene
    assert S1.C.SCENES[scene]["a"] == SC.T.SCAN and S1.T is SC.T and S1.T.N_FRAMES == cfg["n_frames"]
    print("scene", scene, "scan", SC.T.SCAN, "frames", SC.T.N_FRAMES, flush=True)
    sys.argv = [sys.argv[0], str(root / "cutr")]
    S1.main()


if __name__ == "__main__":
    main()
