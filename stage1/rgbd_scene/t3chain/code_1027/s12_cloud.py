"""Step c1: RGB-D fused depth cloud of the scene (input of the F1 structure planes).
Runs s2_cloud.main() (conf >= 1, 1 cm voxel, all frames) on the scan set by s12_scene.setup.
0 model calls, CPU.  usage: <py> -I s12_cloud.py <scene> <out_root>   (writes <out_root>/cloud)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s2_cloud as S2  # noqa: E402
import s12_scene as SC  # noqa: E402


def main():
    scene, root = sys.argv[1], Path(sys.argv[2])
    cfg = SC.setup(scene, root)
    assert S2.T is SC.T and S2.T.N_FRAMES == cfg["n_frames"]
    print("scene", scene, "scan", SC.T.SCAN, "frames", SC.T.N_FRAMES, flush=True)
    sys.argv = [sys.argv[0], str(root / "cloud")]
    S2.main()


if __name__ == "__main__":
    main()
