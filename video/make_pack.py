"""Video step 11: the harness input pack (HARNESS_PACK + HARNESS_CAMERAS) of a scene, 0 model calls.
usage: PYTHONPATH=<repo>/src <pipeline python> make_pack.py <scan_dir> <stage1_dir (t3_input/<scene>)> <out_dir>
          [--copy <new dir for the stage-1 copy> --v1 <T3_V1 dir> --person-mask <G-SAM evidence dir = LR_T3_PERSON_MASK>
           [--frame-refs-py <python>]] [--cameras-scan <scan dir>] [--cameras-all-scan <scan dir>]
   -> out_dir/cameras.json, room_frame.json, stage1_pack/{pack.json, own_points.npz, PACK.sha256, WHERE.json}
The stage-1 list has no "frame_refs" (which frames show an object), and without them the pack links no photo to any object. So, with
--copy, the stage-1 dir is COPIED (every file; the original is never touched),
`stage1/rgbd_scene/prep_inputs_framerefs.py frame_refs <v1> <scan> <stage-1 list> <copy>/inventory_list.json`
adds frame_refs (0 calls; LR_T3_PERSON_MASK = --person-mask, the stage-1 G-SAM evidence), the inventory_list.json line of the copy's
SHA256SUMS.txt is updated, PROVENANCE.txt is written, and the pack is built from the copy. A copy that already has frame_refs +
PROVENANCE.txt is reused (resume). Without --copy a list without frame_refs stops here (exit 3).
"""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

from litereality_agent.twin.measure import cameras as C
from litereality_agent.twin.measure import room_frame as RF
from litereality_agent.twin.measure import stage1_pack as SP


def opt(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def has_refs(d):
    return "frame_refs" in json.loads((Path(d) / "inventory_list.json").read_text())


def add_frame_refs(scan, stage1, copy, v1, mask, py):
    copy = Path(copy)
    if copy.exists():
        if (copy / "PROVENANCE.txt").is_file() and has_refs(copy):
            print(f"frame_refs copy reused: {copy}"); return copy
        raise SystemExit(f"{copy} exists without frame_refs / PROVENANCE.txt (never overwritten)")
    copy.mkdir(parents=True)
    for p in sorted(Path(stage1).iterdir()):
        if p.is_file() and p.name != "inventory_list.json":
            shutil.copy2(p, copy / p.name)
    env = {"HOME": os.environ.get("HOME", ""), "LANG": "C.UTF-8", "PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(REPO / "src"),
           "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4", "CUDA_VISIBLE_DEVICES": "", "LR_T3_PERSON_MASK": str(mask)}
    cmd = [py, str(REPO / "stage1/rgbd_scene/prep_inputs_framerefs.py"), "frame_refs", str(v1), str(scan),
           str(Path(stage1) / "inventory_list.json"), str(copy / "inventory_list.json")]
    print("frame_refs:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    sys.stdout.write(r.stdout); sys.stderr.write(r.stderr[-4000:])
    if r.returncode != 0:
        raise SystemExit(f"prep_inputs_framerefs.py failed rc {r.returncode}")
    res = json.loads([l for l in r.stdout.splitlines() if l.startswith("{")][-1])
    sh = copy / "SHA256SUMS.txt"
    if sh.is_file():
        new = hashlib.sha256((copy / "inventory_list.json").read_bytes()).hexdigest()
        lines = [f"{new}  inventory_list.json" if l.split()[-1:] == ["inventory_list.json"] else l for l in sh.read_text().splitlines()]
        sh.chmod(0o644); sh.write_text("\n".join(lines) + "\n")
    (copy / "PROVENANCE.txt").write_text(
        f"copy of {stage1} (every file); inventory_list.json = that stage-1 list + frame_refs via "
        f"`prep_inputs_framerefs.py frame_refs` (0 calls, LR_T3_PERSON_MASK={mask}, v1 {v1}, scan {scan}); SHA256SUMS line updated; "
        f"boxes {res.get('boxes')} masked {res.get('masked_boxes')}; video/make_pack.py\n")
    return copy


scan, stage1, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
if out.exists() and any(out.iterdir()):
    raise SystemExit(f"{out} exists and is not empty (never overwritten)")
if not has_refs(stage1):
    if not opt("--copy"):
        print(f"stage-1 list {stage1}/inventory_list.json has no frame_refs: give --copy/--v1/--person-mask", file=sys.stderr)
        sys.exit(3)
    stage1 = str(add_frame_refs(scan, stage1, opt("--copy"), opt("--v1"), opt("--person-mask"),
                                opt("--frame-refs-py") or sys.executable))
res = {"stage1_dir": stage1, "cameras": C.write_cameras(opt("--cameras-scan") or scan, out / "cameras.json")}   # harness cameras = --cameras-scan (__A: usable poses)
if opt("--cameras-all-scan"):   # provenance only (no reader): every scan frame incl. pose_unreliable ones (__ALL)
    res["cameras_all"] = C.write_cameras(opt("--cameras-all-scan"), out / "cameras_all.json")
cams = C.load_cameras(out / "cameras.json")["doc"]["cameras"]
res["room_frame"] = RF.write_room_frame(stage1, out / "room_frame.json", cams)
res["pack"] = SP.build_pack(stage1, out / "cameras.json", out / "stage1_pack", out / "room_frame.json", wall_test_dir=None, wall_test_checks=None)
print(json.dumps(res, indent=1, default=str))
