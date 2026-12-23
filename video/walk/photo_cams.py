"""Scan photo cameras for the photo | MuJoCo | Blender comparison (0 calls): pack cameras.json -> [{c2w (OpenGL, world), fovy (vertical, of
the stored sensor-orientation jpg), frame, image}] for every STEP-th scan frame (the format mj_photo.py / blend_walk.py CAM_C2W_PATH /
compose.py cmp read). usage: photo_cams.py <cameras.json> <out.json> [STEP]"""
import json, math, sys
from pathlib import Path
doc = json.load(open(sys.argv[1])); step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
scan = Path(doc["scan"]); out = []
for c in sorted(doc["cameras"], key=lambda c: int(c["frame"]))[::step]:
    H = c.get("height") or 2 * c["K"][1][2]
    out.append(dict(c2w=c["c2w_gl"], fovy=math.degrees(2 * math.atan(H / 2 / c["K"][1][1])), frame=int(c["frame"]), image=str(scan / f"frame_{int(c['frame']):05d}.jpg")))
json.dump(out, open(sys.argv[2], "w")); print(len(out), "cameras; fovy", round(out[0]["fovy"], 2))
