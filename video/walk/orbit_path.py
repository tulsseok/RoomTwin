"""orbit_render.py's camera path (cam_orbit.json) -> the MuJoCo free-camera path that walk/blend_walk.py CAM_PATH reads (0 calls), so the
final-room orbit (MJCF materials, Blender) uses the SAME path as the point / seed orbits. usage: orbit_path.py <cam_orbit.json> <out.json> <N>
Same maths as orbit_render.py: frame f at angle 2 pi turns f / N, pos = centre + radius (cos, sin) at 'height', look-at = (centre x, y, look_z)."""
import json, math, sys
import numpy as np
cam = json.load(open(sys.argv[1])); N = int(sys.argv[3]); out = []
lk = np.array([cam["centre"][0], cam["centre"][1], cam["look_z"]])
for f in range(N):
    t = 2 * math.pi * cam["turns"] * f / N
    p = np.array([cam["centre"][0] + cam["radius"] * math.cos(t), cam["centre"][1] + cam["radius"] * math.sin(t), cam["height"]])
    d = lk - p; L = float(np.linalg.norm(d)); fw = d / L
    out.append(dict(f=0, lookat=lk.tolist(), azimuth=math.degrees(math.atan2(fw[1], fw[0])), elevation=math.degrees(math.asin(fw[2])), distance=L, pos=p.tolist()))
json.dump(out, open(sys.argv[2], "w")); print("frames", N)
