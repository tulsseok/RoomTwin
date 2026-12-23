"""add_walls.py <stage-1 chain dir> - TEST INPUT ONLY: a few-second clip never sees a closed room, and stage-1 step c6 needs one closed outline
(it stops with a message otherwise). This adds four plain walls + a ceiling around the clip's own points to the c1 cloud; c6 and
everything after it then run unchanged. The original cloud stays next to it (*.orig)."""
import json, math, shutil, sys
from pathlib import Path
import numpy as np, open3d as o3d
c = Path(sys.argv[1]) / "in_root/cloud"; f = c / "cloud_zup.ply"
if not (c / "cloud_zup.ply.orig").exists(): shutil.copy2(f, c / "cloud_zup.ply.orig")
pc = o3d.io.read_point_cloud(str(f)); X = np.asarray(pc.points); a = math.radians(json.loads((c / "cloud_report.json").read_text())["room_yaw_deg"])
R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); Q = X[:, :2] @ R                 # room axes
lo, hi = np.percentile(Q, 3, axis=0) - 0.1, np.percentile(Q, 97, axis=0) + 0.1
z0 = float(np.percentile(X[:, 2], 1)); z1 = z0 + max(2.6, float(np.percentile(X[:, 2], 99)) - z0); s = 0.02
g = lambda p, q: np.arange(p, q + s, s)                                                                   # noqa: E731
P = []
for x in (lo[0], hi[0]): u, z = np.meshgrid(g(lo[1], hi[1]), g(z0, z1)); P.append(np.c_[np.full(u.size, x), u.ravel(), z.ravel()])
for y in (lo[1], hi[1]): u, z = np.meshgrid(g(lo[0], hi[0]), g(z0, z1)); P.append(np.c_[u.ravel(), np.full(u.size, y), z.ravel()])
u, v = np.meshgrid(g(lo[0], hi[0]), g(lo[1], hi[1])); P.append(np.c_[u.ravel(), v.ravel(), np.full(u.size, z1)])
P = np.concatenate(P); P[:, :2] = P[:, :2] @ R.T
inside = (Q >= lo).all(1) & (Q <= hi).all(1) & (X[:, 2] < z1)
N = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.r_[X[inside], P]))
if pc.has_colors(): N.colors = o3d.utility.Vector3dVector(np.r_[np.asarray(pc.colors)[inside], np.full((len(P), 3), 0.8)])
o3d.io.write_point_cloud(str(f), N); print("room", (hi - lo).round(2), "m, height", round(z1 - z0, 2), "added", len(P), "points, kept", int(inside.sum()), "of", len(X))
