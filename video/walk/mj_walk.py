"""MuJoCo native render along cam_path.json (0 calls): scene xml at its settled qpos (room at rest, no robot), mujoco.Renderer
1920x1080, vertical fov FOVY, the model's own lights / materials; frames -> PNG dir. usage: mj_walk.py <scene.xml> <qpos.npy> <cam_path.json> <out dir> [first last]"""
import sys, os, json
import numpy as np, mujoco as mj
from PIL import Image
FOVY = 50.0   # [arbitrary] same value in the Blender job
sc, qp, cp, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
m = mj.MjModel.from_xml_path(sc); d = mj.MjData(m)
d.qpos[:] = np.load(qp); d.qvel[:] = 0; mj.mj_forward(m, d)
HIDE = [x for x in os.environ.get('HIDE_BODIES', '').split(',') if x]   # bodies not drawn in the video -> geom group 5 (not drawn)
for g in range(m.ngeom):
    if (m.body(int(m.body_rootid[m.geom_bodyid[g]])).name or '') in HIDE:
        m.geom_group[g] = 5
m.vis.global_.offwidth, m.vis.global_.offheight, m.vis.global_.fovy = 1920, 1080, FOVY
m.vis.quality.shadowsize = 8192
r = mj.Renderer(m, 1080, 1920)
P = json.load(open(cp)); a, b = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, len(P))
cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
for i in range(a, b):
    e = P[i]; cam.lookat[:] = e['lookat']; cam.distance = e['distance']; cam.azimuth = e['azimuth']; cam.elevation = e['elevation']
    r.update_scene(d, cam); Image.fromarray(r.render()).save(f'{out}/{i:04d}.png')
print('done', b - a)
