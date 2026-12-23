"""MuJoCo native render at each scan photo's own camera (c2w_gl incl. roll, vertical fov), sensor orientation W x H (0 calls):
mjvScene GL cameras overwritten after update_scene (pos, forward, up, frustum). usage: mj_photo.py <scene.xml> <qpos.npy> <cam_photo.json> <out dir> W H"""
import sys, os, json, math
import numpy as np, mujoco as mj
from PIL import Image
sc, qp, cp, out, W, H = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
os.makedirs(out, exist_ok=True)
m = mj.MjModel.from_xml_path(sc); d = mj.MjData(m); d.qpos[:] = np.load(qp); d.qvel[:] = 0; mj.mj_forward(m, d)
HIDE = [x for x in os.environ.get('HIDE_BODIES', '').split(',') if x]   # bodies not drawn in the video -> geom group 5 (not drawn)
for g in range(m.ngeom):
    if (m.body(int(m.body_rootid[m.geom_bodyid[g]])).name or '') in HIDE:
        m.geom_group[g] = 5
m.vis.global_.offwidth, m.vis.global_.offheight = max(W, 640), max(H, 480)
r = mj.Renderer(m, H, W); cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
for i, e in enumerate(json.load(open(cp))):
    M = np.asarray(e['c2w'], float); cam.lookat[:] = M[:3, 3] - M[:3, 2]; cam.distance = 1.0
    r.update_scene(d, cam)
    zn = m.vis.map.znear * m.stat.extent; top = zn * math.tan(math.radians(e['fovy']) / 2)
    for g in r.scene.camera:
        g.pos[:] = M[:3, 3]; g.forward[:] = -M[:3, 2]; g.up[:] = M[:3, 1]
        g.frustum_near = zn; g.frustum_far = 50.0; g.frustum_top = top; g.frustum_bottom = -top; g.frustum_center = 0.0; g.frustum_width = top * W / H
    Image.fromarray(r.render()).save(f'{out}/{i:04d}.png')
print('done')
