"""One-state replay dir for export_walk.py (model.mjb, states.npz with 1 frame of geom_xpos / geom_xmat / flexvert_xpos at the
settled qpos, gnames, cam.json for the job's fov / aspect, log.json without a near clip = whole objects). usage: mkrec.py <scene.xml> <qpos.npy> <dst> <fovy>"""
import sys, os, json
import numpy as np, mujoco as mj
sc, qp, dst, fovy = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
os.makedirs(dst, exist_ok=False)
m = mj.MjModel.from_xml_path(sc); d = mj.MjData(m); d.qpos[:] = np.load(qp); d.qvel[:] = 0; mj.mj_forward(m, d)
mj.mj_saveModel(m, os.path.join(dst, 'model.mjb'), None)
gn = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or '' for g in range(m.ngeom)]
np.savez_compressed(os.path.join(dst, 'states.npz'), xpos=d.geom_xpos[None].astype(np.float32), xmat=d.geom_xmat[None].astype(np.float32),
                    flex=d.flexvert_xpos[None].astype(np.float32), gnames=np.array(gn))
json.dump(dict(lookat=[0, 0, 0], azimuth=0.0, elevation=0.0, distance=1.0, fovy=fovy, wh=[1920, 1080], view='scan_walk'), open(os.path.join(dst, 'cam.json'), 'w'))
json.dump({'camera': {'znear_m': None}, 'scene': sc, 'qpos': qp}, open(os.path.join(dst, 'log.json'), 'w'))
print('rec', dst, 'ngeom', m.ngeom, 'nflexvert', m.nflexvert)
