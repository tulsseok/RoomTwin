"""Camera path (0 calls): the scan's own camera walk (cameras.json c2w_gl, frame order = capture order) ->
position and viewing direction smoothed over keyframes (Gaussian, SIGMA keyframes) -> cubic spline at N output frames ->
per output frame {f: 0, lookat, azimuth, elevation, distance (1 m), pos, photo (nearest keyframe)} = the MuJoCo free-camera form that
blend_walk.py CAM_PATH and mj_walk.py read. Roll of the phone dropped (level horizon, landscape 1920x1080).
usage: campath.py <cameras.json> <out.json> <N>"""
import json, sys, math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
SIGMA = 2.0   # [arbitrary] keyframes of smoothing (a hand-held walk shakes)
C = sorted(json.load(open(sys.argv[1]))['cameras'], key=lambda c: int(c['frame']))
N = int(sys.argv[3])
P = np.array([np.asarray(c['c2w_gl'], float)[:3, 3] for c in C])
Fw = np.array([-np.asarray(c['c2w_gl'], float)[:3, 2] for c in C])
P = gaussian_filter1d(P, SIGMA, axis=0, mode='nearest'); Fw = gaussian_filter1d(Fw, SIGMA, axis=0, mode='nearest')
Fw /= np.linalg.norm(Fw, axis=1, keepdims=True)
k = np.arange(len(C)); t = np.linspace(0, len(C) - 1, N)
Pt = CubicSpline(k, P)(t); Ft = CubicSpline(k, Fw)(t); Ft /= np.linalg.norm(Ft, axis=1, keepdims=True)
out = []
for i in range(N):
    f = Ft[i]; az = math.degrees(math.atan2(f[1], f[0])); el = math.degrees(math.asin(max(-1, min(1, f[2]))))
    out.append(dict(f=0, lookat=(Pt[i] + f).tolist(), azimuth=az, elevation=el, distance=1.0, pos=Pt[i].tolist(), photo=int(C[int(round(t[i]))]['frame'])))
json.dump(out, open(sys.argv[2], 'w'))
print('frames', N, 'keyframes', len(C), 'path length m', round(float(np.linalg.norm(np.diff(Pt, axis=0), axis=1).sum()), 2),
      'z range', round(float(Pt[:, 2].min()), 2), round(float(Pt[:, 2].max()), 2), 'el range', round(min(o['elevation'] for o in out), 1), round(max(o['elevation'] for o in out), 1))
