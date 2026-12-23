"""Whole-scene per-object photo check sheets (0 calls). For every object of a harness room (state.json): the scan photo
where its box projects most centrally (among the photo cameras of cam_photo.json, in front of the camera, box centre inside the image) next to
the MuJoCo render at the same camera (mj_photo.py output), the object's box drawn on both (green = built with parts, orange = no parts).
Upright (rotated by display_rot). N objects per sheet. usage: object_sheets.py <state.json> <cam_photo.json> <mj photo dir> <out dir> [N 8]
-> <out>/sheet_NN.jpg + objects.json (object -> chosen frame, built yes/no)."""
import json, sys, math
from pathlib import Path
import numpy as np
import cv2

st, cp, mjd, out = sys.argv[1:5]; N = int(sys.argv[5]) if len(sys.argv) > 5 else 8
out = Path(out); out.mkdir(parents=True, exist_ok=True)
objs = json.load(open(st))["objects"]; C = json.load(open(cp))
img0 = cv2.imread(C[0]["image"]); H, W = img0.shape[:2]


def project(c, P):
    T = np.array(c["c2w"]); R = T[:3, :3] @ np.diag([1, -1, -1]); t = T[:3, 3]      # GL -> CV
    f = H / 2 / math.tan(math.radians(c["fovy"]) / 2)
    X = (P - t) @ R
    z = X[:, 2]; uv = np.stack([f * X[:, 0] / np.maximum(z, 1e-6) + W / 2, f * X[:, 1] / np.maximum(z, 1e-6) + H / 2], 1)
    return uv, z


def corners(o):
    T = np.array(o["pose"]); s = np.array(o["size"]) / 2
    L = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
    return L @ T[:3, :3].T + T[:3, 3]


rows, pick = [], {}
for o in objs:
    if not o.get("pose") or not o.get("size"):
        pick[o["id"]] = None; continue
    P = corners(o); cen = P.mean(0, keepdims=True); best = None
    for i, c in enumerate(C):
        uv, z = project(c, cen)
        if z[0] <= 0.3 or not (0 <= uv[0, 0] < W and 0 <= uv[0, 1] < H):
            continue
        d = math.hypot(uv[0, 0] - W / 2, uv[0, 1] - H / 2) / max(W, H) + 0.05 * z[0]     # central + near
        if best is None or d < best[0]:
            best = (d, i)
    pick[o["id"]] = None if best is None else best[1]
    rows.append(o)
json.dump({k: (None if v is None else {"cam_index": v, "scan_frame": C[v]["frame"]}) for k, v in pick.items()} | {"_built": {o["id"]: bool(o.get("parts")) for o in objs}},
          open(out / "objects.json", "w"), indent=1)
tiles = []
for o in objs:
    i = pick.get(o["id"])
    col = (0, 200, 0) if o.get("parts") else (0, 140, 255)
    if i is None:
        t = np.full((480, 2 * 270, 3), 255, np.uint8); cv2.putText(t, f"{o['id']}: not seen / no pose", (10, 240), 0, 0.6, (0, 0, 0), 2)
        tiles.append(t); continue
    c = C[i]; uv, z = project(c, corners(o))
    pane = []
    for im in (cv2.imread(c["image"]), cv2.resize(cv2.imread(f"{mjd}/{i:04d}.png"), (W, H))):
        im = im.copy()
        if (z > 0).all():
            q = uv.astype(int)
            for a in range(8):
                for b in range(a + 1, 8):
                    if bin(a ^ b).count("1") == 1:
                        cv2.line(im, tuple(q[a]), tuple(q[b]), col, 4)
        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE); pane.append(cv2.resize(im, (270, 480)))
    t = np.hstack(pane); cv2.rectangle(t, (0, 0), (539, 26), (255, 255, 255), -1)
    cv2.putText(t, f"{o['id']} ({o.get('label')}) f{c['frame']}", (4, 19), 0, 0.55, (0, 0, 0), 1)
    tiles.append(t)
for k in range(0, len(tiles), N):
    T = tiles[k:k + N] + [np.full((480, 540, 3), 255, np.uint8)] * (N - len(tiles[k:k + N]))
    sheet = np.vstack([np.hstack(T[r * 4:(r + 1) * 4]) for r in range(N // 4)])
    cv2.imwrite(str(out / f"sheet_{k // N:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(len(objs), "objects;", sum(v is None for v in pick.values()), "without a frame")
