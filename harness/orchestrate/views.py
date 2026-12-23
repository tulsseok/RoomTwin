"""harness/orchestrate/views.py - view tools of the role agents: look down on the room in one coordinate frame, and walk
through it at the scan's own cameras.

Everything is drawn in the ONE scan frame of state.json. 0 model calls, no Blender here:
  plan_map(...)        top-down plan of the room state: walls, object footprints with ids, the judge cameras with their
                       frame numbers (the "walk"). The Cycles top-down render of a built version comes from
                       run.Run.render (build/v<N>/blend/<tag>_top_room.png); the walk renders next to the photos are
                       walk.walk_sheets (photo | render pair sheets at the walk frames, no judgement).
  photo_sheets(...)    the walk photos, upright, frame number on each.
  unit_sheet(...)      photo crops of one structure unit: the frames that see its objects best, each object's measured
                       box outlined with its id (the builder looks at these).
  label_sheet(...)     per-object photo crops + a blank truth form (kind / moving parts / support) for a
                       structure A/B; score_labels reads the filled form against an arm's structure result.
Camera convention = cameras.json 'convention' (twin.measure.cameras/2): uv = K @ (R^T (X - t)) / z in the stored jpg;
upright picture = stored jpg rotated clockwise by display_rot. No scene name or coordinate in this file.
Numbers marked [arbitrary] were set by hand.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CROP_MARGIN = 0.35      # [arbitrary] margin around the unit's projected box, share of its size
MIN_VISIBLE = 0.35      # [arbitrary] share of an object's projected box that must lie inside the picture
PALETTE = [(220, 50, 47), (38, 139, 210), (133, 153, 0), (203, 75, 22), (108, 113, 196), (42, 161, 152), (211, 54, 130), (181, 137, 0)]


def _font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def load_cameras(cameras_json):
    doc = json.loads(Path(cameras_json).read_text())
    scan = Path(doc["scan"])
    if not scan.is_absolute():                    # a sandbox view (scan_view) names its photos relative to itself
        scan = Path(cameras_json).resolve().parent / scan
    return {int(c["frame"]): c for c in doc["cameras"]}, int(doc.get("display_rot", 0)), scan


SCAN_VIEW_KEYS = ("frame", "K", "c2w_cv", "c2w_gl", "width", "height", "image_rotate_ccw")


def scan_view(cameras_json, frames, dest):
    """A sandbox-local copy holding ONLY the given frames (the scan's own cameras.json names the scan folder and lists every
    frame, the final judge's frames included, so the builder sandbox must not get it; cameras reduced to SCAN_VIEW_KEYS, no file paths;
    the photos copied beside it; "scan" = "." relative to the file). Reader: selfcheck -> load_cameras / review_sheet.
    -> path of dest/cameras.json."""
    import shutil
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    cams, rot, scan = load_cameras(cameras_json)
    want = sorted({int(f) for f in frames if int(f) in cams})
    for old in dest.glob("frame_*.jpg"):
        if int(old.stem.split("_")[1]) not in want:
            old.unlink()
    rows = []
    for f in want:
        rows.append({k: cams[f][k] for k in SCAN_VIEW_KEYS if k in cams[f]})
        src, dst = Path(scan) / f"frame_{f:05d}.jpg", dest / f"frame_{f:05d}.jpg"
        if not dst.exists():
            shutil.copyfile(src, dst)
    out = dest / "cameras.json"
    out.write_text(json.dumps({"cameras": rows, "display_rot": int(rot), "scan": "."}, indent=1) + "\n")
    return out


def photo(scan, frame, rot):
    im = Image.open(Path(scan) / f"frame_{int(frame):05d}.jpg").convert("RGB")
    return im.rotate(-rot, expand=True) if rot else im


def corners(pose, size):
    P = np.array(pose, float)
    h = np.array(size, float) / 2
    loc = np.array([[sx * h[0], sy * h[1], sz * h[2], 1.0] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return (P @ loc.T).T[:, :3]


def _upright_uv(uv, w, h, rot):
    u, v = uv[:, 0], uv[:, 1]
    if rot == 90:
        return np.stack([h - v, u], 1), (h, w)
    if rot == 180:
        return np.stack([w - u, h - v], 1), (w, h)
    if rot == 270:
        return np.stack([v, w - u], 1), (h, w)
    return uv, (w, h)


def project_box(cam, rot, pose, size):
    """-> {"box": [x0, y0, x1, y1] normalised in the upright picture (clipped), "visible": share of the unclipped box
    inside the picture, "dist_m"} or None when the object is behind the camera / outside."""
    K = np.array(cam["K"], float)
    T = np.array(cam["c2w_cv"], float)
    X = corners(pose, size)
    pc = (X - T[:3, 3]) @ T[:3, :3]
    if (pc[:, 2] < 0.15).any():
        return None
    uv = (pc @ K.T)
    uv = uv[:, :2] / uv[:, 2:3]
    w, h = int(cam.get("width", 2 * K[0, 2])), int(cam.get("height", 2 * K[1, 2]))
    up, (uw, uh) = _upright_uv(uv, w, h, rot)
    x0, y0, x1, y1 = up[:, 0].min(), up[:, 1].min(), up[:, 0].max(), up[:, 1].max()
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, uw), min(y1, uh)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    vis = (cx1 - cx0) * (cy1 - cy0) / max((x1 - x0) * (y1 - y0), 1e-9)
    return {"box": [round(cx0 / uw, 4), round(cy0 / uh, 4), round(cx1 / uw, 4), round(cy1 / uh, 4)], "visible": round(float(vis), 3),
            "dist_m": round(float(pc[:, 2].mean()), 2)}


# --------------------------------------------------------------------------------------------- plan map (top-down)
def plan_map(objects, walls, cams, frames, out, title="", built=None, px_per_m=70):
    """walls = pack walls [{start, end, id}]; objects = state rows; frames = the walk (judge) frames."""
    pts = [p for w in walls for p in (w["start"], w["end"])]
    for o in objects:
        if o.get("pose") and o.get("size"):
            pts += corners(o["pose"], o["size"])[:, :2].tolist()
    pts = np.array(pts, float)
    lo, hi = pts.min(0) - 0.6, pts.max(0) + 0.6
    W, H = int((hi[0] - lo[0]) * px_per_m), int((hi[1] - lo[1]) * px_per_m)
    top = 46
    im = Image.new("RGB", (W, H + top), (250, 250, 248))
    d = ImageDraw.Draw(im)
    X = lambda p: (float((p[0] - lo[0]) * px_per_m), float(top + (hi[1] - p[1]) * px_per_m))  # noqa: E731  (y up on the page)
    f_s, f_b = _font(13), _font(17)
    d.text((8, 4), title or "plan (top-down), scan frame, metres", fill=(0, 0, 0), font=f_b)
    d.text((8, 26), "grey line = wall, box = measured object (solid = built, dashed id* = not built), blue dot + number = photo frame and its view direction",
           fill=(70, 70, 70), font=f_s)
    for gx in range(math.ceil(lo[0]), math.floor(hi[0]) + 1):
        d.line([X((gx, lo[1])), X((gx, hi[1]))], fill=(232, 232, 228))
        d.text((X((gx, hi[1]))[0] + 2, top + 2), f"x{gx}", fill=(150, 150, 150), font=f_s)
    for gy in range(math.ceil(lo[1]), math.floor(hi[1]) + 1):
        d.line([X((lo[0], gy)), X((hi[0], gy))], fill=(232, 232, 228))
        d.text((2, X((lo[0], gy))[1] - 14), f"y{gy}", fill=(150, 150, 150), font=f_s)
    for w in walls:
        d.line([X(w["start"]), X(w["end"])], fill=(110, 110, 110), width=5)
    order = sorted([o for o in objects if o.get("pose") and o.get("size")], key=lambda o: -(o["size"][0] * o["size"][1]))
    for k, o in enumerate(order):
        c = corners(o["pose"], o["size"])
        foot = [X(c[i]) for i in (0, 2, 6, 4)]
        col = PALETTE[k % len(PALETTE)]
        is_built = built is None or o["id"] in built
        d.polygon(foot, outline=col, fill=None)
        if is_built:
            d.line(foot + [foot[0]], fill=col, width=3)
        cx, cy = np.mean([p[0] for p in foot]), np.mean([p[1] for p in foot])
        d.text((cx - 4 * len(o["id"]), cy - 7), o["id"] + ("" if is_built else "*"), fill=col, font=f_s)
    for f in frames:
        cam = cams.get(int(f))
        if cam is None:
            continue
        T = np.array(cam["c2w_cv"], float)
        p, z = T[:3, 3], T[:3, 2]
        a, b = X(p), X(p + 0.45 * z / max(np.linalg.norm(z[:2]), 1e-6))
        d.line([a, b], fill=(30, 90, 200), width=2)
        d.ellipse([a[0] - 4, a[1] - 4, a[0] + 4, a[1] + 4], fill=(30, 90, 200))
        d.text((a[0] + 5, a[1] - 6), str(int(f)), fill=(30, 90, 200), font=f_s)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return str(out)


# --------------------------------------------------------------------------------------------- photo sheets
def photo_sheets(scan, rot, frames, out_dir, name="walk", per=10, cell_h=420):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f_b = _font(22)
    outs = []
    frames = [int(f) for f in frames]
    for s in range(0, len(frames), per):
        ims = []
        for f in frames[s:s + per]:
            im = photo(scan, f, rot)
            im = im.resize((int(im.width * cell_h / im.height), cell_h))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 92, 30], fill=(0, 0, 0))
            d.text((6, 3), f"f{f}", fill=(255, 255, 255), font=f_b)
            ims.append(im)
        cols = 5
        rows = math.ceil(len(ims) / cols)
        cw = max(i.width for i in ims)
        sh = Image.new("RGB", (cols * (cw + 6), rows * (cell_h + 6)), (255, 255, 255))
        for k, im in enumerate(ims):
            sh.paste(im, ((k % cols) * (cw + 6), (k // cols) * (cell_h + 6)))
        p = out_dir / f"{name}_{s // per + 1:02d}.png"
        sh.save(p)
        outs.append(str(p))
    return outs


def best_frames(objs, cams, rot, k=6, among=None):
    """Frames that see the given objects best: score = sum over objects of visible share x picture area of the box."""
    cand = set(int(f) for o in objs for f in (o.get("frames") or [])) if among is None else set(among)
    cand = [f for f in cand if f in cams] or list(cams)
    scored = []
    for f in cand:
        s, n = 0.0, 0
        for o in objs:
            b = project_box(cams[f], rot, o["pose"], o["size"]) if o.get("pose") else None
            if b and b["visible"] >= MIN_VISIBLE:
                x0, y0, x1, y1 = b["box"]
                s += b["visible"] * (x1 - x0) * (y1 - y0)
                n += 1
        if n:
            scored.append((n, s, f))
    scored.sort(reverse=True)
    picked = []
    for _n, _s, f in scored:                      # spread: not two frames within 2 of each other
        if all(abs(f - g) > 2 for g in picked):
            picked.append(f)
        if len(picked) == k:
            break
    return sorted(picked)


def unit_sheet(unit, objs, cams, rot, scan, out, k=6, cell_h=560, among=None):
    """Photo crops of one unit. -> {"path", "frames"} or None when no frame sees it."""
    frames = best_frames(objs, cams, rot, k, among=among)      # among = the frames agents may see
    if not frames:
        return None
    f_s, f_b = _font(18), _font(22)
    cells = []
    for f in frames:
        im = photo(scan, f, rot)
        d = ImageDraw.Draw(im)
        boxes = []
        for j, o in enumerate(objs):
            b = project_box(cams[f], rot, o["pose"], o["size"]) if o.get("pose") else None
            if not b:
                continue
            x0, y0, x1, y1 = [b["box"][0] * im.width, b["box"][1] * im.height, b["box"][2] * im.width, b["box"][3] * im.height]
            col = PALETTE[j % len(PALETTE)]
            d.rectangle([x0, y0, x1, y1], outline=col, width=5)
            d.rectangle([x0, max(0, y0 - 26), x0 + 13 * len(o["id"]) + 8, max(0, y0 - 26) + 26], fill=col)
            d.text((x0 + 4, max(0, y0 - 26) + 2), o["id"], fill=(255, 255, 255), font=f_s)
            boxes.append((x0, y0, x1, y1))
        if not boxes:
            continue
        bx = np.array(boxes)
        x0, y0, x1, y1 = bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()
        mx, my = CROP_MARGIN * (x1 - x0) + 40, CROP_MARGIN * (y1 - y0) + 40
        crop = im.crop((int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(im.width, x1 + mx)), int(min(im.height, y1 + my))))
        crop = crop.resize((max(1, int(crop.width * cell_h / crop.height)), cell_h))
        d2 = ImageDraw.Draw(crop)
        d2.rectangle([0, crop.height - 30, 92, crop.height], fill=(0, 0, 0))
        d2.text((6, crop.height - 28), f"f{f}", fill=(255, 255, 255), font=f_b)
        cells.append(crop)
    if not cells:
        return None
    cols = 3
    rows = math.ceil(len(cells) / cols)
    cw = max(c.width for c in cells)
    sh = Image.new("RGB", (cols * (cw + 6), 34 + rows * (cell_h + 6)), (255, 255, 255))
    ImageDraw.Draw(sh).text((6, 4), f"unit {unit}: photo crops; coloured box = the MEASURED box of that object (may be wrong), label = object id", fill=(0, 0, 0), font=f_b)
    for i, c in enumerate(cells):
        sh.paste(c, ((i % cols) * (cw + 6), 34 + (i // cols) * (cell_h + 6)))
    if sh.width > 2600:
        sh = sh.resize((2600, int(sh.height * 2600 / sh.width)))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sh.save(out)
    return {"path": str(out), "frames": frames}


# --------------------------------------------------------------------------------------------- frames by rule
# The frames the role agents see while
# building, revising and reviewing are DISJOINT from the final judge's frames, and every frame list is chosen by a rule
# from the scan / room state (no hand-picked frame numbers in the settings file).
def scan_frames(scan):
    """Frames of a scan that have both frame_NNNNN.jpg and .json (= visual_judge.scan_frames: the same walk order)."""
    scan = Path(scan)
    return sorted(int(p.stem.split("_")[1]) for p in scan.glob("frame_*.json") if (scan / (p.stem + ".jpg")).exists())


def judge_frames(frames_from):
    """The final judge's frames (frames.json of the judge dir the post-run judge reuses) -> (set, frames.json doc)."""
    fj = json.loads((Path(frames_from) / "frames.json").read_text())
    return {int(f) for f in fj["frames"]}, fj


def build_frames(cams, judge):
    """Every scan frame the agents may see = the camera frames minus the judge's frames."""
    return sorted(int(f) for f in cams if int(f) not in judge)


def loop_walk(fr, judge_fj):
    """The in-loop walk (planner plan / review pair sheets): as many anchors as the judge, each with its two neighbours
    at the judge's offset, the anchors spread over the walk HALF A STEP after the judge's anchors (judge: position
    (i + 0.5) x step, here (i + 1.0) x step, = visual_judge.choose_frames walk rule shifted); an anchor whose group
    would touch a judge frame moves to the nearest position whose group does not. Rule only: no frame number, no
    scene. fr = scan_frames order. -> {"groups": [{g, anchor, frames}], "frames", "offset", "rule"}."""
    judge = {int(f) for f in judge_fj["frames"]}
    n, off = int(judge_fj.get("n_anchor") or len(judge_fj.get("groups") or [])), int(judge_fj.get("neighbour_offset", 2))
    elig = list(range(off, len(fr) - off))
    if len(elig) < n:
        raise ValueError(f"scan has {len(fr)} frames, too few for {n} loop anchors")
    step = len(elig) / n
    groups, used = [], set()
    for i in range(n):
        p0 = min(len(elig) - 1, int(round((i + 1.0) * step - 0.5)))
        cand = sorted(range(len(elig)), key=lambda q: (abs(q - p0), q))
        for q in cand:
            pos = elig[q]
            fs = [fr[pos - off], fr[pos], fr[pos + off]]
            if not (set(fs) & judge) and not (set(fs) & used):
                groups.append({"g": len(groups) + 1, "anchor": fr[pos], "frames": fs})
                used |= set(fs)
                break
    frames = sorted(used)
    if set(frames) & judge:
        raise AssertionError("loop walk touches a judge frame")
    return {"groups": groups, "frames": frames, "offset": off,
            "rule": "judge anchor count / offset; anchors at (i + 1.0) x step of the walk (judge: i + 0.5); groups disjoint from the judge frames"}


def coverage_frames(objs, cams, rot, allowed, k):
    """Rule for the look-fit / figure frames (A4): the k allowed frames that see the given (built) objects best
    (best_frames score: visible share x picture area, spread over the walk)."""
    return best_frames(objs, cams, rot, k=k, among=allowed)


# --------------------------------------------------------------------------------------------- builder review renders (MuJoCo, 0 calls)
NEAR = 0.01
REVIEW_W = 640            # [arbitrary] render width of one review cell (px)
REVIEW_PHOTOS = 4         # [arbitrary] photo | render pairs per object review sheet


def _cv_cam(cam, W, H):
    """scan camera (K, c2w_cv: x right, y down, z forward) -> MuJoCo free-camera pos / forward / up / frustum at W x H."""
    K = np.array(cam["K"], float)
    T = np.array(cam["c2w_cv"], float)
    w0 = float(cam.get("width", 2 * K[0, 2]))
    s = W / w0
    fx, fy, cx, cy = K[0, 0] * s, K[1, 1] * s, K[0, 2] * s, K[1, 2] * s
    left, right = -cx / fx * NEAR, (W - cx) / fx * NEAR
    top, bottom = cy / fy * NEAR, -(H - cy) / fy * NEAR
    return T[:3, 3], T[:3, 2], -T[:3, 1], ((left + right) / 2, (right - left) / 2, bottom, top)


def _look_cam(pos, target, up_hint, fovy_deg, W, H):
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    fw = target - pos
    fw /= np.linalg.norm(fw)
    up = np.asarray(up_hint, float) - fw * (fw @ np.asarray(up_hint, float))
    up /= max(np.linalg.norm(up), 1e-9)
    t = math.tan(math.radians(fovy_deg) / 2) * NEAR
    return pos, fw, up, (0.0, t * W / H, -t, t)


def _render(mujoco, r, d, cam):
    p, fw, up, fr = cam
    r.update_scene(d)
    for c in r.scene.camera:
        c.pos[:] = p
        c.forward[:] = fw
        c.up[:] = up
        c.frustum_center, c.frustum_width, c.frustum_bottom, c.frustum_top = fr
        c.frustum_near, c.frustum_far = NEAR, 100.0
        c.orthographic = 0
    return Image.fromarray(r.render().copy())


def review_sheet(scene_xml, obj, cams, rot, scan, allowed, out, turn_deg=0, title=""):
    """The builder's look at its own build: photo | render pairs at the allowed frames that
    see the object best (same camera, intrinsics), plus a close-up from the front three-quarter, a side view and a
    top-down view of the object with its neighbours. MuJoCo renderer (colours = the MJCF materials), 0 calls.
    obj = state row (pose, size). -> {"path", "frames"}."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    frames = best_frames([obj], cams, rot, k=REVIEW_PHOTOS, among=allowed)
    W = REVIEW_W
    sizes = set()
    for f in frames:
        c = cams[f]
        sizes.add(int(round(W * float(c.get("height", 2 * c["K"][1][2])) / float(c.get("width", 2 * c["K"][0][2])))))
    H = max(sizes | {W * 3 // 4})
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    f_b = _font(20)
    cells = []
    for f in frames:
        c = cams[f]
        h = int(round(W * float(c.get("height", 2 * c["K"][1][2])) / float(c.get("width", 2 * c["K"][0][2]))))
        r = mujoco.Renderer(m, h, W)
        ren = _render(mujoco, r, d, _cv_cam(c, W, h))
        r.close()
        ren = ren.rotate(-rot, expand=True) if rot else ren
        ph = photo(scan, f, rot).resize(ren.size)
        b = project_box(c, rot, obj["pose"], obj["size"])
        if not b:
            continue
        x0, y0, x1, y1 = b["box"]
        mx, my = CROP_MARGIN * (x1 - x0) + 0.05, CROP_MARGIN * (y1 - y0) + 0.05
        box = (int(max(0, x0 - mx) * ren.width), int(max(0, y0 - my) * ren.height), int(min(1, x1 + mx) * ren.width), int(min(1, y1 + my) * ren.height))
        pair = [ph.crop(box), ren.crop(box)]
        hh = 360
        pair = [p.resize((max(1, int(p.width * hh / p.height)), hh)) for p in pair]
        cell = Image.new("RGB", (pair[0].width + pair[1].width + 6, hh + 28), (255, 255, 255))
        cell.paste(pair[0], (0, 28))
        cell.paste(pair[1], (pair[0].width + 6, 28))
        ImageDraw.Draw(cell).text((4, 2), f"f{f}: photo | your build (same camera)", fill=(0, 0, 0), font=f_b)
        cells.append(cell)
    # close-up / side / top: around the measured box, front = -y of the box turned by turn_deg
    P = np.array(obj["pose"], float)
    ctr, size = P[:3, 3], np.array(obj["size"], float)
    yaw = math.radians(math.degrees(math.atan2(P[1, 0], P[0, 0])) + float(turn_deg))
    front = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    side = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    rad = float(np.linalg.norm(size)) / 2 + 0.05
    dist = rad / math.tan(math.radians(25)) * 1.15
    views_ = [("close-up, front three-quarter (object alone)", ctr + dist * (0.80 * front + 0.45 * side + 0.40 * np.array([0, 0, 1.0])) / 1.0, (0, 0, 1)),
              ("side (object alone)", ctr + dist * side + np.array([0, 0, 0.15 * dist]), (0, 0, 1)),
              ("top-down with neighbours", ctr + np.array([0, 0, 2.2 * dist]) + 0.01 * front, tuple(-front))]
    # the made-up views look from outside the room: walls and ceiling of the shell are hidden there (floor kept)
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm.startswith("shell/") and nm != "shell/floor":
            m.geom_rgba[g, 3] = 0.0
    def top_body(g):
        b = int(m.geom_bodyid[g])
        while b and int(m.body_parentid[b]) != 0:
            b = int(m.body_parentid[b])
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" if b else ""
    others = [g for g in range(m.ngeom) if top_body(g) not in ("", obj["id"])]
    keep = m.geom_rgba[others, 3].copy()
    r = mujoco.Renderer(m, W * 3 // 4, W)
    for name, pos, up in views_:
        m.geom_rgba[others, 3] = keep if name.startswith("top") else 0.0      # close-up / side: the object alone
        im = _render(mujoco, r, d, _look_cam(pos, ctr, up, 50.0, W, W * 3 // 4)).resize((480, 360))
        cell = Image.new("RGB", (480, 388), (255, 255, 255))
        cell.paste(im, (0, 28))
        ImageDraw.Draw(cell).text((4, 2), name, fill=(0, 0, 0), font=f_b)
        cells.append(cell)
    r.close()
    cols = 2
    rows_ = math.ceil(len(cells) / cols)
    cw, chh = max(c.width for c in cells), max(c.height for c in cells)
    sh = Image.new("RGB", (cols * (cw + 8), 40 + rows_ * (chh + 8)), (255, 255, 255))
    ImageDraw.Draw(sh).text((6, 6), title or f"{obj['id']}: your build next to the photos", fill=(0, 0, 0), font=_font(24))
    for i, c in enumerate(cells):
        sh.paste(c, ((i % cols) * (cw + 8), 40 + (i // cols) * (chh + 8)))
    if sh.width > 2400:
        sh = sh.resize((2400, int(sh.height * 2400 / sh.width)))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sh.save(out)
    return {"path": str(out), "frames": frames}


def review_scene(room_dir, fragment, out_dir, neighbours=()):
    """A scene of the room shell + lights + this object's fragment (at its box) + the fragments of the given neighbour
    ids that exist in <room>/source/objects (what is built around it now). S2 writer + program.finish; never the
    room's build folder."""
    from harness.skills.s2_part_mjcf import api as s2
    _, P = s2._parts()
    src = Path(room_dir) / "source"
    objs = [fragment]
    for n in neighbours:
        f = src / "objects" / f"{n}.json"
        if f.is_file() and n != fragment["id"]:
            objs.append(dict(json.loads(f.read_text())["object"], free=False))
    params = {"schema": s2.ROOM_PARAMS_SCHEMA, "name": f"review_{fragment['id']}", "objects": objs}
    for name in ("shell", "lights"):
        f = src / f"{name}.json"
        if f.is_file():
            params[name] = json.loads(f.read_text())
    w = P.write_scene(params, out_dir, extra_parts=s2._registry()[1])
    s2._program().finish(w["scene"], objs, out_dir)
    return w["scene"]


# --------------------------------------------------------------------------------------------- label sheet
# The truth for a structure A/B: a person or the visual judge marks, from the photos only, per object its
# kind, number of moving parts and support. Made BEFORE the arms run; the maker does not see the arms' outputs.
LABEL_COLUMNS = ("object", "label", "sheet", "frames", "kind", "moving_parts", "support", "maker", "note")
LABEL_KINDS = ("fixed", "rigid", "hinged", "sprung", "soft", "cloth", "not_visible")


def label_sheet(objs, cams, rot, scan, out_dir, k=4, among=None):
    """Photo label sheet: per object one crop sheet (unit_sheet of the object alone, the k scan frames that see it best)
    + <out_dir>/labels.tsv, a blank form with LABEL_COLUMNS (kind / moving_parts / support empty; fill: kind in
    LABEL_KINDS; moving_parts = number of doors / drawers / lids / hinged parts seen, or not_visible; support = on:<id> |
    lean:<id> | inside:<id> | floor | wall | not_visible; maker = person or judge name). Objects no frame sees are listed
    with sheet "" and kind not_visible. -> {"tsv", "sheets": {id: path}, "unseen": [ids]}. Reader of the filled form:
    score_labels."""
    out = Path(out_dir)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    rows, sheets, unseen = [], {}, []
    for o in sorted(objs, key=lambda o: o["id"]):
        sh = unit_sheet(o["id"], [o], cams, rot, scan, out / "sheets" / f"{o['id']}.png", k=k, among=among)
        if sh:
            sheets[o["id"]] = sh["path"]
        else:
            unseen.append(o["id"])
        rows.append([o["id"], str(o.get("label", "")), f"sheets/{o['id']}.png" if sh else "", ",".join(str(f) for f in (sh or {}).get("frames", [])),
                     "" if sh else "not_visible", "" if sh else "not_visible", "" if sh else "not_visible", "", ""])
    head = ["# label sheet: fill kind / moving_parts / support from the photo crops ONLY (not from any build or test output).",
            f"# kind in {'|'.join(LABEL_KINDS)}; moving_parts = count of doors / drawers / lids / hinged parts seen or not_visible;",
            "# support = on:<id> | lean:<id> | inside:<id> | floor | wall | not_visible; maker = who filled the row.",
            "\t".join(LABEL_COLUMNS)]
    (out / "labels.tsv").write_text("\n".join(head + ["\t".join(r) for r in rows]) + "\n")
    return {"tsv": str(out / "labels.tsv"), "sheets": sheets, "unseen": unseen}


def read_labels(tsv) -> dict:
    """The filled label form -> {id: {column: value}} (comment lines '#' skipped)."""
    lines = [ln for ln in Path(tsv).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    cols = lines[0].split("\t")
    return {r[0]: dict(zip(cols, r + [""] * (len(cols) - len(r)))) for r in (ln.split("\t") for ln in lines[1:])}


def score_labels(tsv, structure_doc: dict, labels_of=None) -> dict:
    """Score of the structure A/B: the filled form vs one arm's structure result (S3 structure.json: objects {id: {"chosen",
    "status", "consistent", "support"}}). Per visible row: kind right = arm's chosen == photo kind; kind in set = photo kind
    among the arm's consistent kinds; support right = arm's support type (None = as built = on) == photo support type
    (floor / wall count as on). Split by whether the label class is in the code table (candidates.TABLE). Rows with an
    empty or not_visible field are left out of that field's count. -> {"rows": {id: ...}, "kind": {...}, "support": {...}}."""
    from harness.kinds import candidates as K
    lab = read_labels(tsv)
    objs = structure_doc.get("objects") or {}
    rows = {}
    tally = {"kind": {}, "support": {}}

    def add(field, group, ok):
        t = tally[field].setdefault(group, {"right": 0, "visible": 0})
        t["visible"] += 1
        t["right"] += int(bool(ok))
    for oid, lr in sorted(lab.items()):
        a = objs.get(oid)
        if a is None:
            continue
        grp = "in_table" if K.candidates(lr.get("label") or (labels_of or {}).get(oid, ""))["in_table"] else "outside_table"
        row = {"group": grp}
        kv = (lr.get("kind") or "").strip()
        if kv and kv != "not_visible":
            row.update(kind_photo=kv, kind_arm=a.get("chosen"), kind_right=a.get("chosen") == kv, kind_in_set=kv in (a.get("consistent") or []))
            add("kind", grp, row["kind_right"])
            add("kind", "all", row["kind_right"])
        sv = (lr.get("support") or "").strip()
        if sv and sv != "not_visible":
            st = sv.split(":", 1)[0]
            st = "on" if st in ("floor", "wall") else st
            arm = {"lean_proposed": "lean"}.get(a.get("support"), a.get("support")) or "on"
            row.update(support_photo=st, support_arm=arm, support_right=arm == st)
            add("support", grp, row["support_right"])
            add("support", "all", row["support_right"])
        rows[oid] = row
    return {"rows": rows, **tally}


def selfcheck(req):
    """ONE path for the builder's check (used by the harness AND by the builder inside its sandbox, try_build.sh):
    S2 program trial (author, compile, joint sweep, size vs box) -> review scene in the scan frame -> review sheet.
    req = {"obj", "folder", "turn_deg", "out", "ctx", "budget", "room_dir", "cameras_json", "allowed", "neighbours"}.
    -> report (written to <out>/check.json)."""
    from harness.skills.s2_part_mjcf import api as s2
    out = Path(req["out"])
    out.mkdir(parents=True, exist_ok=True)
    prog = s2._program()
    rep = prog.trial(dict(req, out=str(out / "trial")))
    if rep.get("ok"):
        obj = req["obj"]
        md5 = rep["md5"]
        a = s2.author(obj, prog.PART_NAME, {"dir": str(Path(req["folder"]).resolve()), "md5": md5, "oid": obj["id"], "obj": req.get("ctx") or {},
                                            **({"budget": req["budget"]} if req.get("budget") else {})}, int(req.get("turn_deg", 0)))
        sc = review_scene(req["room_dir"], dict(a["fragment"], free=False), out / "scene", req.get("neighbours") or [])
        cams, rot, scan = load_cameras(req["cameras_json"])
        try:
            rv = review_sheet(sc, obj, cams, rot, scan, [int(f) for f in req["allowed"]], out / "review.png", int(req.get("turn_deg", 0)))
            rep["review"] = rv
        except Exception as e:  # noqa: BLE001 - a render failure is reported, the build itself stands
            rep["review_error"] = f"{e.__class__.__name__}: {e}"
    (out / "check.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    return rep


def main(argv=None):
    """python -m harness.orchestrate.views selfcheck <req.json>   (MUJOCO_GL=egl; writes <out>/check.json)"""
    import os
    import sys
    os.environ.setdefault("MUJOCO_GL", "egl")
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] != "selfcheck":
        print(main.__doc__)
        return 2
    req = json.loads(Path(argv[1]).read_text())
    try:
        rep = selfcheck(req)
    except Exception as e:  # noqa: BLE001 - the error is the report
        import traceback
        rep = {"ok": False, "refused": f"{e.__class__.__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
        Path(req["out"]).mkdir(parents=True, exist_ok=True)
        (Path(req["out"]) / "check.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({k: rep.get(k) for k in ("ok", "refused", "size_vs_box", "joint_sweep")}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
