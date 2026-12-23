"""Video step 14 (b): seed boxes json for orbit_render.py --boxes, 0 model calls.
= every pack.json object box (stage-1 seed: center, size, yaw_deg, category as label, id) + every pack wall as a thin box cut at CUT_M
above the stage-1 floor (same dollhouse cut as the point orbit (a)): center = wall midpoint at floor + CUT/2, size (length, THICK, CUT),
yaw = direction start -> end. CUT_M 2.2 [= orbit_render.py dollhouse cut], THICK 0.08 m [drawing only, arbitrary].
usage: seed_boxes.py <stage1_pack/pack.json> <out.json> [--cut 2.2]
"""
import json, math, sys

p = json.load(open(sys.argv[1]))
cut = float(sys.argv[sys.argv.index("--cut") + 1]) if "--cut" in sys.argv else 2.2
fz = float(p["floor_z_stage1"])
boxes = [{"center": o["box"]["center"], "size": o["box"]["size"], "yaw_deg": o["box"]["yaw_deg"], "label": o["category"], "id": k}
         for k, o in p["objects"].items()]
for w in p["walls"]:
    (x0, y0), (x1, y1) = w["start"], w["end"]
    boxes.append({"center": [(x0 + x1) / 2, (y0 + y1) / 2, fz + cut / 2], "size": [math.hypot(x1 - x0, y1 - y0), 0.08, cut],
                  "yaw_deg": math.degrees(math.atan2(y1 - y0, x1 - x0)), "label": "wall", "id": w["id"]})
json.dump({"frame": "zup", "boxes": boxes,
           "source": f"pack.json objects (stage-1 seed boxes) + walls cut at {cut} m (same dollhouse cut as (a))"}, open(sys.argv[2], "w"), indent=1)
print(len(p["objects"]), "objects +", len(p["walls"]), "walls ->", sys.argv[2])
