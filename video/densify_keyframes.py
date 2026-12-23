"""Video step 5: when the keyframe mapper splits the video into several models (fast pans: too little overlap between keyframes),
add back ALL kept frames around every keyframe that the largest model did not register, then map again (0 model calls).
usage: densify_keyframes.py <select.json> <largest model images.txt> <out list.txt> [--pad 30]
Rule: unregistered keyframes are grouped into runs (consecutive in keyframe order); for each run, every kept frame from (first - PAD) to
(last + PAD) video frames is added [PAD 30 = 1 s at 30 fps, arbitrary]; a run longer than LONG keyframes [40, arbitrary] is a model of its
own (registered elsewhere) -> only its two ends +- PAD are added (the bridge to the largest model), not its whole span. Printed: runs, frames added, new list size.
"""
import json, sys
from pathlib import Path

sel = json.load(open(sys.argv[1])); keys, kept = sel["keyframes"], sel["kept"]
pad = int(sys.argv[sys.argv.index("--pad") + 1]) if "--pad" in sys.argv else 30
L = [l for l in open(sys.argv[2]) if not l.startswith("#")][0::2]
reg = {int(Path(l.split()[9]).stem.split("_")[1]) for l in L if l.strip()}
miss = [k for k in keys if k not in reg]
runs, cur = [], []
for k in keys:
    if k in reg:
        if cur:
            runs.append(cur); cur = []
    else:
        cur.append(k)
if cur:
    runs.append(cur)
add = set()
LONG = 40
for r in runs:
    if len(r) <= LONG:
        add |= {f for f in kept if r[0] - pad <= f <= r[-1] + pad}
    else:
        add |= {f for f in kept if r[0] - pad <= f <= r[0] + pad or r[-1] - pad <= f <= r[-1] + pad}
new = sorted(set(keys) | add)
Path(sys.argv[3]).write_text("".join(f"f_{i:05d}.jpg\n" for i in new))
print(json.dumps({"keyframes": len(keys), "registered_in_largest": len(reg & set(keys)), "unregistered_runs": [[r[0], r[-1], len(r)] for r in runs],
                  "added": len(set(new) - set(keys)), "new_list": len(new), "pad": pad}))
