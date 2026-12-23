"""S6 CLI. Run with the MuJoCo python (harness/runner/base.py MUJOCO_PYTHON) inside a systemd-run scope.
  cli.py fit SCENE.xml JOINT [--q-rest RAD] [--t-close S] [--zeta Z] [--measured] [--out OUT.xml] [--object ID --room ROOM_DIR]
  cli.py ringdown SCENE.xml JOINT --q-start RAD [--t-end S]
Prints one JSON object. With --object / --room the fitted values are also written to the room state through
harness.state.store.apply_patch (role physics)."""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import sprung  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("xml"); f.add_argument("joint")
    f.add_argument("--q-rest", type=float, default=0.0); f.add_argument("--t-close", type=float)
    f.add_argument("--zeta", type=float, default=sprung.ZETA_DEFAULT); f.add_argument("--measured", action="store_true")
    f.add_argument("--out"); f.add_argument("--object"); f.add_argument("--room")
    r = sub.add_parser("ringdown"); r.add_argument("xml"); r.add_argument("joint")
    r.add_argument("--q-start", type=float, required=True); r.add_argument("--t-end", type=float)
    a = ap.parse_args(argv)
    text = Path(a.xml).read_text(encoding="utf-8")
    if a.cmd == "ringdown":
        print(json.dumps(sprung.ringdown(text, a.joint, a.q_start, a.t_end)))
        return 0
    new, fit = sprung.sprung_variant(text, a.joint, a.q_rest, a.t_close, a.zeta, a.measured)
    if a.out:
        Path(a.out).write_text(new, encoding="utf-8")
    if a.object and a.room:
        from harness.state import store
        st = store.load(a.room)
        obj = next(o for o in st["objects"] if o["id"] == a.object)
        fit["state"] = store.apply_patch(a.room, "physics", sprung.state_patch(a.object, obj.get("joints", []), a.joint, fit))
    print(json.dumps(fit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
