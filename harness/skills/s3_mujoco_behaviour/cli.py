"""CLI of S3 (MuJoCo 4 python, MUJOCO_GL=egl): room <room> <scene.xml> | test <name> <scene.xml> [--args JSON] |
actions <scene.xml> <out> [--actions 1,1t,2,3,4,7,8] | sweep <scene.xml> <objects.json> <out> [--seconds S]"""
import argparse
import json

from . import api, skill


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="s3_mujoco_behaviour")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("room"); a.add_argument("room"); a.add_argument("scene")
    a = sub.add_parser("test"); a.add_argument("name"); a.add_argument("scene"); a.add_argument("--args", default="{}"); a.add_argument("--work", default=".")
    a = sub.add_parser("actions"); a.add_argument("scene"); a.add_argument("out"); a.add_argument("--actions", default="1,1t,2,3,4,7,8")
    a = sub.add_parser("sweep"); a.add_argument("scene"); a.add_argument("objects"); a.add_argument("out"); a.add_argument("--seconds", type=float)
    ns = ap.parse_args(argv)
    if ns.cmd == "room":
        out = api.whole_room(ns.room, ns.scene)
    elif ns.cmd == "test":
        out = skill.run({"op": "test", "test": ns.name, "scene_xml": ns.scene, "args": json.loads(ns.args)}, ns.work)
    elif ns.cmd == "actions":
        out = api.run_actions(ns.scene, ns.out, tuple(ns.actions.split(",")))["summary"]
    else:
        out = skill.run({"op": "support_sweep", "scene_xml": ns.scene, "objects_json": ns.objects, "seconds": ns.seconds}, ns.out)
        out = {k: v for k, v in out.items() if k != "edges"}
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
