"""CLI of S2 (MuJoCo 4 python).
  <mujoco4 python> -m harness.skills.s2_part_mjcf.cli parts                         list the library parts
  ... signature <part>                                                             arguments of one part
  ... author <room_dir> <object id> <part> [--args JSON] [--turn 0|90|180|270]     write the fragment + builder patch
  ... build <room_dir>                                                             build_mjcf of the current version
  ... check <scene.xml>                                                            compile + joint sweep"""
import argparse
import json

from . import api


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="s2_part_mjcf")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("parts")
    a = sub.add_parser("signature"); a.add_argument("part")
    a = sub.add_parser("author"); a.add_argument("room"); a.add_argument("id"); a.add_argument("part")
    a.add_argument("--args", default="{}"); a.add_argument("--turn", type=int, default=0)
    a = sub.add_parser("build"); a.add_argument("room")
    a = sub.add_parser("check"); a.add_argument("scene")
    ns = ap.parse_args(argv)
    if ns.cmd == "parts":
        out = api.part_names()
    elif ns.cmd == "signature":
        out = api.part_signature(ns.part)
    elif ns.cmd == "author":
        api._base.setup()
        from harness.state import store
        st = store.load(ns.room)
        obj = next(o for o in st["objects"] if o["id"] == ns.id)
        au = api.author(obj, ns.part, json.loads(ns.args), ns.turn)
        w = api.write_fragment(ns.room, au["fragment"], st["room"]["version"])
        res = store.apply_patch(ns.room, "builder", api.builder_patch(ns.room, [au]))
        out = {"fragment": w, "summary": au["summary"], "state": res}
    elif ns.cmd == "build":
        out = api.build_mjcf(ns.room)
    else:
        out = dict(api.compile_check(ns.scene), sweep=api.joint_sweep(ns.scene))
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
