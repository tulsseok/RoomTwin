"""CLI of S1.  <.venv python> -m harness.skills.s1_room_measure.cli run <room_dir> <pack_dir> [--sha256 <pack id>]
                                                            ... relations <pack_dir>     (print the mapping log, no write)
                                                            ... object <pack_dir> <id>   (print one evidence document)"""
import argparse
import json

from . import api


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="s1_room_measure")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run"); a.add_argument("room"); a.add_argument("pack"); a.add_argument("--sha256")
    a = sub.add_parser("relations"); a.add_argument("pack")
    a = sub.add_parser("object"); a.add_argument("pack"); a.add_argument("id")
    ns = ap.parse_args(argv)
    if ns.cmd == "run":
        out = api.run(ns.room, ns.pack, ns.sha256)
    elif ns.cmd == "relations":
        out = api.relation_candidates(api.load_pack(ns.pack)["doc"])
    else:
        out = api.object_measure(api.load_pack(ns.pack), ns.id)
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
