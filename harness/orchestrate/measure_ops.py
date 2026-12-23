"""harness/orchestrate/measure_ops.py - box operations of the P1 return (the logged add / split /
recheck_measure ops: a request made at P2 / P5 goes back to P1 and ends applied | refused; there is no other path).

An agent (or the scripted stand-in) gives CLOSED choices - which object, which rule, a proposed size; this code
computes every number and checks what it can against scan evidence. No evidence -> used and marked estimated
(the VLM proposes, code checks); a request is refused only with evidence that contradicts it.
No scene names or coordinates here. Every number marked [arbitrary] was set by hand.

apply(room_dir, pack_doc, req) -> {"result": "applied" | "refused", "patch": [...measure-role patch...],
                                    "evidence": {...}, "estimated": [...], "new_ids": [...]}
Rules (req["op"] / req["how"]):
  split / wall_cells    host box cut along its width at the first appliance cell of the pack's wall-structure check
                        (pack wall_units[].wall_structure_test -> wall_structure_test.checks_verbatim[key]); the part
                        before the cells becomes a new object, the host keeps the cells' span.
  recheck_measure / columns_in_host   the host's contained items = equal columns side by side inside the host's inner
                        width (count must equal the cell count of the pack check, else refused); height = the cells'
                        top when the pack gives it; depth = host depth - BACK_CLEAR, fronts flush.
  split / height        box cut at a height (agent's proposed share of the height; estimated); upper part = new object
                        resting on the lower one (supports candidate).
  add / proposal        an S1 add proposal (evidence/measure/residual.json, or unclaimed_large.json = large lane) becomes an object; optional agent size
                        along one axis, grown away from a named neighbour (estimated).
  add / on_top          a box-less object lying / standing on a host: agent size (estimated), code places it on the
                        host's top (+ DROP) with the host's yaw; supports candidate.
  recheck_measure / mesh_aspect   a generated mesh (S14, uniform scale on the reliable axis) and the box disagree by more
                        than the smear limit: a box axis whose ends S1 did NOT see is set from the mesh's own aspect
                        (estimated, the seen end kept); an axis S1 saw at both ends refuses the request (the mesh is wrong).
                        Before that: a box that ends above the floor with no host is extended down to the floor when
                        the mesh, rescaled to floor..top, agrees with a both-ends-seen horizontal axis (thin legs / stand
                        not seen by S1; estimated). POST-HOC: written after a portrait screen on a stand failed in one
                        development room (box = the screen only, 0.63 m above the floor).
                        An unseen axis is never grown past MESH_ASPECT_MAX x the extent the scan saw (the
                        mesh of ONE monitor, scaled on the width of a box that holds three, turned 0.54 m into 1.54 m).
                        When the box is that much longer than the mesh along the reliable axis (box aspect / mesh aspect
                        >= GROUP_MIN) the box holds several items side by side: refused, with a "split_request"
                        (split / equal_along) in the evidence for the caller to file. POST-HOC on that same case.
  split / equal_along   box cut into `count` equal pieces along a horizontal axis ("x" | "y"); the object keeps the
                        first piece, new_ids get the others (same label, same host relations). Estimated.
Check for every add: the share of the new box that lies inside an existing box that is not its host; > INSIDE_MAX
contradicts "free space for a new object" -> refused with that number as evidence.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

SIDE_CLEAR = 0.024      # [arbitrary] host side panel + clearance kept free at each end of the host's inner width
COL_GAP = 0.006         # [arbitrary] gap between two columns
BACK_CLEAR = 0.03       # [arbitrary] item depth = host depth - this
DROP = 0.03             # [arbitrary] release gap above a host top for an on_top add
INSIDE_MAX = 0.5        # [arbitrary] share of an added box inside a non-host box that refuses the add
TOP_CLEAR = 0.02        # [arbitrary] a column item ends this far under the cells' top
STAND_GAP_MIN_M = 0.15  # [arbitrary] box bottom this far above the floor, no host: the support may be unseen (mesh_aspect stand rule)
STAND_AGREE = 0.10      # [arbitrary] mesh rescaled to floor..top vs a both-ends-seen horizontal box axis: agreement that proves the stand
MESH_ASPECT_MAX = 1.85  # settings key HARNESS_MESH_ASPECT_MAX (run.Run.__init__ sets it; default 1.85). POST-HOC: = reconstruct/canon.py SMEAR_T, chosen after judging photos of one development room - not a general constant; box / mesh per axis beyond this is a disagreement
MIN_PIECE = 0.15        # [arbitrary] a split piece narrower than this is not made
GROUP_MIN = 1.5         # [arbitrary] box aspect / mesh aspect along the reliable axis from which the box holds several items side by side


def yaw_of(pose):
    return math.atan2(pose[1][0], pose[0][0])


def centre(pose):
    return [float(pose[i][3]) for i in range(3)]


def pose_of(c, yaw):
    cs, sn = math.cos(yaw), math.sin(yaw)
    return [[cs, -sn, 0.0, float(c[0])], [sn, cs, 0.0, float(c[1])], [0.0, 0.0, 1.0, float(c[2])], [0.0, 0.0, 0.0, 1.0]]


def to_world(pose, local):
    y = yaw_of(pose)
    cs, sn = math.cos(y), math.sin(y)
    c = centre(pose)
    return [c[0] + cs * local[0] - sn * local[1], c[1] + sn * local[0] + cs * local[1], c[2] + local[2]]


def to_local(pose, world):
    y = yaw_of(pose)
    cs, sn = math.cos(y), math.sin(y)
    c = centre(pose)
    dx, dy = world[0] - c[0], world[1] - c[1]
    return [cs * dx + sn * dy, -sn * dx + cs * dy, world[2] - c[2]]


def inside_share(box, other, n=2000, seed=0):
    """Share of `box` (pose, size) lying inside `other` (fixed-seed sampling)."""
    rng = random.Random(seed)
    hit = 0
    for _ in range(n):
        p = to_world(box["pose"], [(rng.random() - 0.5) * box["size"][k] for k in range(3)])
        q = to_local(other["pose"], p)
        hit += all(abs(q[k]) <= other["size"][k] / 2 for k in range(3))
    return hit / n


def _obj(state, oid):
    for o in state["objects"]:
        if o["id"] == oid:
            return o
    raise KeyError(oid)


def _row(oid, label, pose, size, frames):
    return {"id": oid, "label": label, "count_group": label, "pose": pose, "size": [round(float(v), 6) for v in size],
            "frames": [str(f) for f in frames]}


def _rel(typ, host, item, ev):
    rid = f"{typ}:{host}>{item}"
    return {"id": rid, "type": typ, "host": host, "item": item, "source": "measure", "status": "candidate", "evidence_id": ev}


def _cells(pack_doc, host):
    for u in pack_doc.get("wall_units") or []:
        t = u.get("wall_structure_test") or {}
        if u.get("host") == host and t.get("check_key"):
            chk = (pack_doc.get("wall_structure_test") or {}).get("checks_verbatim", {}).get(t["check_key"])
            if chk and chk.get("appliance_cells"):
                return {"check_key": t["check_key"], "pass": bool(chk.get("pass")), "cells": chk["appliance_cells"],
                        "cabinet_above": chk.get("cabinet_above"), "niches": u.get("niches") or [],
                        "post_hoc_rule": bool(t.get("post_hoc_rule"))}
    return None


def _free_check(state, box, host_ids):
    worst = {"object": None, "share": 0.0}
    for o in state["objects"]:
        if o["id"] in host_ids or o.get("pose") is None or o.get("size") is None:
            continue
        s = inside_share(box, o)
        if s > worst["share"]:
            worst = {"object": o["id"], "share": round(s, 4)}
    return worst


def apply(room_dir, pack_doc, state, req, ev_id):
    op, how = req["op"], req.get("how")
    out = {"result": "applied", "patch": [], "evidence": {"request": req}, "estimated": [], "new_ids": []}
    ev = out["evidence"]
    if op == "split" and how == "wall_cells":
        host = _obj(state, req["object"])
        c = _cells(pack_doc, host["id"])
        ev["pack_check"] = c
        if not c or not c["pass"]:
            out["result"] = "refused"
            ev["why"] = "the pack has no passed wall-structure check for this host"
            return out
        w, d, h = host["size"]
        t0, t1 = min(x[0][0] for x in c["cells"]), max(x[0][1] for x in c["cells"])
        ev["assumption"] = "cell t runs from the host's local -x end (pack convention not verified here)"
        t1 = min(t1, w)
        if t0 < MIN_PIECE:
            out["result"] = "refused"
            ev["why"] = f"nothing to split: the cells start {t0:.3f} m from the host end"
            return out
        new_id = req["new_id"]
        col = _row(new_id, req.get("new_label", host.get("label", "")), pose_of(to_world(host["pose"], [-w / 2 + t0 / 2, 0, 0]), yaw_of(host["pose"])),
                   [t0, d, h], host.get("frames", []))
        keep_w = t1 - t0
        out["patch"] = [{"path": ["objects", new_id], "value": col},
                        {"path": ["objects", host["id"], "pose"], "value": pose_of(to_world(host["pose"], [-w / 2 + t0 + keep_w / 2, 0, 0]), yaw_of(host["pose"]))},
                        {"path": ["objects", host["id"], "size"], "value": [round(keep_w, 6), d, h]}]
        ev.update(split_at_m=t0, kept_width_m=keep_w, cells_top_m=max(x[1][1] for x in c["cells"]))
        out["new_ids"] = [new_id]
        return out
    if op == "recheck_measure" and how == "columns_in_host":
        host = _obj(state, req["host"])
        items = sorted((_obj(state, i) for i in req["objects"]), key=lambda o: to_local(host["pose"], centre(o["pose"]))[0])
        c = _cells(pack_doc, host["id"])
        ev["pack_check"] = c
        if c and len(c["cells"]) != len(items):
            out["result"] = "refused"
            ev["why"] = f"the pack check counts {len(c['cells'])} cells, the request names {len(items)} items"
            return out
        if not c:
            out["estimated"].append("no pack check for this host: column count from the agent only")
        w, d, h = host["size"]
        inner = w - 2 * SIDE_CLEAR
        n = len(items)
        cw = (inner - (n - 1) * COL_GAP) / n
        top = max(x[1][1] for x in c["cells"]) if c else None
        floor = centre(host["pose"])[2] - h / 2
        rows = []
        for k, o in enumerate(items):
            ih = float(top) - TOP_CLEAR if top else float(o["size"][2])
            idp = d - BACK_CLEAR
            lx = -inner / 2 + cw / 2 + k * (cw + COL_GAP)
            cen = to_world(host["pose"], [lx, -BACK_CLEAR / 2, 0.0])
            cen[2] = floor + ih / 2
            out["patch"] += [{"path": ["objects", o["id"], "pose"], "value": pose_of(cen, yaw_of(host["pose"]))},
                             {"path": ["objects", o["id"], "size"], "value": [round(cw, 6), round(idp, 6), round(ih, 6)]}]
            rows.append({"id": o["id"], "before": {"centre": centre(o["pose"]), "size": o["size"]},
                         "after": {"centre": cen, "size": [cw, idp, ih]}})
        ev.update(columns=rows, inner_width_m=inner, cells_top_m=top)
        return out
    if op == "split" and how == "height":
        o = _obj(state, req["object"])
        w, d, h = o["size"]
        hl = float(req["low_share"]) * h
        c = centre(o["pose"])
        yaw = yaw_of(o["pose"])
        new_id = req["new_id"]
        up = _row(new_id, req["new_label"], pose_of([c[0], c[1], c[2] - h / 2 + hl + (h - hl) / 2], yaw), [w, d, h - hl], o.get("frames", []))
        out["patch"] = [{"path": ["objects", o["id"], "pose"], "value": pose_of([c[0], c[1], c[2] - h / 2 + hl / 2], yaw)},
                        {"path": ["objects", o["id"], "size"], "value": [w, d, round(hl, 6)]},
                        {"path": ["objects", new_id], "value": up},
                        {"path": ["relations", f"supports:{o['id']}>{new_id}"], "value": _rel("supports", o["id"], new_id, ev_id)}]
        out["estimated"].append(f"split height {hl:.3f} m = the agent's share {req['low_share']} of the box height (no scan check)")
        out["new_ids"] = [new_id]
        ev.update(low_height_m=hl)
        return out
    if op == "split" and how == "equal_along":
        o = _obj(state, req["object"])
        ax = "xy".index(req["axis"])
        cnt = int(req["count"])
        ids = [str(i) for i in req["new_ids"]]
        size = [float(v) for v in o["size"]]
        piece = size[ax] / cnt
        if cnt < 2 or len(ids) != cnt - 1 or piece < MIN_PIECE:
            out["result"] = "refused"
            ev["why"] = f"equal_along: count {cnt} with {len(ids)} new ids, piece {piece:.2f} m (minimum {MIN_PIECE} m)"
            return out
        c, yaw = centre(o["pose"]), yaw_of(o["pose"])
        pose0 = pose_of(c, yaw)
        ps = list(size)
        ps[ax] = round(piece, 6)
        cens = []
        for k in range(cnt):
            loc = [0.0, 0.0, 0.0]
            loc[ax] = -size[ax] / 2 + (k + 0.5) * piece
            cens.append(to_world(pose0, loc))
        out["patch"] = [{"path": ["objects", o["id"], "pose"], "value": pose_of(cens[0], yaw)},
                        {"path": ["objects", o["id"], "size"], "value": ps}]
        hosts = [r for r in state.get("relations", []) if r["item"] == o["id"] and r.get("status") != "rejected_by_test"]
        for k, nid in enumerate(ids, start=1):
            out["patch"].append({"path": ["objects", nid], "value": _row(nid, req.get("new_label") or o.get("label"), pose_of(cens[k], yaw), ps, o.get("frames", []))})
            for r in hosts:
                out["patch"].append({"path": ["relations", f"{r['type']}:{r['host']}>{nid}"], "value": _rel(r["type"], r["host"], nid, ev_id)})
        out["estimated"].append(f"box cut into {cnt} equal pieces of {piece:.3f} m along {req['axis']} (count from the mesh aspect; no per-item scan check)")
        out["new_ids"] = ids
        ev.update(piece_m=piece, count=cnt)
        return out
    if op == "add" and how == "proposal":
        mdir = Path(room_dir) / "evidence" / "measure"
        res = json.loads((mdir / "residual.json").read_text()) if (mdir / "residual.json").is_file() else {}
        cand = list(res.get("add_proposals", []))
        if (mdir / "unclaimed_large.json").is_file():           # S1 large-lane proposals (s1 props.unclaimed_large), same format
            cand += json.loads((mdir / "unclaimed_large.json").read_text()).get("add_proposals", [])
        prop = next((p for p in cand if p["cluster"] == req["cluster"]), None)
        if prop is None:
            out["result"] = "refused"
            ev["why"] = f"S1 holds no add proposal {req['cluster']}"
            return out
        b = prop["proposed_box"]
        yaw = math.radians(b["yaw_deg"])
        size, cen = list(b["size"]), list(b["center"])
        pose = pose_of(cen, yaw)
        if req.get("size_axis") is not None:                      # agent size along one local axis, grown away from a neighbour
            ax, new = int(req["size_axis"]), float(req["size_m"])
            shift = [0.0, 0.0, 0.0]
            if req.get("grow_away_from"):                          # optional (RULES_TEXT): grow / shrink on the side away from it
                away = _obj(state, req["grow_away_from"])
                la = to_local(pose, centre(away["pose"]))[ax]
                shift[ax] = (new - size[ax]) / 2 * (-1.0 if la > 0 else 1.0)
            # without grow_away_from the S1 box keeps its centre (documented default)
            cen = to_world(pose, shift)
            size[ax] = new
            pose = pose_of(cen, yaw)
            out["estimated"].append(f"size along local axis {ax} = {new} m proposed by the agent (S1 box {b['size'][ax]:.3f} m); "
                                    f"{'grown away from ' + req['grow_away_from'] if req.get('grow_away_from') else 'centre of the S1 box kept'}; no scan check")
        box = {"pose": pose, "size": size}
        chk = _free_check(state, box, set())
        ev.update(s1_proposal=prop["proposed_box"], inside_other=chk)
        if chk["share"] > INSIDE_MAX:
            out["result"] = "refused"
            ev["why"] = f"{chk['share']:.2f} of the box lies inside {chk['object']}"
            return out
        out["patch"] = [{"path": ["objects", req["new_id"]], "value": _row(req["new_id"], req["new_label"], pose, size, prop.get("frames", []))}]
        out["new_ids"] = [req["new_id"]]
        return out
    if op == "add" and how == "on_top":
        host = _obj(state, req["host"])
        hw, hd, hh = host["size"]
        w, d, h = (float(v) for v in req["size_m"])
        off = req.get("offset_share", [0.0, 0.0])                 # share of the host's half width / half depth
        cen = to_world(host["pose"], [off[0] * hw / 2, off[1] * hd / 2, hh / 2 + DROP + h / 2])
        yaw = yaw_of(host["pose"]) + math.radians(float(req.get("turn_deg", 0)))
        box = {"pose": pose_of(cen, yaw), "size": [w, d, h]}
        chk = _free_check(state, box, {host["id"]} | set(req.get("may_touch", [])))
        ev.update(inside_other=chk, placed_on_top_of=host["id"], host_top_z=centre(host["pose"])[2] + hh / 2)
        if chk["share"] > INSIDE_MAX:
            out["result"] = "refused"
            ev["why"] = f"{chk['share']:.2f} of the box lies inside {chk['object']} (measured box): the space is taken"
            return out
        out["patch"] = [{"path": ["objects", req["new_id"]], "value": _row(req["new_id"], req["new_label"], box["pose"], [w, d, h], req.get("frames", []))},
                        {"path": ["relations", f"supports:{host['id']}>{req['new_id']}"], "value": _rel("supports", host["id"], req["new_id"], ev_id)}]
        out["estimated"].append("size proposed by the agent from the photos (no box, no depth check); place = on the host's top")
        out["new_ids"] = [req["new_id"]]
        return out
    if op == "recheck_measure" and how == "mesh_aspect":
        o = _obj(state, req["object"])
        size = [float(v) for v in o["size"]]
        mesh = [float(v) for v in req["mesh_size_m"]]
        rel = int(req["reliable_axis"])
        mp = Path(room_dir) / "evidence" / "measure" / f"{o['id']}.json"
        doc = json.loads(mp.read_text()) if mp.exists() else None
        ov = (doc or {}).get("box_oversize") or {}
        unseen = [str(e) for e in ov.get("unseen_ends") or []]
        weak = {0, 1, 2} if (doc is None or doc.get("estimated")) else set()
        weak |= {"xyz".index(e[0]) for e in unseen + [str(f.get("axis", "")) for f in ov.get("flags") or []] if e[:1] and e[0] in "xyz"}
        ev.update(s1_evidence=str(mp) if doc is not None else None, weak_axes=["xyz"[i] for i in sorted(weak)], box_wdh_m=size, mesh_wdh_m=mesh)
        new, c, yaw, changed = list(size), centre(o["pose"]), yaw_of(o["pose"]), []
        # a free-standing object whose box ends above the floor: S1 saw the body (a screen) but not its thin support
        # (legs, a stand), while the mesh made from the photos shows the object down to the floor. Test: rescale the
        # mesh so that it stands on the floor and ends at the measured top; when a horizontal axis whose two ends the
        # scan saw then agrees with the mesh (an independent check), the box is extended down to the floor. A wall-hung
        # object fails the check (its mesh would become far too wide) and goes on to the per-axis rule below.
        shp = Path(room_dir) / "source" / "shell.json"
        floor_z = float(json.loads(shp.read_text())["floor"]["z"]) if shp.exists() else None
        hosted = any(r["item"] == o["id"] and r.get("status") != "rejected_by_test" for r in state.get("relations", []))
        top, bottom = c[2] + size[2] / 2, c[2] - size[2] / 2
        if floor_z is not None and not hosted and bottom - floor_z > STAND_GAP_MIN_M and mesh[2] > 1e-6:
            k = (top - floor_z) / mesh[2]
            lim = MESH_ASPECT_MAX ** 0.5
            for m2 in ([mesh[0] * k, mesh[1] * k], [mesh[1] * k, mesh[0] * k]):      # the mesh as placed, and a quarter turn
                agree = [i for i in (0, 1) if i not in weak and abs(m2[i] / size[i] - 1.0) <= STAND_AGREE]
                if agree and all(m2[i] >= size[i] / lim for i in (0, 1)):
                    new = [round(size[i] if i in agree else max(size[i], m2[i]), 6) for i in (0, 1)] + [round(top - floor_z, 6)]
                    out["patch"] = [{"path": ["objects", o["id"], "pose"], "value": pose_of([c[0], c[1], (top + floor_z) / 2], yaw)},
                                    {"path": ["objects", o["id"], "size"], "value": new}]
                    out["estimated"].append(f"box extended down to the floor ({bottom - floor_z:.2f} m gap, no host): the mesh rescaled to floor..top agrees with the "
                                            f"measured axis {'xy'[agree[0]]} ({m2[agree[0]]:.2f} vs {size[agree[0]]:.2f} m); support not seen by S1")
                    ev.update(new_wdh_m=new, rule="stand_to_floor", floor_z=floor_z, mesh_rescaled_wd_m=[round(v, 4) for v in m2])
                    return out
        shift = [0.0, 0.0, 0.0]
        for i in range(3):
            ratio = size[i] / max(mesh[i], 1e-9)
            lim = MESH_ASPECT_MAX ** 0.5                         # a smear (max / min) over the limit has at least one axis beyond its root
            if i == rel or 1.0 / lim <= ratio <= lim:
                continue
            if i not in weak:
                out["result"] = "refused"
                ev["why"] = (f"box axis {'xyz'[i]} = {size[i]:.2f} m has both ends seen in the scan (S1 evidence) and differs from the mesh "
                             f"({mesh[i]:.2f} m) by x{ratio:.2f}: the mesh aspect is wrong, not the box")
                return out
            if mesh[i] > size[i] * MESH_ASPECT_MAX:
                # the scan saw this axis over size[i]; an unseen end can hide a part of the object, not a multiple of it
                out["result"] = "refused"
                n = (size[rel] / max(mesh[rel], 1e-9)) * (mesh[i] / max(size[i], 1e-9))    # box aspect / mesh aspect along the reliable axis
                ev.update(unseen_axis_cap={"axis": "xyz"[i], "seen_m": size[i], "mesh_m": mesh[i], "limit": MESH_ASPECT_MAX}, items_along_reliable_axis=round(n, 2))
                if rel in (0, 1) and n >= GROUP_MIN and size[rel] / max(2, int(round(n))) >= MIN_PIECE:
                    cnt = max(2, int(round(n)))
                    ev["split_request"] = {"op": "split", "how": "equal_along", "object": o["id"], "axis": "xyz"[rel], "count": cnt,
                                           "why": f"the mesh of one item, fitted to the scan-seen {'xyz'[i]} extent, is {mesh[rel] * size[i] / mesh[i]:.2f} m long; "
                                                  f"the box is {size[rel]:.2f} m: about {cnt} items side by side in one box"}
                    ev["why"] = (f"box axis {'xyz'[i]} would grow {size[i]:.2f} -> {mesh[i]:.2f} m (x{mesh[i] / size[i]:.2f} > {MESH_ASPECT_MAX}) and the box is "
                                 f"{n:.1f} x longer than the mesh along {'xyz'[rel]}: a group of items in one box - split, not one mesh")
                else:
                    ev["why"] = (f"box axis {'xyz'[i]} would grow {size[i]:.2f} -> {mesh[i]:.2f} m (x{mesh[i] / size[i]:.2f} > {MESH_ASPECT_MAX} of the extent the scan saw): "
                                 f"the mesh does not fit this box")
                return out
            new[i] = round(mesh[i], 6)
            d = (new[i] - size[i]) / 2
            if i == 2:
                shift[2] = d                                    # the bottom stays where it was measured
            else:
                seen_minus = f"{'xyz'[i]}+" in unseen and f"{'xyz'[i]}-" not in unseen
                seen_plus = f"{'xyz'[i]}-" in unseen and f"{'xyz'[i]}+" not in unseen
                shift[i] = d if seen_minus else (-d if seen_plus else 0.0)   # the end the scan saw stays; neither known -> centre kept
            changed.append(f"{'xyz'[i]} {size[i]:.2f} -> {new[i]:.2f} m")
        if not changed:
            out["result"] = "refused"
            ev["why"] = "no box axis differs from the mesh by more than the limit: nothing to re-measure"
            return out
        pose = pose_of(c, yaw)
        cw = to_world(pose, shift)
        out["patch"] = [{"path": ["objects", o["id"], "pose"], "value": pose_of(cw, yaw)},
                        {"path": ["objects", o["id"], "size"], "value": new}]
        out["estimated"].append("box axes whose ends the scan did not see set from the generated mesh's own aspect (uniform scale on the reliable axis): " + "; ".join(changed))
        ev.update(new_wdh_m=new)
        return out
    out["result"] = "refused"
    ev["why"] = f"no rule for op {op} / how {how}"
    return out
