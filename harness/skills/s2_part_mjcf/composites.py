"""S2 composites: parts made FROM library functions (twin/parts/writer.build_room 'extra_parts' = "composites ...
from library functions"). The library itself is not edited. No scene names or coordinates.

cabinet_custom = library.cabinet with three things the library call does not expose:
  - handles_inside: the measured box holds the pulls too (a scan box does), so the carcass depth passed to the
    library is d - HANDLE_PROUD and the part is shifted back by half of it (overall bounds = the measured box);
  - door_w: ONE hinged leaf narrower than the unit -> a door cabinet of that width + a fixed open carcass (or a
    solid panel when too narrow for a carcass) filling the rest of the width;
  - drawer_travel: the slide range of every drawer (library default = 0.8 x drawer box depth).

General furniture structure the library does not have:
  counter_run          base modules side by side under ONE worktop slab (one height = no step); fronts reach the
                       slab underside (no open slot = no dark band: fronts that end at
                       0.93 h leave one, because the library carcass stands 21 mm behind the front face with an 18 mm top);
                       module kinds doors | drawers | panel | open; optional inset sink (hole in the slab + steel bowl
                       + tap) and hob (glass plate + zone rings); horizontal bar pulls at the top edge
  cooktop              the hob plate alone, for a measured stove box lying on a counter
  bed_frame            legs + rails + deck (mattress slot when slot_depth > 0) + optional headboard
  sit_stand_desk_panel library.sit_stand_desk + a modesty panel under the top (moves with the lift)
Both of these REPLACE the library part of the same name in the registry:
  front_loader         the library's front loader with the door taken from the measured box: a box taller than a machine
                       of its width stands on a pedestal (the machine is not stretched), door diameter = a share of the
                       width, door centre = a share of the machine height, dark control band
  builtin_surround     + columns = [{"w" | "share", "rows": [{"z0", "z1", "kind": doors | drawers | panel | open, ...}]}]:
                       door cupboards / fixed panels inside the surround, open bays for the appliances
Numbers marked [arbitrary] are stated estimates, set before the first test run.
"""
from __future__ import annotations

import math


def make(P):
    """P = litereality_agent.twin.parts (the frozen base). -> {name: part function}."""
    from litereality_agent.twin.parts import library as L
    from litereality_agent.twin.parts import model as M

    HANDLE_PROUD = 0.03 + L.HANDLE_R            # _pull: bar centre 0.03 in front of the face + its radius
    MIN_CARCASS_W = 4 * L.PANEL_T               # [arbitrary] narrower filler = one solid panel

    @M.part_function
    def cabinet_custom(w: float, d: float, h: float, rows=(), shelves=(), plinth: float = 0.0, handles: bool = True,
                       handles_inside: bool = True, door_w: float | None = None, door_side: str = "left",
                       drawer_travel: float | None = None, door_range=(0.0, 110.0), free: bool = False) -> M.Part:
        proud = HANDLE_PROUD if (handles and handles_inside) else 0.0
        dc = d - proud
        if dc < 3 * L.PANEL_T:
            raise ValueError(f"depth {d} too small for a carcass with pulls inside the box")
        wc = w if door_w is None else float(door_w) + L.REVEAL
        if wc > w + 1e-6:
            raise ValueError(f"door width {door_w} wider than the unit {w}")
        cab = L.cabinet(w=wc, d=dc, h=h, rows=rows, shelves=shelves, plinth=plinth, handles=handles,
                        door_range=door_range)
        root = M.Body("unit")
        sgn = -1.0 if door_side == "left" else 1.0
        cab.root.pos = (sgn * (w - wc) / 2, proud / 2, 0.0)
        root.children.append(cab.root)
        rest = w - wc
        if rest > 1e-6:
            x = -sgn * (w - rest) / 2
            if rest >= MIN_CARCASS_W:
                fil = L.cabinet_carcass(w=rest, d=dc, h=h, plinth=plinth)
                fil.root.name = "filler"
                fil.root.pos = (x, proud / 2, 0.0)
                root.children.append(fil.root)
            else:
                fb = M.Body("filler", pos=(x, proud / 2, 0.0))
                fb.add(M.box("panel", (0.0, 0.0, h / 2), (rest, dc, h)))
                root.children.append(fb)
        if drawer_travel is not None:
            for b in cab.root.walk():
                for j in b.joints:
                    if j.type == "slide":
                        j.range = (0.0, float(drawer_travel))
                        j.source = "caller (drawer_travel)"
        part = M.Part("cabinet_custom", root, free)
        part.notes = list(cab.notes)
        return part

    # ── kitchen, bed and desk parts ────────────────────────────────────────────────────────────────────────────────────────
    SLAB_MAT, SLAB_PHYS = "plate", "stone_ceramic"
    BOWL_T = 0.006            # [arbitrary] bowl wall as a collider (a pressed steel bowl is ~1 mm; mass by the shell rule)
    HOLE_GAP = 0.0005         # bowl wall -> slab edge (no static overlap)
    TAP_ZONE = 0.08           # [arbitrary] slab strip kept behind the bowl for the tap
    HOB_T = 0.006             # glass hob stands 4-6 mm proud of the worktop

    def _hob_geoms(body, cx, cy, z0, pw, pd, t, zones):
        """Glass plate (collider) + cooking-zone rings (look only) on the plane z = z0."""
        body.add(M.box("hob_plate", (cx, cy, z0 + t / 2), (pw, pd, t), "dark", "glass"))
        n = int(zones)
        if n not in (0, 1, 2, 4):
            raise ValueError("hob zones must be 0, 1, 2 or 4")
        r = 0.17 * min(pw, pd) if n == 4 else 0.3 * min(pw / max(n, 1), pd)
        ctr = {0: [], 1: [(0.0, 0.0)], 2: [(-pw / 4, 0.0), (pw / 4, 0.0)],
               4: [(sx * pw / 4, sy * pd / 4) for sx in (-1, 1) for sy in (-1, 1)]}[n]
        for k, (dx, dy) in enumerate(ctr):
            body.add(M.cyl(f"hob_ring{k}", (cx + dx, cy + dy, z0 + t + 0.0002), r, 0.0004, "steel", None, False))
            body.add(M.cyl(f"hob_zone{k}", (cx + dx, cy + dy, z0 + t + 0.0003), r - 0.004, 0.0006, "dark", None, False))

    def _tap(x, y, z, tap_h, reach, swivel):
        """Mixer tap standing on the slab at (x, y, z): base, lever, riser and a gooseneck bending to the front (-y)."""
        tb = M.Body("tap", pos=(x, y, z))
        tb.add(M.cyl("base", (0, 0, 0.02), 0.024, 0.04, "chrome", "steel"))
        tb.add(M.capsule("lever", (0.02, 0, 0.03), (0.065, 0, 0.05), 0.006, "chrome", "steel"))
        R = min(reach / 2, tap_h - 0.10)
        if R < 0.03:
            raise ValueError(f"tap height {tap_h} too low for a gooseneck")
        zt, rr = tap_h - R, 0.011
        sp = M.Body("spout") if swivel else tb
        sp.add(M.capsule("riser", (0, 0, 0.04 + rr + 0.001), (0, 0, zt), rr, "chrome", "steel"))
        pts = [(0.0, -R + R * math.cos(math.pi * k / 6), zt + R * math.sin(math.pi * k / 6)) for k in range(7)]
        for k in range(6):
            sp.add(M.capsule(f"neck{k}", pts[k], pts[k + 1], rr, "chrome", "steel"))
        sp.add(M.capsule("tip", pts[-1], (0.0, -2 * R, zt - 0.04), rr, "chrome", "steel"))
        if swivel:
            sp.joints.append(L._j("swivel", "hinge", (0, 0, 1), (-60.0, 60.0), L.J_SMALL))
            tb.children.append(sp)
        return tb

    def _bar_pulls(cab_root):
        """Horizontal bar pull at the top edge of every door (free-edge end) and drawer front of a library cabinet
        built with handles=False."""
        for b in cab_root.children:
            g = b.geoms[0] if b.geoms else None
            if g is None:
                continue
            if b.name.startswith("door") and g.name == "panel":
                pw, ph = 2 * g.size[0], 2 * g.size[2]
                sgn = 1.0 if g.pos[0] > 0 else -1.0                 # leaf centre on the +x side = hinged left
                ln = min(0.14, 0.6 * pw)
                x = sgn * (pw - 0.06 - ln / 2) if pw >= 0.26 else sgn * pw / 2   # bar end 6 cm inside the free edge
                L._pull(b, "pull", x, ph - 0.05 if ph >= 0.12 else ph / 2, ln, False, 0.0)
            elif b.name.startswith("drawer") and g.name == "front":
                fw, fh = 2 * g.size[0], 2 * g.size[2]
                L._pull(b, "pull", 0.0, fh - min(0.06, fh / 2), min(0.14, 0.6 * fw), False, 0.0)

    @M.part_function
    def counter_run(w: float, d: float, h: float, modules=(), top_t: float = 0.03, overhang: float | None = None,
                    plinth: float = 0.1, upstand: float = 0.0, sink: dict | None = None, hob: dict | None = None,
                    handles: bool = True, pull: str = "bar_h", door_range=(0.0, 110.0), free: bool = False) -> M.Part:
        """Kitchen base run: modules left to right (seen from the front) under one slab w x d x top_t whose top is h.
        modules = [{"w": metres | "share": fraction of w (neither = the rest split equally), "kind": doors | drawers
        | panel | open, "count": doors side by side / drawers stacked, "hinges": library hinges, or "rows": library
        rows (z from the floor, <= h - top_t)}]. overhang = slab front edge in front of the fronts (None = the pull
        depth, so the pulls stay inside the measured box). pull: bar_h (horizontal at the top edge) | bar_v (library).
        sink = {"x": centre offset along w from the run centre, "w", "d", "depth", "y" (optional), "tap": bool,
        "tap_h", "tap_x", "tap_swivel": bool}; hob = {"x", "w", "d", "y" (optional), "zones": 0 | 1 | 2 | 4}.
        A size that does not fit is cut to what fits and written into Part.notes; a sink across a module side, or
        over drawers that reach the bowl, is refused (ValueError)."""
        if pull not in ("bar_h", "bar_v"):
            raise ValueError("pull must be bar_h or bar_v")
        notes = []
        ov = (HANDLE_PROUD if handles else 0.02) if overhang is None else float(overhang)
        hc, dc = h - top_t, d - ov
        if hc - plinth < 0.2 or dc < 0.15:
            raise ValueError(f"counter run {w} x {d} x {h}: too low or too shallow for base modules")
        mods = [dict(m) for m in modules] or [{"kind": "doors", "count": max(1, int(round(w / 0.5)))}]
        fixed = sum(float(m["w"]) if "w" in m else float(m.get("share", 0.0)) * w for m in mods)
        n_free = sum(1 for m in mods if "w" not in m and "share" not in m)
        if fixed > w + 1e-6 or (n_free == 0 and abs(fixed - w) > 0.002):
            raise ValueError(f"module widths sum to {fixed:.3f} m, the run is {w:.3f} m")
        spans, x = [], -w / 2
        for m in mods:
            mw = float(m["w"]) if "w" in m else (float(m["share"]) * w if "share" in m else (w - fixed) / n_free)
            if n_free == 0 and m is mods[-1]:
                mw = w / 2 - x                                           # rounding rest goes to the last module
            if mw < 4 * L.PANEL_T:
                raise ValueError(f"module width {mw:.3f} m too small")
            spans.append((x, x + mw))
            x += mw
        root = M.Body("counter")
        # ---- sink: hole + bowl + tap (sizes cut to the room inside the carcass)
        hole = None
        if sink:
            sx = float(sink.get("x", 0.0))
            mi = next((i for i, (a, b) in enumerate(spans) if a <= sx <= b), None)
            if mi is None:
                raise ValueError(f"sink centre x={sx} outside the run")
            tap = bool(sink.get("tap", True))
            yf = -d / 2 + ov + L.FRONT_T + L.FRONT_GAP + 0.01
            yb = d / 2 - L.PANEL_T - 0.01 - (TAP_ZONE if tap else 0.0)
            sw, sd = float(sink.get("w", 0.5)), float(sink.get("d", 0.4))
            if sd > yb - yf:
                notes.append(f"sink depth-wise size {sd:.3f} cut to {yb - yf:.3f} m (room between fronts and tap strip)")
                sd = yb - yf
            sy = float(sink["y"]) if sink.get("y") is not None else (yb - sd / 2)       # default: against the tap strip
            if sy - sd / 2 < yf - 1e-9 or sy + sd / 2 > yb + 1e-9:
                sy2 = min(max(sy, yf + sd / 2), yb - sd / 2)
                notes.append(f"sink y {sy:.3f} moved to {sy2:.3f} m (inside the carcass)")
                sy = sy2
            a, b = spans[mi]
            if sx - sw / 2 < a + L.PANEL_T + 0.005 or sx + sw / 2 > b - L.PANEL_T - 0.005:
                raise ValueError(f"sink x [{sx - sw / 2:.3f}, {sx + sw / 2:.3f}] crosses a side of module {mi} "
                                 f"[{a:.3f}, {b:.3f}]: give one module under the sink")
            depth = float(sink.get("depth", 0.18))
            lim = hc - plinth - L.PANEL_T - 0.02
            if depth > lim:
                notes.append(f"sink bowl depth {depth:.3f} cut to {lim:.3f} m")
                depth = lim
            if depth <= top_t + 0.02:
                raise ValueError("sink bowl not deeper than the slab")
            hole = (sx - sw / 2, sx + sw / 2, sy - sd / 2, sy + sd / 2, mi, depth)
        # ---- modules
        for i, (m, (a, b)) in enumerate(zip(mods, spans)):
            mw, kind, n = b - a, m.get("kind", "doors"), int(m.get("count", 1))
            under_sink = hole is not None and hole[4] == i
            if "rows" in m:
                rows = [dict(r) for r in m["rows"]]
            elif kind == "doors":
                rows = [{"z0": plinth, "z1": hc, "kind": "doors", "count": n, "hinges": m.get("hinges", "auto")}]
            elif kind == "drawers":
                rows = [{"z0": plinth + k * (hc - plinth) / n, "z1": plinth + (k + 1) * (hc - plinth) / n,
                         "kind": "drawers", "count": 1} for k in range(n)]
            elif kind in ("panel", "open"):
                rows = []
            else:
                raise ValueError(f"module {i}: kind {kind!r} not in doors / drawers / panel / open")
            if under_sink and any(r.get("kind") == "drawers" and float(r["z1"]) > h - hole[5] - 0.02 for r in rows):
                raise ValueError(f"module {i}: a drawer row reaches the sink bowl")
            cab = L.cabinet(w=mw, d=dc, h=hc, rows=rows, plinth=plinth, top=not under_sink,
                            handles=handles and pull == "bar_v", door_range=door_range)
            if handles and pull == "bar_h":
                _bar_pulls(cab.root)
            if kind == "panel" and "rows" not in m:
                cab.root.add(M.box("front_panel", (0.0, -dc / 2 + L.FRONT_T / 2, (plinth + hc) / 2),
                                   (mw - L.REVEAL, L.FRONT_T, hc - plinth - L.REVEAL), "front", "engineered_wood"))
            cab.root.name = f"m{i}"
            cab.root.pos = ((a + b) / 2, ov / 2, 0.0)
            root.children.append(cab.root)
            notes += [f"m{i}: {t}" for t in cab.notes]
        # ---- slab (one height over every module), cut around the sink
        zc = h - top_t / 2
        if hole is None:
            root.add(M.box("slab", (0.0, 0.0, zc), (w, d, top_t), SLAB_MAT, SLAB_PHYS))
        else:
            x0, x1, y0, y1, _mi, depth = hole
            for nm, (xa, xb, ya, yb_) in (("slab_l", (-w / 2, x0, -d / 2, d / 2)), ("slab_r", (x1, w / 2, -d / 2, d / 2)),
                                          ("slab_f", (x0, x1, -d / 2, y0)), ("slab_b", (x0, x1, y1, d / 2))):
                if xb - xa > 1e-4 and yb_ - ya > 1e-4:
                    root.add(M.box(nm, ((xa + xb) / 2, (ya + yb_) / 2, zc), (xb - xa, yb_ - ya, top_t), SLAB_MAT, SLAB_PHYS))
            bowl = M.Body("basin", mass_rule=("hollow_shell", "steel"))
            g, t = HOLE_GAP, BOWL_T
            bx0, bx1, by0, by1, zb = x0 + g, x1 - g, y0 + g, y1 - g, h - depth
            bowl.add(M.box("bottom", ((bx0 + bx1) / 2, (by0 + by1) / 2, zb + t / 2), (bx1 - bx0, by1 - by0, t), "chrome", "steel"))
            zw, hw = (zb + t + h) / 2, h - zb - t
            bowl.add(M.box("wall_l", (bx0 + t / 2, (by0 + by1) / 2, zw), (t, by1 - by0, hw), "chrome", "steel"))
            bowl.add(M.box("wall_r", (bx1 - t / 2, (by0 + by1) / 2, zw), (t, by1 - by0, hw), "chrome", "steel"))
            bowl.add(M.box("wall_f", ((bx0 + bx1) / 2, by0 + t / 2, zw), (bx1 - bx0 - 2 * t, t, hw), "chrome", "steel"))
            bowl.add(M.box("wall_b", ((bx0 + bx1) / 2, by1 - t / 2, zw), (bx1 - bx0 - 2 * t, t, hw), "chrome", "steel"))
            bowl.add(M.cyl("drain", ((bx0 + bx1) / 2, (by0 + by1) / 2, zb + t + 0.0003), 0.022, 0.0006, "dark", None, False))
            root.children.append(bowl)
            if sink.get("tap", True):
                tx = (x0 + x1) / 2 + float(sink.get("tap_x", 0.0))
                reach = 0.05 + min(0.16, 0.4 * (y1 - y0))        # tip over the bowl, 40 % in from its back
                root.children.append(_tap(tx, y1 + 0.05, h, float(sink.get("tap_h", 0.32)), reach,
                                          bool(sink.get("tap_swivel", False))))
        if hob:
            pw, pd = float(hob.get("w", 0.58)), float(hob.get("d", 0.51))
            if pd > d - 0.08:
                notes.append(f"hob depth-wise size {pd:.3f} cut to {d - 0.08:.3f} m")
                pd = d - 0.08
            hx, hy = float(hob.get("x", 0.0)), float(hob["y"]) if hob.get("y") is not None else 0.0
            hy = min(max(hy, -d / 2 + 0.03 + pd / 2), d / 2 - 0.03 - pd / 2)
            if pw > w - 0.04:
                notes.append(f"hob width {pw:.3f} cut to {w - 0.04:.3f} m")
                pw = w - 0.04
            hx2 = min(max(hx, -w / 2 + 0.02 + pw / 2), w / 2 - 0.02 - pw / 2)
            if abs(hx2 - hx) > 1e-9:
                notes.append(f"hob x {hx:.3f} moved to {hx2:.3f} m (inside the run)")
                hx = hx2
            if hole is not None and hx - pw / 2 < hole[1] + 0.02 and hx + pw / 2 > hole[0] - 0.02:
                raise ValueError("hob overlaps the sink")
            _hob_geoms(root, hx, hy, h, pw, pd, HOB_T, hob.get("zones", 4))
        if upstand > 0:
            root.add(M.box("upstand", (0.0, d / 2 - 0.006, h + upstand / 2), (w, 0.012, upstand), SLAB_MAT, SLAB_PHYS))
        part = M.Part("counter_run", root, free)
        part.notes = notes
        return part

    @M.part_function
    def cooktop(w: float = 0.58, d: float = 0.51, h: float = HOB_T, zones: int = 4, free: bool = False) -> M.Part:
        """Hob plate alone (glass, zone rings): for a measured stove box lying on a counter; h = the plate thickness."""
        root = M.Body("hob")
        _hob_geoms(root, 0.0, 0.0, 0.0, w, d, h, zones)
        return M.Part("cooktop", root, free)

    @M.part_function
    def bed_frame(w: float, d: float, h: float, leg_h: float = 0.12, rail_t: float = 0.03, slot_depth: float = 0.0,
                  headboard_h: float = 0.0, headboard_t: float = 0.04, deck_t: float = 0.018, leg_w: float = 0.05,
                  free: bool = False, phys: str = "solid_wood") -> M.Part:
        """Bed frame: legs, two side rails, foot rail (head rail when there is no headboard), a deck board the
        mattress lies on. h = top of the rails (the measured frame box without the headboard); the deck top is
        h - slot_depth: slot_depth 0 = platform (a mattress of the full footprint lies on top), > 0 = the mattress
        sits between the rails (its footprint is then (w - 2 rail_t) x (d - rail_t - head thickness), in notes).
        Head end = +y (the back); headboard_h = its top above the FLOOR (0 = none, else > h). The floor gap under
        the rails is leg_h."""
        rail_h = h - leg_h
        if rail_h < 0.05:
            raise ValueError(f"bed frame h {h} leaves no rail above legs of {leg_h}")
        if slot_depth < 0 or slot_depth + deck_t > rail_h + 1e-9:
            raise ValueError("slot_depth must be within the rail height")
        hb = headboard_h > 0
        if hb and headboard_h <= h:
            raise ValueError("headboard_h is its top above the floor and must be above h")
        if w < 4 * rail_t or d < 4 * rail_t + headboard_t:
            raise ValueError("bed frame footprint too small")
        root = M.Body("frame")
        zr = leg_h + rail_h / 2
        head_t = headboard_t if hb else rail_t
        for s, nm in ((-1, "rail_l"), (1, "rail_r")):
            root.add(M.box(nm, (s * (w / 2 - rail_t / 2), 0.0, zr), (rail_t, d, rail_h), "carcass", phys))
        root.add(M.box("rail_foot", (0.0, -d / 2 + rail_t / 2, zr), (w - 2 * rail_t, rail_t, rail_h), "carcass", phys))
        if hb:
            root.add(M.box("headboard", (0.0, d / 2 - head_t / 2, (leg_h + headboard_h) / 2),
                           (w - 2 * rail_t, head_t, headboard_h - leg_h), "front", phys))
        else:
            root.add(M.box("rail_head", (0.0, d / 2 - rail_t / 2, zr), (w - 2 * rail_t, rail_t, rail_h), "carcass", phys))
        dk_d = d - rail_t - head_t
        root.add(M.box("deck", (0.0, (rail_t - head_t) / 2, h - slot_depth - deck_t / 2), (w - 2 * rail_t, dk_d, deck_t),
                       "carcass", phys))
        ys = [-d / 2 + leg_w / 2, d / 2 - leg_w / 2] + ([0.0] if d > 1.5 else [])
        for i, y in enumerate(ys):
            for s in (-1, 1):
                root.add(M.box(f"leg{i}{'l' if s < 0 else 'r'}", (s * (w / 2 - leg_w / 2), y, leg_h / 2), (leg_w, leg_w, leg_h),
                               "carcass", phys))
        part = M.Part("bed_frame", root, free)
        part.notes = [f"mattress slot {w - 2 * rail_t:.3f} x {dk_d:.3f} m, deck top at z = {h - slot_depth:.3f} m"]
        return part

    @M.part_function
    def sit_stand_desk_panel(w: float = 1.4, d: float = 0.7, h: float = 0.72, lift: float = 0.48, top_t: float = 0.025,
                             foot_h: float = 0.04, panel_side: str = "front", panel_h: float | None = None,
                             panel_inset: float = 0.05, panel_t: float = L.PANEL_T, free: bool = True,
                             top_phys: str = "engineered_wood") -> M.Part:
        """library.sit_stand_desk + a modesty panel hanging under the top along a long side (front = -y, back, or
        both), on the lift body. panel_h None = half the height under the top [arbitrary]."""
        if panel_side not in ("front", "back", "both"):
            raise ValueError("panel_side must be front, back or both")
        desk = L.sit_stand_desk(w=w, d=d, h=h, lift=lift, top_t=top_t, foot_h=foot_h, free=free, top_phys=top_phys)
        ph = 0.5 * (h - top_t) if panel_h is None else float(panel_h)
        z0 = h - top_t - ph
        if z0 < foot_h + 0.01:
            raise ValueError(f"panel of {ph} m reaches the feet")
        y = d / 2 - panel_inset - panel_t / 2
        if y < 0.07:                                   # columns + cross bar occupy |y| < 0.05
            raise ValueError("desk too shallow for a panel clear of its columns")
        lb = next(b for b in desk.root.children if b.name == "lift")
        for s, nm in ((-1, "front"), (1, "back")):
            if panel_side in (nm, "both"):
                lb.add(M.box(f"modesty_{nm}", (0.0, s * y, z0 + ph / 2), (w - 0.04, panel_t, ph), "front", "engineered_wood"))
        part = M.Part("sit_stand_desk_panel", desk.root, free)
        part.notes = list(desk.notes)
        return part

    # ── parts that replace a library part ───────────────────────────────────────────────────
    # Both names replace the library's part of the same name in the S2 registry (same arguments + new ones).
    BODY_RATIO = 0.85 / 0.60      # machine height / width of a domestic front loader (the library's own defaults)
    PEDESTAL_MIN = 0.15           # [arbitrary] a box this much taller than the machine of its width stands on a pedestal
    DOOR_W_SHARE = 0.80           # [arbitrary] outer door diameter / machine width (about 0.48 m on a 0.60 m machine)
    DOOR_Z_SHARE = 0.47           # [arbitrary] door centre / machine height
    DOOR_RING = 0.07              # door ring over the aperture (library: door_r = aperture + 0.07)
    BAND_H = 0.11                 # [arbitrary] control band height

    @M.part_function
    def front_loader(w: float = 0.6, d: float = 0.62, h: float = 0.85, hinge: str = "left", door_range=(0.0, 150.0),
                     detergent: bool = True, knob: bool = True, feet_h: float = 0.02, free: bool = True,
                     pedestal_h: float | None = None, door_d: float | None = None, door_z: float | None = None,
                     control_band: bool = True) -> M.Part:
        """Front-loading washer / dryer with the door taken from the measured box: shell, front plate with an OPEN
        round aperture, drum, round door (pivot on its front edge), dark control band along the top of the front,
        detergent drawer (slide), selector knob. The machine itself is BODY_RATIO x w tall; a box taller than that by
        PEDESTAL_MIN or more stands on a plain pedestal (pedestal_h None = that difference, 0 = none: the machine
        takes the whole height). door_d = outer door diameter (None = 0.80 x w), door_z = door centre above the
        part's floor (None = pedestal + 0.47 x machine height). d includes the door."""
        if hinge not in ("left", "right"):
            raise ValueError("hinge must be left or right")
        notes = []
        if pedestal_h is None:
            extra = h - BODY_RATIO * w
            zp = extra if extra >= PEDESTAL_MIN else 0.0
            if zp:
                notes.append(f"box {h:.3f} m tall for a {w:.3f} m wide machine: pedestal {zp:.3f} m by code (machine {h - zp:.3f} m)")
        else:
            zp = float(pedestal_h)
        hm = h - zp
        st, door_t, door_gap, n_drum = 0.02, 0.05, 0.008, 20
        y_face, yb = -d / 2 + door_t + door_gap, d / 2
        root = M.Body("machine", mass_rule=("machine",))
        z0 = zp + (feet_h if zp == 0 else 0.0)
        if zp > 0:
            root.add(M.box("pedestal", (0, (y_face + yb) / 2, zp / 2), (w, yb - y_face, zp), "appliance", "steel"))
            root.add(M.box("pedestal_line", (0, y_face - 0.001, zp - 0.004), (w - 0.01, 0.002, 0.004), "dark", None, False))
        elif feet_h > 0:
            for x, nm in ((-1, "foot_l"), (1, "foot_r")):
                for y, ny in ((y_face + 0.06, "f"), (yb - 0.06, "b")):
                    root.add(M.cyl(f"{nm}{ny}", (x * (w / 2 - 0.05), y, feet_h / 2), 0.02, feet_h, "rubber", "rubber"))
        zc_body = (z0 + h) / 2
        root.add(M.box("side_l", (-w / 2 + st / 2, (y_face + yb) / 2, zc_body), (st, yb - y_face, h - z0), "appliance", "steel"))
        root.add(M.box("side_r", (w / 2 - st / 2, (y_face + yb) / 2, zc_body), (st, yb - y_face, h - z0), "appliance", "steel"))
        iw = w - 2 * st
        root.add(M.box("back", (0, yb - st / 2, zc_body), (iw, st, h - z0), "appliance", "steel"))
        root.add(M.box("top", (0, (y_face + yb - st) / 2, h - st / 2), (iw, yb - st - y_face, st), "appliance", "steel"))
        root.add(M.box("bottom", (0, (y_face + yb - st) / 2, z0 + st / 2), (iw, yb - st - y_face, st), "appliance", "steel"))
        zlo, zhi = z0 + st, h - st
        band = BAND_H if control_band else 0.0
        door_r = min((DOOR_W_SHARE * w if door_d is None else float(door_d)) / 2, w / 2 - 0.03)
        a = door_r - DOOR_RING                               # aperture radius
        if a < 0.08:
            raise ValueError(f"front loader {w} m wide: door of radius {door_r:.3f} m leaves no aperture")
        lo, hi = zlo + a + 0.01, zhi - band - a - 0.005
        if hi < lo:
            raise ValueError(f"front loader: machine height {hm:.3f} m too low for a door of diameter {2 * door_r:.3f} m under the control band")
        want = zp + DOOR_Z_SHARE * hm if door_z is None else float(door_z)
        zc = min(max(want, lo), hi)
        if abs(zc - want) > 1e-6:
            notes.append(f"door centre {want:.3f} moved to {zc:.3f} m (inside the front plate)")
        r_d = min(a / 0.62, w / 2 - st - 0.02, zc - zlo - 0.005, zhi - zc - 0.005)
        ft = st
        yf = y_face + ft / 2
        root.add(M.box("plate_bottom", (0, yf, (zlo + zc - a) / 2), (iw, ft, zc - a - zlo), "appliance", "steel"))
        band_top_lo = zc + a
        root.add(M.box("plate_l", ((-iw / 2 - a) / 2, yf, zc), (iw / 2 - a, ft, 2 * a), "appliance", "steel"))
        root.add(M.box("plate_r", ((iw / 2 + a) / 2, yf, zc), (iw / 2 - a, ft, 2 * a), "appliance", "steel"))
        K = 12
        for sx in (-1, 1):
            for sz in (-1, 1):
                for k in range(K):
                    xa, xb = a * k / K, a * (k + 1) / K
                    c = math.sqrt(max(a * a - xa * xa, 0.0))
                    if a - c < 1e-3:
                        continue
                    root.add(M.box(f"plate_c{sx:+d}{sz:+d}_{k}", (sx * (xa + xb) / 2, yf, zc + sz * (c + a) / 2),
                                   (xb - xa, ft, a - c), "appliance", "steel"))
        slot_w, slot_h = 0.18, 0.07
        sx0, sz0 = -iw / 2 + 0.02, zhi - 0.025 - slot_h
        if detergent and sz0 < band_top_lo + 0.005:
            detergent = False
            notes.append("no room above the door for the detergent drawer: left out")
        band_h = zhi - band_top_lo
        rx0 = -iw / 2
        if detergent:
            root.add(M.box("band_l", (-iw / 2 + 0.01, yf, (band_top_lo + zhi) / 2), (0.02, ft, band_h), "appliance", "steel"))
            root.add(M.box("band_slot_top", (sx0 + slot_w / 2, yf, (sz0 + slot_h + zhi) / 2), (slot_w, ft, zhi - sz0 - slot_h), "appliance", "steel"))
            root.add(M.box("band_slot_bottom", (sx0 + slot_w / 2, yf, (band_top_lo + sz0) / 2), (slot_w, ft, sz0 - band_top_lo), "appliance", "steel"))
            rx0 = sx0 + slot_w
            root.add(M.box("band_r", ((rx0 + iw / 2) / 2, yf, (band_top_lo + zhi) / 2), (iw / 2 - rx0, ft, band_h), "appliance", "steel"))
        else:
            root.add(M.box("band", (0, yf, (band_top_lo + zhi) / 2), (iw, ft, band_h), "appliance", "steel"))
        if control_band:                                     # look only: the dark control strip beside the drawer
            bx0 = rx0 + (0.01 if detergent else 0.0)
            root.add(M.box("control_band", ((bx0 + iw / 2) / 2, y_face - 0.001, zhi - band / 2), (iw / 2 - bx0, 0.002, band - 0.01), "dark", None, False))
        dd = min(yb - st - (y_face + ft) - 0.02, 0.5)
        ydc = y_face + ft + 0.005 + dd / 2
        tw = 2 * math.pi * (r_d - 0.006) / n_drum * 1.02
        for k in range(n_drum):
            ang = 2 * math.pi * k / n_drum
            root.add(M.box(f"drum{k}", ((r_d - 0.006) * math.cos(ang), ydc, zc + (r_d - 0.006) * math.sin(ang)), (tw, dd, 0.01),
                           "steel", "steel", quat=M.qy(90 - math.degrees(ang))))
        root.add(M.cyl("drum_back", (0, ydc + dd / 2 + 0.006, zc), r_d - 0.012, 0.01, "steel", "steel", quat=M.qx(90)))
        off = 0.015
        db = M.Body("door", mass_rule=("hollow_shell", "plastic"))
        sgn = 1.0 if hinge == "left" else -1.0
        dcx = sgn * (off + door_r)
        db.add(M.cyl("disc", (dcx, door_t / 2, 0), door_r, door_t, "dark", "plastic", quat=M.qx(90)))   # tinted door glass reads dark
        nb = 24
        bw = 0.16 * door_r
        for k in range(nb):
            ang = 2 * math.pi * k / nb
            rr = door_r - bw / 2
            db.add(M.box(f"bezel{k}", (dcx + rr * math.cos(ang), -0.002, rr * math.sin(ang)),
                         (2 * math.pi * rr / nb * 1.1, 0.004, bw), "chrome", None, collide=False, quat=M.qy(90 - math.degrees(ang))))
        db.add(M.box("grip", (dcx + sgn * (door_r * 0.75), -0.012, 0.0), (0.03, 0.024, 0.12), "dark", "plastic"))
        db.joints.append(L._j("hinge", "hinge", (0, 0, -sgn), door_range, L.J_DOOR))
        db.pos = (-dcx, -d / 2, zc)
        if not (abs(db.pos[0]) < w / 2):
            raise ValueError("door pivot outside the cabinet width")
        root.children.append(db)
        if detergent:
            dr = M.Body("detergent")
            dr.add(M.box("front", (0, 0.006, slot_h / 2), (slot_w - 0.006, 0.012, slot_h - 0.006), "appliance", "plastic"))
            tray_d = min(0.3, yb - st - y_face - 0.05)
            dr.add(M.box("tray", (0, 0.012 + ft + tray_d / 2, 0.022), (slot_w - 0.02, tray_d, 0.04), "appliance", "plastic"))
            dr.joints.append(L._j("slide", "slide", (0, -1, 0), (0.0, 0.8 * tray_d), L.J_DRAWER))
            dr.pos = (sx0 + slot_w / 2, y_face - 0.012, sz0 + 0.003)
            root.children.append(dr)
        if knob:
            kb = M.Body("knob")
            kb.add(M.cyl("dial", (0, -0.011, 0), 0.028, 0.02, "chrome" if control_band else "dark", "plastic", quat=M.qx(90)))
            kb.add(M.box("mark", (0, -0.0215, 0.018), (0.004, 0.002, 0.012), "chrome", None, collide=False))
            kb.joints.append(L._j("turn", "hinge", (0, 1, 0), (-165.0, 165.0), L.J_SMALL))
            kb.pos = (iw / 2 - 0.12, y_face - 0.0005 - (0.002 if control_band else 0.0), zhi - 0.025 - 0.035)
            root.children.append(kb)
        part = M.Part("front_loader", root, free)
        part.notes = notes
        return part

    @M.part_function
    def builtin_surround(w: float, d: float, h: float, divider_x=(), end_panels: bool = False, top: bool = True,
                         back: bool = False, divider_t: float = 0.022, top_t: float = 0.024, free: bool = False,
                         phys: str = "engineered_wood", columns=(), door_range=(0.0, 110.0), handles: bool = True) -> M.Part:
        """Fixed built-in surround with cavities for appliances: vertical dividers (plus end panels at +-w/2 when
        end_panels), a top over the full width, optional back; no bottom (appliances stand on the floor).
        columns (left to right seen from the front) put door cupboards / panels into it; without columns it is the
        open surround with dividers at `divider_x`. A column's rows may leave heights free: those stay open bays."""
        if not columns:
            return L.builtin_surround(w=w, d=d, h=h, divider_x=divider_x, end_panels=end_panels, top=top, back=back,
                                      divider_t=divider_t, top_t=top_t, free=free, phys=phys)
        cols = [dict(c) for c in columns]
        x_in0 = -w / 2 + (divider_t if end_panels else 0.0)
        x_in1 = w / 2 - (divider_t if end_panels else 0.0)
        inner = x_in1 - x_in0 - divider_t * (len(cols) - 1)
        fixed = sum(float(c["w"]) if c.get("w") is not None else float(c.get("share", 0.0)) * inner for c in cols)
        free_n = sum(1 for c in cols if c.get("w") is None and c.get("share") is None)
        if fixed > inner + 1e-6 or (free_n == 0 and abs(fixed - inner) > 0.02):
            raise ValueError(f"columns take {fixed:.3f} m of the inner width {inner:.3f} m")
        root = M.Body("surround")
        zt = h - (top_t if top else 0.0)
        xs, x = [], x_in0
        for i, c in enumerate(cols):
            cw = float(c["w"]) if c.get("w") is not None else (float(c["share"]) * inner if c.get("share") is not None else (inner - fixed) / free_n)
            if cw < 0.10:
                raise ValueError(f"column {i}: {cw:.3f} m wide")
            xs.append((x, x + cw))
            x += cw + divider_t
        panels = ([-w / 2 + divider_t / 2] if end_panels else []) + [xs[i][1] + divider_t / 2 for i in range(len(cols) - 1)] + ([w / 2 - divider_t / 2] if end_panels else [])
        for i, px in enumerate(panels):
            root.add(M.box(f"divider{i}", (px, 0, zt / 2), (divider_t, d, zt), "carcass", phys))
        if top:
            root.add(M.box("top", (0, 0, h - top_t / 2), (w, d, top_t), "carcass", phys))
        if back:
            root.add(M.box("back", (0, d / 2 - 0.004, zt / 2), (w, 0.008, zt), "carcass", phys))
        notes = []
        for i, (c, (xa, xb)) in enumerate(zip(cols, xs)):
            last = 0.0
            for ri, row in enumerate(sorted(c.get("rows") or [], key=lambda r_: float(r_["z0"]))):
                rz0, rz1 = float(row["z0"]), min(float(row["z1"]), zt)
                kind = row.get("kind", "doors")
                if not (last - 1e-6 <= rz0 < rz1):
                    raise ValueError(f"column {i} row {ri}: z0/z1 {rz0}/{rz1} overlap or lie outside [0, {zt:.3f}]")
                last = rz1
                if kind == "open":
                    continue
                cw, ch = xb - xa, rz1 - rz0
                if kind == "panel":
                    pb = M.Body(f"panel{i}_{ri}", pos=((xa + xb) / 2, 0.0, rz0))
                    pb.add(M.box("front", (0.0, -d / 2 + L.FRONT_T / 2, ch / 2), (cw - L.REVEAL, L.FRONT_T, ch - L.REVEAL), "front", phys))
                    root.children.append(pb)
                elif kind in ("doors", "drawers", "flap_up", "flap_down"):
                    if ch < 4 * L.PANEL_T or cw < 4 * L.PANEL_T or d < 3 * L.PANEL_T:
                        raise ValueError(f"column {i} row {ri}: cell {cw:.3f} x {ch:.3f} m too small for a cupboard")
                    cab = L.cabinet(w=cw, d=d, h=ch, rows=[{"z0": 0.0, "z1": ch, "kind": kind, "count": int(row.get("count", 1)),
                                                             "hinges": row.get("hinges", "auto"), **({"range": row["range"]} if "range" in row else {})}],
                                    handles=handles, door_range=door_range)
                    cab.root.name = f"cell{i}_{ri}"
                    cab.root.pos = ((xa + xb) / 2, 0.0, rz0)
                    root.children.append(cab.root)
                    notes += list(getattr(cab, "notes", []) or [])
                else:
                    raise ValueError(f"column {i} row {ri}: kind {kind!r} not in doors / drawers / flap_up / flap_down / panel / open")
        part = M.Part("builtin_surround", root, free)
        part.notes = notes
        return part

    return {"cabinet_custom": cabinet_custom, "counter_run": counter_run, "cooktop": cooktop, "bed_frame": bed_frame,
            "sit_stand_desk_panel": sit_stand_desk_panel, "front_loader": front_loader, "builtin_surround": builtin_surround}
