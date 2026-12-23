"""harness/testlib/lines.py - the closed test library.

Lines: conservation, rest, period / time constant, static deflection, known-size recovery, planted defect; each with a
default threshold fixed in the library before any run. A test of a skill is a
list of lines picked from here (TEST.md, written by the skill tester - never by the builder); the
runner draws each line's parameters from a hidden seed, a measuring function on the test side runs the skill's product
in MuJoCo and returns the measured quantities, and the line compares them with its closed-form answer.
The library holds NO simulator code: answers are formulas, so they cannot be tuned to a skill.
Thresholds: fixed here before any admission run. Source of each = a measured record where one exists (named in the
line's note), else [arbitrary]. This folder is inside the md5 guard (runner/guard.py), so an edit by the builder is
refused. Lines for liquid slosh, catenary, wind and the Peirce cantilever are not in the library.
0 model calls; standard library only.
"""
from __future__ import annotations

import math
import random

G = 9.81


class Line:
    """id, category, params {name: (lo, hi)}, answer(params) -> dict, compare(measured, answer, thr) -> residual dict."""

    def __init__(self, id, category, params, answer, measured, threshold, mode, note):
        self.id, self.category, self.params, self.answer = id, category, params, answer
        self.measured, self.threshold, self.mode, self.note = measured, threshold, mode, note

    def draw(self, rng):
        """Parameters from the runner's rng (the builder never sees the seed). Sorted names -> the same seed gives
        the same draw on every run."""
        return {k: round(rng.uniform(*self.params[k]), 6) for k in sorted(self.params)}

    def judge(self, params, measured):
        """-> {"residual", "threshold", "pass"}; a missing or non-finite measured value is a FAIL (residual inf)."""
        ans = self.answer(params)
        worst = 0.0
        for k in self.measured:
            v = measured.get(k)
            if self.mode == "bool":
                r = 0.0 if (isinstance(v, bool) and v == ans[k]) else math.inf
            elif not isinstance(v, (int, float)) or isinstance(v, bool) or v != v or abs(v) == math.inf:
                r = math.inf
            elif self.mode == "rel":
                r = abs(v - ans[k]) / abs(ans[k])
            elif self.mode == "abs":
                r = abs(v - ans[k])
            elif self.mode == "min":                       # measured must be >= answer - the shortfall is the residual
                r = max(0.0, ans[k] - v)
            else:
                raise ValueError(self.mode)
            worst = max(worst, r)
        return {"residual": worst, "threshold": self.threshold, "pass": bool(worst <= self.threshold)}


def _slide_params():
    return {"theta_deg": (5.0, 40.0), "mu": (0.1, 0.9)}


def _slide_answer(p):
    return {"slid": math.tan(math.radians(p["theta_deg"])) > p["mu"]}


def slide_draw(rng):
    """slide.incline draws until the case is at least 0.05 away from the edge tan(theta) = mu, so the answer does not
    hinge on solver friction error [arbitrary 0.05]."""
    while True:
        p = {k: round(rng.uniform(*_slide_params()[k]), 6) for k in sorted(_slide_params())}
        if abs(math.tan(math.radians(p["theta_deg"])) - p["mu"]) >= 0.05:
            return p


LINES = {ln.id: ln for ln in [
    Line("conservation.mass", "conservation", {"mass_kg": (0.05, 20.0)}, lambda p: {"mass_end_kg": p["mass_kg"]},
         ["mass_end_kg"], 0.01, "rel", "total mass after the run = mass put in; 1 % [arbitrary]"),
    Line("conservation.count", "conservation", {"n": (10, 2000)}, lambda p: {"n_end": float(round(p["n"]))},
         ["n_end"], 0.0, "abs", "pieces / particles inside the container at rest = the count put in (S9 '0 particles leave')"),
    Line("rest.speed", "rest", {}, lambda p: {"max_speed_last_1s_mps": 0.0},
         ["max_speed_last_1s_mps"], 0.01, "abs", "rest = every free body / flex vertex net move < 1 cm/s over the last 1 s (net displacement, not one-step speed; hinges < 0.02 rad/s in S3)"),
    Line("period.torsion_spring", "period", {"inertia_kgm2": (0.05, 2.0), "stiffness_Nm_per_rad": (1.0, 50.0)},
         lambda p: {"period_s": 2 * math.pi * math.sqrt(p["inertia_kgm2"] / p["stiffness_Nm_per_rad"])},
         ["period_s"], 0.05, "rel", "undamped sprung door: T = 2 pi sqrt(I / k); 5 % [arbitrary]"),
    Line("period.pendulum", "period", {"length_m": (0.1, 1.5)},
         lambda p: {"period_s": 2 * math.pi * math.sqrt(p["length_m"] / G)},
         ["period_s"], 0.05, "rel", "small-angle point pendulum; 5 % [arbitrary]"),
    Line("time_constant.damped_rotation", "time_constant",
         {"inertia_kgm2": (0.05, 2.0), "damping_Nms_per_rad": (0.02, 1.0), "stiffness_Nm_per_rad": (5.0, 50.0)},
         lambda p: {"envelope_tau_s": 2 * p["inertia_kgm2"] / p["damping_Nms_per_rad"]},
         ["envelope_tau_s"], 0.10, "rel", "underdamped door: amplitude envelope exp(-t / tau), tau = 2 I / c; 10 % [arbitrary]"),
    Line("static_deflection.press", "static_deflection",
         {"force_N": (1.0, 20.0), "height_m": (0.05, 0.3), "youngs_Pa": (2e3, 5e4), "area_m2": (0.01, 0.2)},
         lambda p: {"deflection_m": p["force_N"] * p["height_m"] / (p["youngs_Pa"] * p["area_m2"])},
         ["deflection_m"], 0.15, "rel", "flat press of a soft block: delta = F h / (E A); 15 % [arbitrary]"),
    Line("static_deflection.spring_angle", "static_deflection",
         {"torque_Nm": (0.1, 5.0), "stiffness_Nm_per_rad": (1.0, 50.0)},
         lambda p: {"angle_rad": p["torque_Nm"] / p["stiffness_Nm_per_rad"]},
         ["angle_rad"], 0.05, "rel", "sprung joint under a constant torque: theta = tau / k; 5 % [arbitrary]"),
    Line("known_size.box", "known_size", {"sx_m": (0.1, 2.5), "sy_m": (0.1, 2.5), "sz_m": (0.1, 2.5)},
         lambda p: {"sx_m": p["sx_m"], "sy_m": p["sy_m"], "sz_m": p["sz_m"]},
         ["sx_m", "sy_m", "sz_m"], 0.01, "abs", "a box of known size is recovered within 1 cm per axis [arbitrary]"),
    Line("free_fall.time", "period", {"height_m": (0.2, 2.0)},
         lambda p: {"fall_time_s": math.sqrt(2 * p["height_m"] / G)},
         ["fall_time_s"], 0.03, "rel", "free-fall time from rest; 3 % [arbitrary]"),
    Line("slide.incline", "rest", _slide_params(), _slide_answer, ["slid"], 0.0, "bool",
         "a block on an incline slides iff tan(theta) > mu; draws keep 0.05 from the edge"),
    Line("planted_defect.recall", "planted_defect", {}, lambda p: {"recall": 0.8},
         ["recall"], 0.0, "min", "share of planted defects the checker flags >= 0.8"),
    Line("planted_defect.false_alarm", "planted_defect", {}, lambda p: {"false_alarm_margin": 0.0},
         ["false_alarm_margin"], 0.0, "min", "0.15 - false-alarm share >= 0 (false <= 0.15)"),
]}
LINES["slide.incline"].draw = slide_draw
CATEGORIES = ("conservation", "rest", "period", "time_constant", "static_deflection", "known_size", "planted_defect")
FALSE_ALARM_MAX = 0.15


def planted_scores(planted, flagged, n_clean):
    """planted / flagged = sets of (object, factor) the runner planted / the checker flagged; n_clean = number of
    clean (object, factor) cells shown. -> measured dict for the two planted_defect lines. The plant log stays with
    the runner; the checker never sees it."""
    planted, flagged = set(planted), set(flagged)
    recall = len(planted & flagged) / len(planted) if planted else 0.0
    false = len(flagged - planted) / n_clean if n_clean else math.inf
    return {"recall": recall, "false_alarm_margin": FALSE_ALARM_MAX - false}


def rng_for(seed, line_id, draw_index):
    """One independent, repeatable rng per (seed, line, draw): the same seed gives the same parameters on every run
    and on every machine (random.Random seeded with a str uses sha512, not the process hash seed)."""
    return random.Random(f"{seed}|{line_id}|{draw_index}")


# ---------------------------------------------------------------------------------------------------------------------
# Lines added for the skills built later (before any skill version was admitted). Margin form: a quantity that
# must stay <= a limit is mode "abs" against answer 0 (residual = the measured value); >= a limit is mode "min".
# There is no line for liquid, airflow and cable: these are not simulated.
# ---------------------------------------------------------------------------------------------------------------------
def _u(name):                      # a hidden coin: the answer is True iff the drawn u < 0.5
    return lambda p: p[name] < 0.5


_4B = [
    # --- S1 room measurement (p) ---
    Line("photo.box_mask_ok_share", "photo", {}, lambda p: {"ok_share": 0.52}, ["ok_share"], 0.0, "min",
         "share of (object, frame) pairs with a stage-1 mask whose measured box projects onto it with IoU >= 0.30 must be "
         ">= 0.52 = the stage-1 boxes' own share 289 / 555 checked pairs on one development room"),
    Line("photo.low_link_flagged", "photo", {}, lambda p: {"all_low_links_flagged": True}, ["all_low_links_flagged"], 0.0,
         "bool", "every pair below IoU 0.30 carries the flag low_iou and its object is marked estimated - not refused"),
    Line("photo.height_vs_depth_share", "photo", {}, lambda p: {"share": 0.8}, ["share"], 0.0, "min",
         "CIRCULAR, NOT ADMISSION EVIDENCE (a skill that sets the top to the 98th percentile of its own "
         "depth points passes by construction; kept as a record line, replaced as evidence by photo.heldout_top_share). "
         "share of objects whose measured top height is within 5 cm of the 98th percentile height of their own depth "
         "points >= 0.8; 5 cm and 0.8 [arbitrary]"),
    Line("photo.heldout_top_share", "photo", {}, lambda p: {"share": 0.8}, ["share"], 0.0, "min",
         "cross-view height check: the skill measures the room from a pack WITHOUT a hidden 30 % of the capture frames "
         "(blocks of 10 consecutive frames); of the objects with >= 200 mask depth points in well-linked HELD-OUT frames, "
         ">= 0.8 have their measured top within 5 cm of the 98th percentile height of those held-out points; fewer than "
         "5 such objects = FAIL. 5 cm, 0.8, 30 %, 10, 200, 5 [arbitrary]; basis seen before any skill ran on it: on the "
         "pack of one development room the held-in vs held-out 98th percentiles themselves agree within 5 cm for 0.88 of 17 objects"),
    # --- S2 part / MJCF authoring ---
    Line("joint.sweep_clear", "known_size", {"sx_m": (0.3, 1.2), "sy_m": (0.3, 0.7), "sz_m": (0.4, 2.2), "kind_u": (0.0, 1.0)},
         lambda p: {"clear": True}, ["clear"], 0.0, "bool",
         "the authored object compiles and each joint swept alone over its range has 0 pairs of its own collision geoms "
         "deeper than 2 mm [arbitrary]"),
    Line("part.door_width", "known_size", {"door_width_m": (0.25, 0.6), "sz_m": (0.4, 2.2)},
         lambda p: {"door_width_m": p["door_width_m"]}, ["door_width_m"], 0.01, "abs",
         "the moving leaf of a hinged door has the door width asked for within 1 cm [arbitrary]"),
    Line("joint.drawer_travel", "known_size", {"travel_m": (0.2, 0.5)}, lambda p: {"travel_m": p["travel_m"]},
         ["travel_m"], 0.01, "abs", "a drawer's slide range = the travel asked for within 1 cm [arbitrary]"),
    # --- S3 behaviour tests ---
    Line("rider.carried", "rest", {"lift_m": (0.05, 0.3), "mu": (0.3, 1.0), "on_host_u": (0.0, 1.0)},
         lambda p: {"carried": _u("on_host_u")(p)}, ["carried"], 0.0, "bool",
         "a rider on the lifted desk is carried; the same box on a fixed shelf beside it is not"),
    Line("drive.limit", "static_deflection", {"range_rad": (0.5, 2.0), "block_frac": (0.3, 1.6)},
         lambda p: {"reached_rad": p["range_rad"] * min(1.0, p["block_frac"])}, ["reached_rad"], 0.05, "abs",
         "a door driven to its limit stops at its range or at the fixed post placed at block_frac of it; 0.05 rad [arbitrary]"),
    Line("overlap.planted", "planted_defect", {"depth_m": (0.005, 0.03), "planted_u": (0.0, 1.0)},
         lambda p: {"start_overlap": _u("planted_u")(p)}, ["start_overlap"], 0.0, "bool",
         "two boxes planted depth_m into each other are reported as a start overlap; the same boxes depth_m apart are not"),
    Line("remove_support.falls", "rest", {"height_m": (0.5, 1.0), "remove_main_u": (0.0, 1.0)},
         lambda p: {"fell": _u("remove_main_u")(p)}, ["fell"], 0.0, "bool",
         "a rider falls (drop >= 50 % of the support height) when the support under its centre is deleted, "
         "and stays when only the second support it touches is deleted"),
    # --- S4 collider simplification ---
    Line("collider.handle_blocked_cm3", "known_size",
         {"span_m": (0.10, 0.18), "depth_m": (0.03, 0.06), "bar_m": (0.008, 0.014)},
         lambda p: {"blocked_cm3": 0.0}, ["blocked_cm3"], 1.0, "abs",
         "collider-filled visual-open space inside a handle loop (5 mm finger sphere) <= 1 cm3"),
    Line("collider.p95_dev_mm", "known_size", {"size_m": (0.1, 0.6), "shape_u": (0.0, 1.0)},
         lambda p: {"over_p95_mm": 0.0, "under_p95_mm": 0.0}, ["over_p95_mm", "under_p95_mm"], 10.0, "abs",
         "collider vs visual surface p95 <= 10 mm both ways"),
    Line("collider.geoms_per_part", "known_size", {"size_m": (0.1, 0.6), "shape_u": (0.0, 1.0)},
         lambda p: {"geoms_per_part_max": 0.0}, ["geoms_per_part_max"], 8.0, "abs",
         "collision geoms per rigid part <= 8"),
    Line("collider.rtf", "rest", {}, lambda p: {"rtf": 1.0}, ["rtf"], 0.0, "min",
         "real-time factor >= 1.0 on one core at the normalised options, all bodies awake, on the test scene "
         "of 40 copies [arbitrary count]"),
    # --- S5 mesh split / articulation ---
    Line("articulation.roll_m", "rest", {"push_dir_deg": (0.0, 360.0)}, lambda p: {"roll_m": 1.0}, ["roll_m"], 0.0, "min",
         "articulated chair: base moves >= 1.0 m after 25 N x 1 s + 2 s coast"),
    Line("articulation.rigid_control_m", "rest", {"push_dir_deg": (0.0, 360.0)}, lambda p: {"moved_m": 0.0}, ["moved_m"],
         0.01, "abs", "the same mesh as one rigid body moves <= 0.01 m under the same 25 N push"),
    Line("articulation.wheels_rotate", "rest", {"push_dir_deg": (0.0, 360.0)}, lambda p: {"all_wheels_rotate": True},
         ["all_wheels_rotate"], 0.0, "bool", "every wheel's roll changes > 1 deg during the push"),
    Line("articulation.seat_swivel_deg", "rest", {}, lambda p: {"swivel_deg": 90.0}, ["swivel_deg"], 0.0, "min",
         "seat hinge turns >= 90 deg after 1.5 N m x 1.5 s"),
    Line("articulation.stable", "rest", {"push_dir_deg": (0.0, 360.0)}, lambda p: {"stable": True}, ["stable"], 0.0, "bool",
         "finite state and tilt < 30 deg during push + coast"),
    # --- S6 sprung articulation ---
    Line("door.rest_angle", "static_deflection", {"rest_angle_rad": (0.0, 1.2), "inertia_kgm2": (0.05, 2.0)},
         lambda p: {"rest_angle_rad": p["rest_angle_rad"]}, ["rest_angle_rad"], 0.035, "abs",
         "the photographed rest angle is held: released 0.3 rad away from it, the door is back within 2 deg of it after 5 s [all arbitrary]"),
    Line("door.self_close", "time_constant", {"open_angle_rad": (0.5, 1.5), "inertia_kgm2": (0.05, 2.0)},
         lambda p: {"closed_in_time": True}, ["closed_in_time"], 0.0, "bool",
         "a self-closing door released at open_angle is within 0.05 rad of closed by 5 s and stays there [arbitrary]"),
    # --- S7 cloth ---
    Line("cloth.bending_length", "static_deflection",
         {"bending_length_m": (0.06, 0.15), "areal_density_kgm2": (0.1, 0.4)},
         lambda p: {"bending_length_m": p["bending_length_m"]}, ["bending_length_m"], 0.15, "rel",
         "Peirce cantilever: a strip asked to have bending stiffness B = rho g c^3 per width, overhang 2 c, droops to the "
         "chord angle theta with c = L (cos(theta / 2) / (8 tan theta))^(1/3); 15 % [arbitrary]"),
    Line("cloth.hang_length", "static_deflection", {"sheet_len_m": (1.0, 1.6), "box_w_m": (0.5, 0.8)},
         lambda p: {"hang_m": (p["sheet_len_m"] - p["box_w_m"]) / 2}, ["hang_m"], 0.02, "abs",
         "a sheet centred on a box hangs (L - W) / 2 on each side; 2 cm [arbitrary]"),
    Line("photo.cloth_scan_bed_cm", "photo", {}, lambda p: {"scan_mean_dist_cm": 0.0}, ["scan_mean_dist_cm"], 2.8, "abs",
         "settled sheet vs the frozen scan points of a bed of one development room: mean distance <= 2.8 cm"),
    Line("photo.cloth_scan_table_cm", "photo", {}, lambda p: {"scan_mean_dist_cm": 0.0}, ["scan_mean_dist_cm"], 2.2, "abs",
         "settled sheet vs the frozen scan points of a table of one development room: mean distance <= 2.2 cm"),
    # --- S11 light / colour ---
    Line("look.albedo_recovery", "known_size",
         {"albedo_r": (0.1, 0.9), "albedo_g": (0.1, 0.9), "albedo_b": (0.1, 0.9), "power_W": (20.0, 200.0)},
         lambda p: {"albedo_r": p["albedo_r"], "albedo_g": p["albedo_g"], "albedo_b": p["albedo_b"]},
         ["albedo_r", "albedo_g", "albedo_b"], 0.05, "abs",
         "a surface's known albedo is recovered within 0.05 per channel when the light power is given [arbitrary]"),
    Line("look.power_recovery", "known_size", {"power_W": (20.0, 200.0), "albedo": (0.2, 0.8)},
         lambda p: {"power_W": p["power_W"]}, ["power_W"], 0.20, "rel",
         "a known light power is recovered within 20 % when the albedos are given [arbitrary]"),
    Line("photo.region_error", "photo", {}, lambda p: {"region_error": 0.0}, ["region_error"], 10.60, "abs",
         "after-fit region error on the frozen reference photo regions <= 10.60 = upper end of the reference band "
         "(reference 8.60 +- 2)"),
    # --- scene-level lines (a local test never gives the verdict) ---
    Line("scene.neighbour_shift_m", "rest", {}, lambda p: {"max_neighbour_shift_m": 0.0}, ["max_neighbour_shift_m"], 0.01,
         "abs", "no other free object of the whole test scene ends more than 1 cm from its start [arbitrary]"),
    Line("scene.support_sweep_agreement", "rest", {}, lambda p: {"agreement": 0.9}, ["agreement"], 0.0, "min",
         "whole-room remove-support sweep on a frozen reference room: share of the 83 recorded "
         "(support, rider) edges given the recorded class green / red / grey >= 0.9 [arbitrary]; a regression fixture "
         "(recorded reference result), not a ground truth"),
    Line("scene.deep_vertices", "rest", {}, lambda p: {"n_deeper_5mm": 0.0}, ["n_deeper_5mm"], 0.0, "abs",
         "0 cloth / cushion vertices deeper than 5 mm inside a support, a lower layer or a neighbour"),
]
for _ln in _4B:
    assert _ln.id not in LINES, _ln.id
    LINES[_ln.id] = _ln
CATEGORIES = CATEGORIES + ("photo",)
