"""S11 entry: run(request, work_dir) -> dict.
op "render":    {"room" (look_room/1), "look": {"albedo", "lights": [{"name", "power_W"}]}} -> {"images": {camera: png},
                "exposure"} - 8-bit sRGB; one exposure for all cameras: 1 unless > 4 % of the pixels would clip
                (look.render_exposure; written in the PNG text chunk s11_exposure and <png>.json so the fit reads
                radiance back; a copy without them is read at exposure 1; clipped pixels are left out of the fit).
op "fit":       {"room", "photos": {camera: png}, "known": {"lights": [...]} | {"albedo": {...}}, "start"} ->
                {"albedo", "lights", "error_before", "error_after", "estimated"}.
op "fit_scene": {"scene_xml", "cameras_json", "picks_json", "render_wh": [W, H][, "room_dir"]} -> {"renders_npz",
                "look_json", errors}. With "room_dir" the P4 gate is checked first (settled version only).
Blender Cycles is a child process: run it inside a memory-limited scope when RAM is tight; GPU = $ROOMTWIN_GPU (default 0)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import look as L  # noqa: E402


def run(request, work_dir):
    op = request.get("op")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    if op == "render":
        scene = L.scene_from_room(request["room"])
        imgs = L.render_room(scene, request["look"], work / "render", request.get("samples", L.SAMPLES))
        peak = max(float(v.max()) for v in imgs.values())
        exposure = L.render_exposure(imgs)
        out = {}
        for name, img in imgs.items():
            p = work / f"render_{name}.png"
            L.write_png(p, img, exposure)
            out[name] = str(p)
        return {"images": out, "exposure": exposure, "peak_linear": peak}
    if op == "fit":
        scene = L.scene_from_room(request["room"])
        photos, clipped, known_exp = {}, {}, True
        for name, p in request["photos"].items():
            photos[name], _, k = L.read_png(p)
            clipped[name] = L.clipped_mask(p)
            known_exp &= k
        r = L.fit_room(scene, photos, request.get("known"), request.get("start"), work / "fit",
                       request.get("samples", L.SAMPLES), invalid=clipped)
        r["exposure_known"] = bool(known_exp)
        r["estimated"] = bool(r["estimated"] or not known_exp)
        return r
    if op == "fit_scene":
        if request.get("room_dir"):
            L.gate(request["room_dir"])
        return L.fit_scene(request["scene_xml"], request["cameras_json"], request.get("picks_json"),
                           request.get("render_wh", [360, 480]), work / "fit_scene", request.get("samples", L.SAMPLES))
    raise ValueError(f"unknown op {op!r}")
