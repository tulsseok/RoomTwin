# Modified from LiteReality-Agent (Apache-2.0) for RoomTwin.
"""Per-object crops → one clean hosted reference image per object.

Ported from the v2 ``step2 references``. For each non-chair object it scores the
crops, builds a weighted evidence sheet (one dominant view + a support strip),
asks the configured OpenAI image model for a clean object-only render, and
normalizes it onto a 1024² black canvas. Chairs are handled by
:mod:`object_init.chair_clusters` (they need grouping first). Writes:

    <output_root>/<scan>/<Object>/input2imagegen.jpg      # evidence sheet sent to the image model
    <output_root>/<scan>/<Object>/clean_obj_reference.png # the raw generation
    <output_root>/<scan>/<Object>/reference_1024.png   # normalized reference
    <output_root>/<scan>/<Object>/{prompt.txt,reference_meta.json}
    <output_root>/object_reference_manifest.json, index.html
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from litereality_agent.pipeline.scene_init import paths as config
from litereality_agent.pipeline.scene_init.ingest.crop import crop_objects
from litereality_agent.pipeline.scene_init.ingest.references import image_gen as image_model
from litereality_agent.pipeline.scene_init.ingest.references.image_gen import image_workers

# Per-category guidance: the specific structure to preserve when generating the
# clean reference. Keyed by the lowercased category (digits stripped from the id).
CATEGORY_HINTS = {
    "table": "the tabletop shape (round/oval/rectangular) and thickness; the EXACT support type and count — single pedestal vs 3/4 legs vs trestle vs panel ends; apron and stretcher bars; edge profile; leg cross-section (round/square/tapered); the material and finish of the top vs the base (wood, laminate, metal); remove everything resting on the tabletop (cups, papers, laptops, decor)",
    "desk": "the worktop shape and thickness; the leg or pedestal frame and count; any drawer pedestal or modesty panel; cable grommets; whether it is a sit-stand frame; the materials of top vs frame; remove all items on the desk surface",
    "storage": "the overall cabinet/shelf body proportions; the EXACT count and layout of shelves, drawers, and doors; hinged vs sliding doors; open vs closed compartments; handle/knob style and position; plinth/base or wall-mount; the back panel; the material and color of the carcass vs the fronts; remove loose contents and clutter on top or inside",
    "cabinet": "the cabinet body proportions; the exact number and layout of doors and drawers; hinged vs sliding; handles/knobs; legs/plinth or wall-mount; material and color of carcass vs fronts; remove clutter",
    "cupboard": "the cupboard body; door count and split; handles; shelves if open; plinth or wall-mount; material and color; remove contents/clutter",
    "shelf": "the number of shelves and their spacing; open frame vs backed; uprights and brackets; any doors or drawers at the base; material; remove all shelved items",
    "bookshelf": "the number of shelves and spacing; side panels and back; any base cabinet; material; remove the books and contents, keep the empty shelf structure",
    "wardrobe": "the tall cabinet body; door count and type (hinged/sliding/mirrored); handles; plinth; material and color; remove clutter",
    "sofa": "the seat count and cushion divisions (seat + back cushions); armrest shape and height; backrest profile; the base/legs or skirted base; piping and seams; upholstery material and color; keep attached cushions, remove only loose throw pillows/blankets that are clutter",
    "chair": "the backrest shape and height; seat shape; armrests if present; the EXACT base/leg type — 4 legs vs sled vs cantilever vs 5-star caster base vs pedestal; gas-lift/swivel for an office chair; upholstered vs hard shell; material and color",
    "stool": "the seat shape; the leg type and count; any footrest ring or gas-lift base; height; material",
    "bench": "the seat slab; the leg or support type and count; a back if present; material",
    "bed": "the mattress and base proportions; headboard shape and height; footboard if present; the frame and legs; remove loose bedding clutter but keep the basic mattress and headboard form",
    "nightstand": "the small cabinet body; drawer/door count; handles; legs or plinth; material and color; remove items on top",
    "sink": "the basin shape and count (single/double bowl); the faucet/tap form and mounting (only if part of the fixture); a drainer board; the surrounding counter or cabinet only if it belongs to the unit; material (steel/ceramic) and color; remove dishes, soap, and clutter",
    "sink storage": "this is ONE connected fixture — a sink integrated INTO a base storage cabinet. Render the WHOLE unit from the countertop down to the floor, NOT just the sink: the sink basin(s) and any faucet/tap on top, AND the base cabinet directly below it — its doors and/or drawers, handles/knobs, toe-kick/plinth, and carcass sides. Keep the sink and cabinet as a single attached unit. Material of the sink (steel/ceramic) and of the cabinet fronts and color; remove dishes, soap, and loose clutter",
    "counter": "the countertop slab shape and thickness; the supporting cabinets or legs only if part of the unit; edge profile; material; remove items on the counter",
    "television": "the screen rectangle and aspect; bezel thickness; the stand/feet type or wall mount; the black/glossy panel material; remove any reflected room content on the screen and any media devices around it",
    "dishwasher": "the rectangular appliance body; the front door panel and handle or recess; the control strip and buttons; the toe-kick; integrated vs freestanding; stainless or white finish",
    "refrigerator": "the body proportions; the door split (single/double/French, freezer on top or bottom); handles; a water/ice dispenser if present; the finish and color; the toe grille",
    "oven": "the appliance body; the door with its window; control knobs and panel; the handle; built-in vs freestanding; the finish",
    "microwave": "the box body; the door with window and its handle or release button; the control panel; the finish",
    "washer": "the appliance body; the round door or top lid; the control panel and dispenser drawer; the finish",
    "lamp": "the base, the stem or arm, and the shade shapes; whether it is a floor/table/wall lamp; the material and color of each part",
    "whiteboard": "the flat board rectangle; the frame; the pen tray; wall-mount; keep the board blank and clean",
    "mirror": "the reflective rectangle/oval; the frame profile and material; do not render any reflected room content — keep the glass a plain neutral reflective surface",
    "plant": "the pot shape and material and the plant's overall silhouette and foliage; keep it natural",
}

# What habitually surrounds a category in a real room, named so the generator can be told to drop it.
# Every evidence tile for a meeting table shows chairs, so the generator reads them as part of the
# subject and fuses them in — and because the pipeline reconstructs chairs separately (chair
# clusters), the scene then gets both: eight real chairs placed, six more welded to the tabletop.
# The generic "other furniture" in the removal list does not survive that much visual evidence;
# naming the specific intruder does.
CATEGORY_COMPANIONS = {
    "table": "chairs, stools, benches",
    "desk": "chairs, stools, monitors, desk lamps",
    "counter": "stools, chairs",
    "sink": "stools, chairs",
    "sink storage": "stools, chairs",
    "sofa": "coffee tables, side tables, floor lamps, rugs",
    "bed": "nightstands, benches, rugs, lamps",
    "chair": "tables, desks, and any other chair",
    "stool": "tables, counters, and any other stool",
    "bench": "tables, and any other bench",
    "television": "TV stands, media consoles, soundbars, shelves",
    "nightstand": "beds, lamps",
    "whiteboard": "tables, chairs",
    "mirror": "vanities, sinks, cabinets",
    "lamp": "tables, nightstands, sofas",
    "plant": "tables, shelves, plant stands",
}


def natural_key(path: Path) -> list[object]:
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", path.name)]


def category_from_name(name: str) -> str:
    return re.sub(r"\d+", "", name).replace("_", " ").strip().lower()


def load_scene_objects(scan: str) -> dict[str, dict]:
    with (config.scene_data_dir(scan) / "objects.pkl").open("rb") as f:
        objects = pickle.load(f)
    by_name = {}
    for obj in objects:
        name = obj.get("mesh_id") or obj.get("object_type")
        if name:
            by_name[name] = obj
    return by_name


def oriented_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB").transpose(Image.Transpose.ROTATE_270)


def extract_rank(path: Path) -> int:
    match = re.search(r"_ranking_(\d+)", path.name)
    return int(match.group(1)) if match else 999


def load_camera_json(image_path: Path) -> dict:
    meta_path = image_path.parent / "camera" / image_path.with_suffix(".json").name
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text())
    except Exception:
        return {}


def front_score(meta: dict, object_meta: dict) -> float:
    pose = np.array(meta.get("pose", []), dtype=np.float32)
    obj_pos = np.array(object_meta.get("position", []), dtype=np.float32).reshape(-1)
    if pose.shape != (4, 4) or obj_pos.shape[0] < 3:
        return 0.5
    camera_pos = pose[:3, 3]
    to_camera = camera_pos[[0, 2]] - obj_pos[[0, 2]]
    norm = np.linalg.norm(to_camera)
    if norm < 1e-5:
        return 0.5
    to_camera = to_camera / norm
    rotation_deg = float(object_meta.get("rotation", 0.0))
    theta = math.radians(rotation_deg)
    front = np.array([math.sin(theta), math.cos(theta)], dtype=np.float32)
    dot = float(np.clip(np.dot(front, to_camera), -1.0, 1.0))
    angle = math.degrees(math.acos(dot))
    return float(math.exp(-((angle - 25.0) ** 2) / (2.0 * 38.0 * 38.0)))


def score_crop(image_path: Path, object_meta: dict, max_area: float) -> dict:
    meta = load_camera_json(image_path)
    rank = extract_rank(image_path)
    with Image.open(image_path) as im:
        width, height = im.size
    area = float(width * height)
    area_score = math.sqrt(area / max(max_area, 1.0))
    rank_score = 1.0 / (1.0 + rank)
    aspect = max(width / max(height, 1), height / max(width, 1))
    aspect_score = math.exp(-max(0.0, aspect - 2.4) / 2.0)
    front = front_score(meta, object_meta)
    total = 0.36 * rank_score + 0.30 * area_score + 0.22 * front + 0.12 * aspect_score
    return {
        "image": str(image_path),
        "camera_json": str(image_path.parent / "camera" / image_path.with_suffix(".json").name),
        "rank": rank,
        "width": width,
        "height": height,
        "area_score": round(area_score, 4),
        "rank_score": round(rank_score, 4),
        "front_score": round(front, 4),
        "aspect_score": round(aspect_score, 4),
        "evidence_score": round(total, 4),
    }


def select_evidence_images(object_dir: Path, object_meta: dict, max_images: int) -> list[dict]:
    images = sorted(object_dir.glob("frame_*_ranking_*.jpg"), key=natural_key)
    if not images:
        return []
    areas = []
    for image_path in images:
        with Image.open(image_path) as im:
            areas.append(im.size[0] * im.size[1])
    max_area = float(max(areas) if areas else 1.0)
    scored = [score_crop(path, object_meta, max_area) for path in images]
    scored.sort(key=lambda item: item["evidence_score"], reverse=True)
    return scored[:max_images]


def paste_fit(
    canvas: Image.Image,
    image: Image.Image,
    box: tuple[int, int, int, int],
    bg: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    tile = Image.new("RGB", (w, h), bg)
    im = image.copy()
    # RoomTwin change: a crop smaller than its tile is enlarged to fill the tile (aspect kept), because
    # small prop crops stayed tens of px on the 1024 sheet; larger crops shrink exactly as before.
    scale = min((w - 24) / im.width, (h - 24) / im.height)
    if scale > 1:
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.LANCZOS)
    else:
        im.thumbnail((w - 24, h - 24), Image.Resampling.LANCZOS)
    tile.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    canvas.paste(tile, (x0, y0))


def make_weighted_input_sheet(scored: list[dict], output: Path) -> None:
    """One dominant view plus a small support strip — a product-reference sheet."""
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (1024, 1024), (0, 0, 0))
    if not scored:
        canvas.save(output)
        return
    primary = oriented_image(Path(scored[0]["image"]))
    paste_fit(canvas, primary, (132, 44, 892, 760), (8, 8, 8))
    boxes = [(96, 796, 304, 984), (316, 796, 524, 984), (536, 796, 744, 984), (756, 796, 964, 984)]
    for item, box in zip(scored[1:5], boxes):
        paste_fit(canvas, oriented_image(Path(item["image"])), box, (8, 8, 8))
    canvas.save(output, quality=95)


def first_metadata_value(object_meta: dict, *keys: str) -> object:
    for key in keys:
        if key in object_meta and object_meta[key] is not None:
            return object_meta[key]
    return []


def object_context(object_meta: dict, judged: dict | None = None) -> str:
    """Fixed facts for a reference prompt. RoomTwin change: ``judged`` = closed answers of an
    earlier judge (key -> value, as stored), appended last: an earlier judgement is a
    fixed fact for the later stage. None / empty = the output is unchanged."""
    bbox = first_metadata_value(object_meta, "bbox", "size")
    position = first_metadata_value(object_meta, "position")
    parts = []
    try:
        dims = [float(v) for v in np.asarray(bbox).reshape(-1)[:3]]
        if len(dims) == 3:
            parts.append(
                f"approximate scan dimensions xyz={dims[0]:.2f},{dims[1]:.2f},{dims[2]:.2f} meters"
            )
    except Exception:
        dims = []
    try:
        pos = [float(v) for v in np.asarray(position).reshape(-1)[:3]]
        if len(pos) == 3 and len(dims) == 3 and pos[1] - dims[1] / 2.0 > 0.18:
            parts.append("scan placement suggests this may be wall-mounted or wall-hanging")
    except Exception:
        pass
    answers = [f'{k}="{v}"' for k, v in (judged or {}).items() if v is not None and str(v).strip()]
    if answers:
        parts.append("attributes judged from the scan photos: " + ", ".join(answers))
    return "; ".join(parts)


def stage_inventory(scan: str) -> dict | None:
    """The stage-1 file (<scene>/stages/inventory.json) as the input of this reference pass. None when the run has no stage
    files ($LR_SUPERVISOR unset, or no $LR_SCENE): the prompts are then the category-only ones, byte-equal to before.
    The reference step runs inside the runner's ingest stage, whose boundary (supervise/observe.after_stage) writes the
    file only AFTER the references. So the stage-1 writer (observe.write_stage_files, unchanged) is called here, at the
    stage-1 / stage-2 line, and the file it wrote is read back; the boundary writes the same items again (version kept
    when the items are equal). A writer error is printed and the pass goes on without the inventory, as the boundary does
    (it records the same error as a failed stage interface): never hidden, never a stopped run."""
    from litereality_agent.pipeline import supervise
    if not supervise.on() or not os.environ.get("LR_SCENE", "").strip():
        return None
    from litereality_agent.pipeline.supervise import ledger as L
    from litereality_agent.pipeline.supervise import observe as O
    try:
        root = L.scene_root()
        O.write_stage_files(root, scan, "ingest", os.environ.get("LR_RGBD_SCENE", "").strip() or None)
        inventory = L.read_stage_file(root, "inventory")
    except Exception as exc:  # noqa: BLE001
        print(f"  [inventory] stage-1 file NOT written before the references ({type(exc).__name__}: {exc}): the "
              "reference prompts of this pass carry the category words, not the inventory names", flush=True)
        return None
    kept = sum(it["keep"]["state"] == "kept" for it in inventory["items"])
    print(f"  [inventory] stage-1 file version {inventory['version']} read by the reference step: {kept} kept items "
          f"({L.stage_file_path(root, 'inventory')})", flush=True)
    return inventory


# ── shared part at the seam of split children ─────────────────────────────────
# Cause (a stacked unit drawn with two bands): the scan cut one detected thing into an upper and a lower object;
# the evidence crops of BOTH show the one part at the seam, so both reference images draw it. One closed
# question per pair says whose part it is, and the answer reaches both prompts through the existing carrier
# object_context(judged=...). No category words: the model names the part itself; the pair comes from the
# stage-1 file.
SEAM_DIR = "_seam"
SEAM_OWNERS = ("upper", "lower", "neither", "none", "cannot_tell")   # the closed answer set


def seam_pairs(inventory: dict | None) -> list[tuple[str, str]]:
    """(upper id, lower id) = two kept items the scan made from one of the same detector boxes (the rule of build_prompt's
    divided-box sentence) where one stands on the other: the stage-1 relation kind "on" with the sibling as parent_id. The
    support decision stays layout/graph.py's (read from the file; no second geometric test, no threshold). Side-by-side
    siblings carry no relation in the file today and are not paired."""
    kept = {it["id"]: it for it in (inventory or {}).get("items") or [] if it["keep"]["state"] == "kept"}
    out = []
    for it in kept.values():
        low = kept.get(it["relation"]["parent_id"]) if it["relation"]["kind"] == "on" else None
        if low is not None and set(it["evidence"]["source_boxes"]) & set(low["evidence"]["source_boxes"]):
            out.append((it["id"], low["id"]))
    return sorted(out)


def stack_unit(object_name: str, inventory: dict | None) -> dict | None:
    """{"position": "upper" | "lower", "other": id, "other_position", "other_name"} when `object_name` is one unit of a
    seam pair (seam_pairs: same rule, no second geometric test), else None. Readers: build_prompt (reference prompt) and
    models/object_generation/generate.py _stack_fact."""
    names = {it["id"]: " ".join(str(it["name"]).split()) for it in (inventory or {}).get("items") or []}
    for upper, lower in seam_pairs(inventory):
        if object_name in (upper, lower):
            up = object_name == upper
            other = lower if up else upper
            return {"position": "upper" if up else "lower", "other": other, "other_position": "lower" if up else "upper",
                    "other_name": names.get(other, other)}
    return None


def seam_prompt(upper: str, lower: str, n_upper: int, n_lower: int) -> str:
    """The closed question of one pair. `upper` / `lower` = the two inventory names; nothing else names the things."""
    return (
        f"These {n_upper + n_lower} photos come from one scan of a room. The scan divided one detected thing into two "
        f"objects that are rebuilt separately: A = {upper} (photos 1-{n_upper}) stands directly on B = {lower} (photos "
        f"{n_upper + 1}-{n_upper + n_lower}). The seam is where the bottom of A meets the top of B. Look only at the seam. "
        "Is there ONE physical part exactly at the seam that the photos of A and the photos of B both show (at the bottom "
        "edge in A's photos and at the top edge in B's photos)? If so, which object is it built into: which one would it "
        "stay with if A were lifted off B? Answer with JSON only: "
        '{"shared_part": "<the part in 2-5 plain words, or none>", "owner": "upper" | "lower" | "neither" | "none" | '
        '"cannot_tell", "why": "<one short sentence about what you see>"}. '
        "owner: upper = built into A; lower = built into B; neither = a separate piece that belongs to neither; none = there "
        "is no such shared part; cannot_tell = the photos do not show it clearly. Do not guess."
    )


def seam_judged(upper: str, lower: str, answer: dict) -> tuple[dict, dict]:
    """The closed answer -> (fixed fact of the upper child, of the lower child) for object_context(judged=...). ({}, {}) when
    the answer names no owner (none / cannot_tell / a value outside SEAM_OWNERS / no part named): nothing is guessed."""
    owner = str(answer.get("owner") or "").strip().lower()
    part = re.sub(r"^(the|a|an)\s+", "", " ".join(str(answer.get("shared_part") or "").split()).strip(" .\"'"), flags=re.I)
    if owner not in ("upper", "lower", "neither") or not part or part.lower() == "none":
        return {}, {}
    up_key = f"the {part} at the bottom edge of this object, where it meets the {lower} below it"
    low_key = f"the {part} at the top edge of this object, where it meets the {upper} above it"
    mine = "part of this object: draw it once, here"
    theirs = "part of the other object, not of this one: leave it out"
    if owner == "neither":
        nobody = "a separate piece that belongs to neither object: leave it out"
        return {up_key: nobody}, {low_key: nobody}
    return ({up_key: mine}, {low_key: theirs}) if owner == "upper" else ({up_key: theirs}, {low_key: mine})


def seam_facts(scan: str, inventory: dict | None, targets: list[Path], object_meta: dict, output_root: Path,
               ask_model: bool) -> dict[str, dict]:
    """One closed question per seam pair whose two children are referenced in this pass (seed_edit/ask.ask: provider
    $LR_SEED_ASK_PROVIDER, 2 evidence crops of each child; a finished record is reused, never asked again; with the image
    step off only a finished record is read). -> {object: judged}, written to <output_root>/<scan>/_seam/seam_facts.json
    and READ BACK from that file: the file is the input the prompts get. COST-RELEVANT: one vision call per pair."""
    pairs = seam_pairs(inventory)
    if not pairs:
        return {}
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask as seed_ask
    names = {it["id"]: " ".join(str(it["name"]).split()) for it in inventory["items"]}
    dirs = {d.name: d for d in targets}
    root = Path(output_root) / scan / SEAM_DIR
    rows, judged = [], {}
    for upper, lower in pairs:
        row = {"upper": upper, "lower": lower, "asked": False, "owner": None, "shared_part": None, "why": ""}
        rows.append(row)
        if upper not in dirs or lower not in dirs:
            row["why"] = "one of the two is not referenced in this pass"
            continue
        call_dir = root / f"{upper}__{lower}"
        if not ask_model and not (call_dir / "parsed.json").is_file():
            row["why"] = "image step off and no finished question record: not asked"
            continue
        images, counts = [], []
        for name in (upper, lower):
            scored = select_evidence_images(dirs[name], object_meta.get(name, {}), 2)
            counts.append(len(scored))
            for item in scored:
                m = re.search(r"frame_(\d+)_ranking_", Path(item["image"]).name)
                images.append((oriented_image(Path(item["image"])),
                               {"frame": int(m.group(1)) if m else -1, "object": name, "crop": Path(item["image"]).name}))
        if not all(counts):
            row["why"] = "a child has no evidence crop: not asked"
            continue
        try:
            got = seed_ask.ask(call_dir, images, seam_prompt(names[upper], names[lower], counts[0], counts[1]),
                               role="seam_owner")
        except Exception as exc:  # noqa: BLE001  (a failed question is recorded and leaves the prompts as they were)
            row["why"] = f"question failed: {type(exc).__name__}: {exc}"
            print(f"  [seam] {upper} on {lower}: {row['why']} -> no seam fact in the two prompts", flush=True)
            continue
        ans = got["parsed"] if isinstance(got["parsed"], dict) else {}
        up, low = seam_judged(names[upper], names[lower], ans)
        row.update(asked=True, reused=bool((got.get("meta") or {}).get("reused")), owner=ans.get("owner"),
                   shared_part=ans.get("shared_part"), why=str(ans.get("why") or ""), call=str(call_dir),
                   fact=bool(up))
        if up:
            judged.setdefault(upper, {}).update(up)
            judged.setdefault(lower, {}).update(low)
        print(f"  [seam] {upper} on {lower}: shared part {ans.get('shared_part')!r}, owner {ans.get('owner')!r} -> "
              f"{'one fact in each of the two prompts' if up else 'no fact (prompts unchanged)'}", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "seam_facts.json"
    path.write_text(json.dumps({"pairs": rows, "judged": judged}, indent=1, ensure_ascii=False), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))["judged"]


def build_prompt(object_name: str, category: str, object_meta: dict, evidence_count: int,
                 inventory: dict | None = None, judged: dict | None = None) -> str:
    hints = CATEGORY_HINTS.get(
        category, "object silhouette, proportions, structure, material, and color"
    )
    # `judged` = this object's fact from seam_facts (None = the context of before)
    context = object_context(object_meta, judged)
    context_sentence = f" Scan metadata: {context}." if context else ""
    companions = CATEGORY_COMPANIONS.get(category)
    # `inventory` = the stage-1 file. What the thing is = the kept item's name (stage 1: the answer on
    # the item's detector boxes) INSTEAD of the category words, in the three places that name it (kind / thing below). An
    # object outside the inventory, or an item whose name is only its id's words (= the category), keeps the category words
    # and the prompt is byte-equal to before. The hints and companions stay a lookup by category.
    kept = [it for it in (inventory or {}).get("items") or [] if it["keep"]["state"] == "kept"]
    item = next((it for it in kept if it["id"] == object_name), None)
    kind, thing, others = f"category {category}", category, []
    if item is not None:
        name = " ".join(str(item["name"]).split())
        if name and name.lower() != category:
            kind, thing = f"identified in the scan photos as: {name}", name
        # the name is an answer about the item's detector boxes: other kept items made from one of the same boxes (a
        # divided box) are covered by that name and by the tiles too
        mine = set(item["evidence"]["source_boxes"])
        same = Counter(" ".join(str(it["name"]).split()) for it in kept
                       if it is not item and mine & set(it["evidence"]["source_boxes"]))
        others = [f"{n} x {what}" if n > 1 else what for what, n in sorted(same.items())]
    # The kept name of a stacked unit describes the whole stack (seen: the two halves of a washer tower were
    # each drawn and built as a "stacked ... two glazed doors" machine -> 4 drums). When this item is one
    # unit of a stack (seam_pairs: it stands on, or carries, a sibling made from the same detector box), the
    # thing to render is ONE unit of that stack, named as such in every place that names it.
    unit = stack_unit(object_name, inventory)
    if unit is not None:
        thing = f"single {unit['position']} unit of the {thing}"
        others = [o for o in others if o != unit["other_name"]]
    stack = (f" STACK: the scan divided this thing into units stacked on top of each other that are rebuilt separately: "
             f"this one is the {unit['position']} unit; the {unit['other_position']} unit ({unit['other_name']}) is rebuilt on "
             "its own. The name and the evidence tiles show the whole stack: render only ONE unit, the one inside this "
             "object's box (one of what the stack repeats, e.g. one door, one drum, one set of controls), never the stack."
             if unit is not None else "")
    # Stated twice, at both ends: the removal list in the middle of the prompt loses to three tiles
    # that all show the object ringed by its companions.
    solo = (
        f" RENDER EXACTLY ONE OBJECT — the {thing} alone, nothing else in frame."
        + (f" The evidence almost certainly shows {companions} around it; those are separate objects "
           "that this pipeline captures and rebuilds on their own, so drawing any of them here puts "
           "a duplicate in the scene. Render none of them, not even partially or in shadow." if companions else "")
        + (f" The scan divided the detector box this object comes from into separate items: this one and "
           f"{', '.join(others)}. The name and the evidence tiles may cover those others too; each of them is "
           "rebuilt on its own, so render only the single item the primary view is centred on and none of the "
           "others." if others else "")
        + stack
    )
    return (
        f"The input image is a visual-only evidence sheet for one scanned object: {object_name}, "
        f"{kind}. The large upper tile is the primary view and should define the "
        f"object identity and front-biased orientation. The {max(0, evidence_count - 1)} smaller "
        "bottom tiles are secondary evidence only; use them to verify hidden sides and structural "
        "details, not as separate objects. Some views may be noisy, partially occluded, or contain "
        f"nearby room content.{context_sentence} Create one clean object-only 3D-asset reference "
        f"render of the furniture/object itself.{solo} Use a front-biased three-quarter view, upright and "
        "centered, with the full object visible from top to bottom. Preserve the real object type: "
        "if it is wall-mounted or wall-hanging, keep it wall-mounted/wall-hanging and do not turn it "
        "into a freestanding cabinet; if it is freestanding, keep its base/legs/supports. Preserve "
        "structural facts exactly when visible: number of drawers, doors, shelves, handles, legs, panels, "
        "cushions, and major openings. For this category, preserve: "
        f"{hints}. Remove loose clutter and unrelated items sitting on, inside, beside, or in front of "
        "the furniture, including books, cups, bags, boxes, electronics, decor, papers, room background, "
        "floor, wall, other furniture, labels, text, borders, and the collage layout. Do not remove parts "
        "that are physically attached to the furniture. Do not invent decorative details or extra drawers, "
        "shelves, legs, handles, or objects not supported by the references. "
        "STRUCTURE FIDELITY: reproduce the object's overall construction and the EXACT COUNT of every repeated "
        "element the evidence shows (drawers, doors, shelves, legs, panels, cushions, sink bowls). Do NOT drop, "
        "merge, omit, or simplify a real feature — never turn a panelled, glazed, or multi-drawer piece into a "
        "plain box, and never reduce a 3-leg/4-leg/pedestal base to a different count. Match reality: neither add "
        f"nor remove structure. Use a solid pure black background edge-to-edge. Final check before you render: "
        f"exactly one {thing} fills the frame and no other object appears anywhere in the image."
    )


# Reader of the later fix round's re-make requests (route.QC_OPS["remake_reference"]). TRELLIS reads no text, so
# a generated-mesh shape defect is fixed at its input: the QC phrases go into this prompt and the crops of the
# QC frames lead the evidence sheet; the reference image is generated again from that changed input and TRELLIS
# rebuilds only that asset. The scan photo is the truth, no size or position is given.
def qc_remake_requests() -> dict[str, list[dict]]:
    """{asset or object id: [open remake_reference rows of this run]}; {} when $LR_SUPERVISOR is off or no scene is set."""
    from litereality_agent.pipeline import supervise
    if not supervise.on() or not os.environ.get("LR_SCENE", "").strip():
        return {}
    from litereality_agent.pipeline.supervise import ledger as L
    out: dict[str, list[dict]] = {}
    for r in L.pending_requests(L.scene_root(), "reference"):
        if r["id"].startswith(L.CARRIED_PREFIX) or r.get("op") != "remake_reference":
            continue
        for n in dict.fromkeys((r.get("assets") or []) + (r.get("object_ids") or [])):
            out.setdefault(n, []).append(r)
    return out


def qc_remake_text(rows: list[dict]) -> str:
    lines = [f"- [{r['id']}] {r.get('defect', '')}" for r in rows]
    return ("\n\nPHOTO QC OF THE CURRENT 3D BUILD OF THIS OBJECT: the 3D object generated from the previous reference image was "
            "placed in the room, rendered from the capture camera and compared with the scan photo of the same pose; each "
            "line names a difference a judge saw (factor, frames, the judge's phrase). The scan photos are the truth: draw "
            "the object so that each listed difference is gone, and keep everything that is not listed. No line gives a "
            "size or a position.\n" + "\n".join(lines))


def qc_frame_evidence(obj_dir: Path, object_meta: dict, rows: list[dict], scored: list[dict], max_images: int) -> list[dict]:
    """The crops of the QC frames the rows cite first (when the crop stage has a crop of that frame), then the usual
    evidence order; at most max_images. No crop of a QC frame -> the usual evidence (first max_images of `scored`)."""
    frames = {int(f) for r in rows for f in r.get("frames") or []}
    imgs = sorted(obj_dir.glob("frame_*_ranking_*.jpg"), key=natural_key)
    hit = [p for p in imgs if (m := re.match(r"frame_(\d+)_ranking_", p.name)) and int(m.group(1)) in frames]
    if not hit:
        return scored[:max_images]
    areas = []
    for p in imgs:
        with Image.open(p) as im:
            areas.append(im.size[0] * im.size[1])
    first = sorted((score_crop(p, object_meta, float(max(areas))) for p in hit), key=lambda d: d["evidence_score"],
                   reverse=True)
    have = {d["image"] for d in first}
    return (first + [d for d in scored if d["image"] not in have])[:max_images]


def make_skip_image_generation_reference(source: Path, destination: Path, canvas_size: int = 1024) -> None:
    image = Image.open(source).convert("RGB")
    image.thumbnail((canvas_size, canvas_size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (canvas_size, canvas_size), (0, 0, 0))
    canvas.paste(image, ((canvas_size - image.width) // 2, (canvas_size - image.height) // 2))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def is_target_name(name: str, only: set[str] | None, include_openings: bool, include_chairs: bool) -> bool:
    """The objects this stage references (object_dirs' name filter; also used for the missing-reference rows)."""
    if only and name not in only:
        return False
    if name == "Floor":
        return False
    if name.startswith("Chair") and not include_chairs:
        return False
    if re.match(r"^Wall\d+$", name):
        return False
    # openings (Wall*_Door/Window*, Opening*_Door/Window*) -> handled by opening_references
    if re.search(r"_(Door|Window)_", name) and not include_openings:
        return False
    return True


def object_dirs(
    scan: str, only: set[str] | None, include_openings: bool, include_chairs: bool
) -> list[Path]:
    dirs = []
    scan_dir = config.parsed_images_dir(scan)
    if not scan_dir.exists():
        return dirs
    for child in sorted(scan_dir.iterdir(), key=natural_key):
        if not child.is_dir():
            continue
        if not is_target_name(child.name, only, include_openings, include_chairs):
            continue
        if list(child.glob("frame_*_ranking_*.jpg")):
            dirs.append(child)
    return dirs


def _parts_context(scan: str, raw: Path | None, output_root: Path) -> dict | None:
    """RoomTwin change: None unless LR_PARTS=1; then seed_edit.parts.stage.prepare (scan rule, once per scan)."""
    from litereality_agent.settings import load_settings
    settings = load_settings()
    if not settings.parts:
        return None
    if raw is None:
        raise RuntimeError("LR_PARTS=1 needs the capture path (raw) at the object_references stage")
    from litereality_agent.pipeline.scene_init.ingest.seed_edit.parts import stage as parts_stage
    return parts_stage.prepare(scan, raw, config.scene_data_dir(scan), Path(output_root) / scan / "_parts",
                               e_dir=settings.audit_e)


def _refsel_context(scan: str, raw: Path | None) -> dict | None:
    """RoomTwin change: None unless LR_REFSEL=1; then seed_edit.parts.refsel.prepare (once per scan; LR_REFSEL_GREY=1
    greys touching neighbours by depth only; raw / e_dir are passed but no longer read)."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit.parts import refsel
    if not refsel.enabled():
        refsel.topview_enabled()   # raises on LR_REFSEL_TOPVIEW=1 without LR_REFSEL=1 (no silent no-op)
        return None
    from litereality_agent.settings import load_settings
    return refsel.prepare(scan, raw, config.scene_data_dir(scan), e_dir=load_settings().audit_e)


def generate_for_scan(
    scan: str,
    output_root: Path,
    *,
    skip_image_generation: bool = False,
    force_image_generation: bool = False,
    model: str = config.DEFAULT_IMAGE_MODEL,
    max_images: int = 5,
    only: set[str] | None = None,
    include_openings: bool = False,
    include_chairs: bool = False,
    raw: Path | None = None,
) -> dict:
    output_root = Path(output_root)
    object_meta = load_scene_objects(scan)
    scan_result = {"scan": scan, "objects": []}
    # RoomTwin change (LR_PARTS=1, default off = upstream): the part list decided by the scan rule (+ the
    # per-view question for the parts it leaves open) is appended to the prompt (seed_edit/parts/stage.py).
    parts_ctx = _parts_context(scan, raw, output_root)
    # RoomTwin change (LR_REFSEL=1 [+ LR_REFSEL_TOPVIEW=1], default off = upstream): evidence frames by (box
    # cut, upstream score), optional touching neighbours grey (depth), optional top view
    # (seed_edit/parts/refsel.py).
    refsel_ctx = _refsel_context(scan, raw)
    # RoomTwin change (no silent drop): an object of this stage that ends without a reference is a
    # failure row in the manifest ("failures"), with the owner of the step that lost it and whether the crop stage saw
    # its box in any frame ("visible", from the crop exit rows in the crop stamp; None = no exit recorded).
    crop_rows = crop_objects.crop_exit(scan) or {}
    # the stage-1 file, read once for this pass (None without stage files = prompts as before)
    inventory = stage_inventory(scan)
    # {object: judged} of the seam step, filled once the targets are known (below)
    judged_by: dict[str, dict] = {}
    # this run's stage-4 re-make requests (empty = the pass as before)
    remake = qc_remake_requests()

    def failure(name: str, owner: str, reason: str, **extra) -> dict:
        row = crop_rows.get(name) or {}
        record = {"scan": scan, "object": name, "category": category_from_name(name), "status": "failed",
                  "owner": owner, "reason": reason, "visible": row.get("visible"), "crop_exit": row.get("exit"),
                  **extra}
        print(f"  [FAILED owner={owner}] object {name}: {reason} (box visible in frames: {record['visible']})",
              flush=True)
        return record

    def generate_one(obj_dir: Path) -> dict | None:
        name = obj_dir.name
        category = category_from_name(name)
        meta = object_meta.get(name, {})
        scored = select_evidence_images(obj_dir, meta, max_images)
        if not scored:
            return failure(name, "crop", "no evidence crop in the crop folder")
        qc_rows = remake.get(name) or []
        if qc_rows:
            scored = qc_frame_evidence(obj_dir, meta, qc_rows, select_evidence_images(obj_dir, meta, 10 ** 6), max_images)

        out_dir = output_root / scan / name
        input_sheet = out_dir / config.INPUT_SHEET
        raw = out_dir / config.CLEAN_REFERENCE
        normalized = out_dir / "reference_1024.png"
        prompt_path = out_dir / "prompt.txt"
        meta_path = out_dir / "reference_meta.json"

        if refsel_ctx is None or qc_rows:   # a re-make keeps its QC-frame evidence order
            make_weighted_input_sheet(scored, input_sheet)
        else:   # RoomTwin change (LR_REFSEL=1): its own crops + the same sheet layout (refsel.make_sheet)
            from litereality_agent.pipeline.scene_init.ingest.seed_edit.parts import refsel
            scored = refsel.apply(refsel_ctx, name, meta, out_dir, max_images, input_sheet, select_evidence_images,
                                  oriented_image, paste_fit)
        prompt = build_prompt(name, category, meta, len(scored), inventory, judged_by.get(name))
        if refsel_ctx is not None:   # RoomTwin change (LR_REFSEL=1)
            prompt += refsel.prompt_suffix(refsel_ctx)
        if parts_ctx is not None:   # RoomTwin change (LR_PARTS=1)
            from litereality_agent.pipeline.scene_init.ingest.seed_edit.parts import stage as parts_stage
            prompt = parts_stage.apply(parts_ctx, name, category, prompt, out_dir)
        if qc_rows:   # the QC lines enter the prompt; one record per object (reader contract)
            qc_text = qc_remake_text(qc_rows)
            prompt += qc_text
            from litereality_agent.pipeline.supervise import ledger as L
            L.record_consumed("reference", f"{out_dir} (reference prompt of {name}, ingest/references/object_references.py "
                                           f"qc_remake_requests)", qc_text)
        out_dir.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(prompt, encoding="utf-8")

        status = "skipped_image_generation"
        error = None
        image_meta = None
        if skip_image_generation:
            make_skip_image_generation_reference(input_sheet, normalized)
        else:
            try:
                image_meta = image_model.generate_reference(
                    input_sheet,
                    prompt,
                    raw,
                    model=model,
                    force=force_image_generation,
                    response_dir=out_dir / "_responses",
                )
                image_model.normalize_reference(raw, normalized)
                status = "ok"
            except Exception as exc:  # noqa: BLE001
                # RoomTwin change: the evidence sheet is never handed on as the reference (it went to TRELLIS as
                # one before); no reference_1024.png is left, the object becomes a failure row owner=reference.
                status = "error"
                error = str(exc)
                normalized.unlink(missing_ok=True)

        record = {
            "scan": scan,
            "object": name,
            "category": category,
            "status": status,
            "crop_exit": (crop_rows.get(name) or {}).get("exit"),
            "input2imagegen": str(input_sheet.relative_to(output_root)),
            "raw_reference": str(raw.relative_to(output_root)),
            "reference_1024": str(normalized.relative_to(output_root)),
            "prompt": str(prompt_path.relative_to(output_root)),
            "evidence": scored,
        }
        if error:
            record["error"] = error
        if image_meta:
            record["image_meta"] = image_meta
        meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"  [{status}] object {name}", flush=True)
        if status == "error":
            return failure(name, "reference", f"image model call failed: {error}",
                           reference_meta=str(meta_path.relative_to(output_root)))
        return record

    # One hosted image call per object, ~45s each and fully independent — this loop was serial and
    # was most of the ingest stage's wall time. `map` keeps the manifest order deterministic.
    targets = object_dirs(scan, only, include_openings, include_chairs)
    judged_by.update(seam_facts(scan, inventory, targets, object_meta, output_root, not skip_image_generation))
    with ThreadPoolExecutor(max_workers=image_workers(len(targets))) as pool:
        results = list(pool.map(generate_one, targets))
    scan_result["objects"] = [r for r in results if r is not None and r.get("status") != "failed"]
    failures = [r for r in results if r is not None and r.get("status") == "failed"]
    have = {d.name for d in targets}
    for name in sorted(object_meta, key=lambda n: natural_key(Path(n))):
        if name not in have and is_target_name(name, only, include_openings, include_chairs):
            failures.append(failure(name, "crop", "no crop folder from the crop stage"))
    scan_result["failures"] = failures
    manifest = output_root / scan / "object_references.json"
    if only and manifest.is_file():   # a pass over some objects keeps the other objects' rows
        old = json.loads(manifest.read_text(encoding="utf-8"))
        mine = {r.get("object") for r in scan_result["objects"] + failures}
        scan_result["objects"] = [r for r in old.get("objects") or [] if r.get("object") not in mine] + scan_result["objects"]
        scan_result["failures"] = [r for r in old.get("failures") or [] if r.get("object") not in mine] + failures

    (output_root / scan).mkdir(parents=True, exist_ok=True)
    (output_root / scan / "object_references.json").write_text(
        json.dumps(scan_result, indent=2), encoding="utf-8"
    )
    return scan_result
