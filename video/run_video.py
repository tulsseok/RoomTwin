#!/usr/bin/env python3
"""run_video.py - ONE program: phone video -> frames -> poses -> depth -> scan -> Grounded-SAM -> stage 1 -> pack -> judge frames
-> harness run dir -> videos. Every step calls the script of that step; this file only chains them, checks, logs.

usage: python3 run_video.py <work dir> [--video <MOV>] [--scene <Name>] [--from STEP] [--to STEP] [--only STEP] [--paid]
                            [--set key=value ...] [--plan] [--list]
       python3 run_video.py --check
  tools and paths: config.env at the repo root (copy of config.example.env; ROOMTWIN_CONFIG=<file> = another one; exported variables win).
  --check: list every configured tool as found / missing with the steps that need it (0 work).
  first call needs --video and --scene (stored in <work>/run_video.json; later calls read it; --set changes stored keys).
  resume: a step whose outputs exist is skipped ("skip"); one log per step: <work>/logs/<NN>_<step>.log.
  --plan: print every command instead of running it (0 work).  --paid: allow the PAID stage-1 run (otherwise stop after its DRY part).
  exit 0 = done; 10 = stopped before a PAID step; other = failure (message + log path).
Steps (0 model calls unless PAID):
  decode   ffmpeg every frame (no autorotate) + video_meta.json (fps, size, rotation, MOV focal tag)
  select   select_frames.py: blur / duplicate filter + KEYFRAMES (default 500) -> select.json, colmap/images, colmap/keyframes.txt
  focal    focal_pro2.py: Depth Pro 2 FOV-head median over 8 keyframes -> focal.json (fixed COLMAP camera); --set focal=<px> overrides
  features run_colmap.sh NO_MAPPER=1 (features + sequential matches of every kept frame)
  map      run_colmap_keyframes.sh (FIX_F, NB 15) -> coverage.py; < 90 % of keyframes in one model -> densify_keyframes.py + map again;
           still split -> continue with the best model, coverage.json + COVERAGE_WARNING.txt + a loud warning (no bridging here)
  depth    infer_pro2_video.py on the keyframes (--skip-existing)
  scan     build_scan.py (scan folder + frames manifest <scene>__frames/frames_ALL.json; joins the other COLMAP sub-models by bridge_models.py)
  cloud    stage1/run/pro2_cloud.py (G-SAM scene cloud from the Depth Pro 2 depth)
  gsam     setup_gsam.sh (Grounded-SAM source, idempotent) + stage1/run/build_gsam_all_pro2.sh BOXES=none
  stage1   run dir + settings (settings_stage1_template.env) + launch.sh (launch_stage1_template.sh); DRY=1 (0 calls) prints
           the PAID call count; only with --paid: S1_RESUME=1 bash launch.sh (PAID: c5b + step g <= T3_PREP_CAP)
  pack     make_pack.py (adds frame_refs on a COPY of the stage-1 output when the list has none) -> pack/
  judge    visual_judge.choose_frames walk 10 x +-2 -> judge_frames/frames.json (HARNESS_JUDGE_FRAMES_FROM)
  harness  run dir + settings (settings_template.env) + launch.sh (launch_harness_template.sh);
           never launched here (PAID): the exact command is printed
  visuals  (a) point orbit, (b) seed orbit, (c) final room orbit, a|b|c, photo | MuJoCo | Blender walkthrough, per-object sheets
"""
import datetime as dt, json, os, re, shlex, shutil, subprocess, sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
REPO = PKG.parent
CONFIG = Path(os.environ.get("ROOMTWIN_CONFIG") or REPO / "config.env").expanduser().resolve()
STEPS = ["decode", "select", "focal", "features", "map", "depth", "scan", "cloud", "gsam", "stage1", "pack", "judge", "harness", "visuals"]
DEFAULTS = {   # every run value of the chain (--set key=value); a work dir's own values are stored in <work>/run_video.json. Tools: config.env
    "keyframes": 500, "focal": "", "focal_n": 8, "gpu": "", "depth_window": 32, "depth_overlap": 8, "colmap_threads": 8, "nb": 15, "min_share": 0.9,
    "mem_colmap": 16, "mem_map": 12, "mem_pro2": 20, "mem_scan": 16, "mem_gsam": "32G", "mem_pack": 16, "mem_blender": 16,
    "s1_run": "", "s1_settings": "", "harness_run": "", "harness_settings": "", "harness_label": "harness", "harness_launch_template": str(PKG / "launch_harness_template.sh"),
    "harness_set": {}, "judge_anchors": 10, "judge_offset": 2, "room_xml": "", "room_qpos": "",
}
# the tools of config.env: key -> (what it is, steps that need it, python packages it must have)
PYTHONS = {
    "ROOMTWIN_PY": ("main pipeline python", "every step", "numpy scipy cv2 open3d PIL matplotlib networkx pydantic_settings dotenv rich tqdm"),
    "ROOMTWIN_DEPTH_PY": ("Depth Pro 2 python", "focal depth", "torch numpy PIL depth_pro_2"),
    "ROOMTWIN_GSAM_PY": ("Grounded-SAM python", "gsam harness(props)", "torch torchvision transformers supervision timm pycocotools numpy cv2 PIL"),
    "ROOMTWIN_BOXES_PY": ("CuTR / MaskClustering python", "gsam stage1", "torch torchvision pytorch3d open3d cv2 scipy sklearn networkx timm"),
    "ROOMTWIN_MUJOCO_PY": ("MuJoCo python", "harness visuals", "mujoco numpy scipy trimesh PIL skimage coacd tetgen fast_simplification networkx rtree"),
}
PATHS = {
    "GROUNDED_SAM_ROOT": ("Grounded-Segment-Anything clone (setup_gsam.sh makes it)", "gsam harness(props)"),
    "GROUNDED_SAM_CKPT": ("SAM ViT-H checkpoint", "gsam harness(props)"),
    "GROUNDING_DINO_CKPT": ("GroundingDINO checkpoint", "gsam"),
    "MC_DIR": ("MaskClustering clone", "gsam"),
    "CUBIFY_ROOT": ("ml-cubifyanything clone", "stage1"),
    "CUTR_CKPT": ("CuTR RGB-D checkpoint", "stage1"),
}
MESH_KEYS = ("LITEREALITY_TRELLIS_PYTHON", "TRELLIS_ROOT", "LITEREALITY_WEIGHTS")   # all three set = generated meshes on
GPU_GB = {"depth": 27, "gsam": 9}     # peak GPU memory seen in our tests (GiB)
PLAN = False


class Stop(Exception):
    def __init__(self, code, msg):
        super().__init__(msg); self.code = code


def say(*a):
    print("[run_video]", *a, flush=True)


def load_config():
    """Export the keys of config.env to this process and every child; a variable that is already set wins, an empty value counts as not set."""
    if CONFIG.is_file():
        for n, l in enumerate(CONFIG.read_text().splitlines(), 1):
            try:
                t = shlex.split(l, comments=True)
            except ValueError as e:
                raise SystemExit(f"{CONFIG} line {n}: {e}")
            if not t:
                continue
            m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)", t[0])
            if not m or len(t) > 1:
                raise SystemExit(f"{CONFIG} line {n}: not a KEY=value line (quote a value that has spaces): {l.strip()[:80]}")
            v = os.path.expandvars(os.path.expanduser(m[2]))
            if v and not os.environ.get(m[1]):
                os.environ[m[1]] = v
    os.environ["ROOMTWIN_CONFIG"] = str(CONFIG)
    os.environ.setdefault("ROOMTWIN_PY", sys.executable)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def runs_root():
    return Path(os.environ.get("ROOMTWIN_RUNS") or REPO / "runs").expanduser().resolve()


def tool(key, must_exist=True):
    """The configured path of one tool; a missing key or file stops the step with the name of the key."""
    v = os.environ.get(key, "").strip()
    if key == "BLENDER_BIN":
        v = shutil.which(v or "blender") or ("" if not v else v)
    if PLAN:
        return v or f"<{key}>"
    what = "Blender 5.x" if key == "BLENDER_BIN" else (PYTHONS.get(key) or PATHS.get(key) or ("",))[0]
    where = f"set it in {CONFIG} (template: config.example.env; python3 video/run_video.py --check lists every tool)"
    if not v:
        raise Stop(2, f"{key} is not set ({what}): {where}")
    if must_exist and not Path(v).exists():
        raise Stop(2, f"{key}={v} does not exist ({what}): {where}")
    return v


def on_path(*progs):
    miss = [p for p in progs if not shutil.which(p)]
    if miss and not PLAN:
        raise Stop(2, f"program not found on PATH: {', '.join(miss)}")


def mesh_on():
    """Generated meshes (and the small props built from them) are on when TRELLIS is set up in config.env."""
    have = [k for k in MESH_KEYS if os.environ.get(k)]
    if have and len(have) < len(MESH_KEYS):
        raise Stop(2, f"meshes are half set up in {CONFIG}: missing {', '.join(k for k in MESH_KEYS if k not in have)} (or unset {', '.join(have)})")
    return bool(have)


_SCOPE = None


def scope_ok():
    global _SCOPE
    if _SCOPE is None:
        try:
            _SCOPE = subprocess.run(["systemd-run", "--user", "--scope", "-q", "true"], stdin=subprocess.DEVNULL, capture_output=True, timeout=20).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _SCOPE = False
        if not _SCOPE:
            say("WARNING: systemd-run --user does not work here: the steps run without a memory limit")
    return _SCOPE


def ram_gb():
    try:
        return next(int(l.split()[1]) / 1048576 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return None


def gpu_free_gb(gpu):
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)], capture_output=True, text=True, timeout=20)
        return float(r.stdout.split()[0]) / 1024 if r.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def disk_gb(p):
    p = Path(p)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def scope(mem, cmd, gpu=None):
    cmd = [str(c) for c in cmd]
    if not PLAN and ram_gb() is not None and ram_gb() < mem:
        say(f"WARNING: {ram_gb():.0f} GB RAM available, this step may use up to {mem} GB")
    if not scope_ok():
        return (["env", f"CUDA_VISIBLE_DEVICES={gpu}"] if gpu is not None else []) + cmd
    pre = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem}G", "-p", "MemorySwapMax=0"]
    if gpu is not None:
        pre += ["-E", f"CUDA_VISIBLE_DEVICES={gpu}"]
    return pre + ["--"] + cmd


def run(cmd, log, env=None, cwd=None, tee=False):
    cmd = [str(c) for c in cmd]
    line = " ".join(cmd)
    if PLAN:
        print("   PLAN:", (" ".join(f"{k}={v}" for k, v in (env or {}).items()) + " " if env else "") + line); return ""
    e = dict(os.environ); e.update({k: str(v) for k, v in (env or {}).items()})
    with open(log, "a") as f:
        f.write(f"\n# {dt.datetime.now():%F %T} {line}\n"); f.flush()
        p = subprocess.run(cmd, env=e, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        f.write(p.stdout)
    if tee:
        sys.stdout.write(p.stdout)
    if p.returncode != 0:
        raise Stop(p.returncode or 1, f"command failed rc {p.returncode}: {line}\n   log: {log}\n   tail:\n" + "\n".join(p.stdout.splitlines()[-15:]))
    return p.stdout


def read_env(path):
    out = {}
    for l in Path(path).read_text().splitlines():
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", l)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"')
    return out


def fill(text, d):
    for k, v in d.items():
        text = text.replace(f"@@{k}@@", str(v))
    left = sorted(set(re.findall(r"@@[A-Z0-9_]+@@", text)))
    if left:
        raise Stop(2, f"template placeholders left unfilled: {left}")
    return text


def write_new(path, text, mode=None):
    path = Path(path)
    if path.exists():
        if path.read_text() != text:
            raise Stop(2, f"{path} exists with other content (never overwritten)")
        return
    if PLAN:
        print(f"   PLAN: write {path} ({len(text)} bytes)"); return
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
    if mode:
        path.chmod(mode)


def ceil_lights(xml):
    """ROOM_LIGHTS of blend_walk.py = the scene's own MJCF ceiling lights (name light/ceil*), 'x,y,z;...'."""
    import xml.etree.ElementTree as ET
    pos = [",".join(l.get("pos").split()) for l in ET.parse(xml).iter("light") if (l.get("name") or "").startswith("light/ceil")]
    return ";".join(pos)


def mov_camera_tags(path):
    """Apple QuickTime 'mdta' camera tags of the video track (ffprobe does not show them): lens model + 35 mm-equivalent focal.
    Only these two keys are returned (the file also holds location tags; never copied)."""
    import mmap, struct
    want = ("com.apple.quicktime.camera.lens_model", "com.apple.quicktime.camera.focal_length.35mm_equivalent")
    out = {}
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as d:
        s = 0
        while True:
            k = d.find(b"keys", s)
            if k < 4:
                break
            s = k + 4
            try:
                end = k - 4 + struct.unpack(">I", d[k - 4:k])[0]
                n = struct.unpack(">I", d[k + 8:k + 12])[0]; p = k + 12; names = []
                for _ in range(n):
                    ks = struct.unpack(">I", d[p:p + 4])[0]; names.append(d[p + 8:p + ks].decode("utf-8", "replace")); p += ks
                if d[end + 4:end + 8] != b"ilst":
                    continue
                q, stop = end + 8, end + struct.unpack(">I", d[end:end + 4])[0]
                while q < stop:
                    sz, idx = struct.unpack(">II", d[q:q + 8]); ds = struct.unpack(">I", d[q + 8:q + 12])[0]
                    typ = struct.unpack(">I", d[q + 16:q + 20])[0]; v = d[q + 24:q + 8 + ds]
                    if 1 <= idx <= len(names) and names[idx - 1] in want and typ == 1:
                        out[names[idx - 1]] = v.decode("utf-8", "replace")
                    q += sz
            except (struct.error, ValueError):
                continue
    return out


class Chain:
    def __init__(self, W, cfg, paid):
        self.W, self.c, self.paid = W, cfg, paid
        self.S = cfg["scene"]; self.gpu = os.environ["ROOMTWIN_GPU"]; self.name = f"{W.name}_{self.S}".lower()
        self.scan = W / "scan" / f"{self.S}__ALL"
        self.s1scan = W / "scan" / f"{self.S}__A"   # frame set with a usable pose (build_scan.py: pose_unreliable runs left out) = pack cameras.json + judge frames
        # stage 1 (cloud, G-SAM, chain, step g) reads __ALL: it needs one frame set with contiguous ids for all of them; the frames with an
        # unreliable pose are left out on the harness side only

    def log(self, step):
        (self.W / "logs").mkdir(parents=True, exist_ok=True)
        return self.W / "logs" / f"{STEPS.index(step) + 1:02d}_{step}.log"

    # ---------------- decode ----------------
    def done_decode(self):
        m = self.W / "video_meta.json"
        if not m.is_file():
            return False
        return len(list((self.W / "frames_all").glob("f_*.jpg"))) == json.loads(m.read_text())["n_decoded"]

    def probe_meta(self):
        """ffprobe facts of the input video (no decode). Used by decode and, when <work>/video_meta.json is missing
        (decode outputs reused from an older ingest), by every later reader via meta()."""
        mov = self.c["video"]
        on_path("ffmpeg", "ffprobe")
        if not Path(mov).is_file():
            raise Stop(2, f"run_video.json 'video' = {mov} is not a video file: set it with --set video=<the .MOV>")
        pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", mov],
                                       capture_output=True, text=True, check=True).stdout)
        v = [s for s in pr["streams"] if s["codec_type"] == "video"][0]
        rot = next((int(d["rotation"]) for d in v.get("side_data_list", []) if "rotation" in d), 0)
        num, den = map(float, v["avg_frame_rate"].split("/"))
        tags = dict(pr.get("format", {}).get("tags", {}), **mov_camera_tags(mov))
        f35 = tags.get("com.apple.quicktime.camera.focal_length.35mm_equivalent")
        meta = {"video": str(Path(mov).resolve()), "width": int(v["width"]), "height": int(v["height"]), "fps": num / den,
                "nb_frames": int(v.get("nb_frames", 0)), "rotation": rot, "focal_35mm_eq_tag": f35, "lens_model_tag": tags.get("com.apple.quicktime.camera.lens_model"),
                "focal_tag_px_4x3_rule": round(float(f35) / 43.27 * 1.25 * int(v["width"]), 1) if f35 else None,
                "note": "frames stay sensor-landscape (-noautorotate); upright = rotate clockwise (rotation -90, as every package step assumes)"}
        return meta

    def meta(self):
        m = self.W / "video_meta.json"
        if m.is_file():
            return json.loads(m.read_text())
        meta = self.probe_meta()
        meta["n_decoded"] = len(list((self.W / "frames_all").glob("f_*.jpg")))
        meta["note_written_by"] = "meta(): video_meta.json was missing, written from ffprobe (decode step not run in this work dir)"
        write_new(m, json.dumps(meta, indent=1))
        say(f"video_meta.json was missing: written from ffprobe of {meta['video']}")
        return meta

    def decode(self, L):
        mov = self.c["video"]
        meta = self.probe_meta()
        rot = meta["rotation"]
        if rot not in (-90, 270):
            raise Stop(2, f"video rotation {rot}: the package steps (infer_pro2_video.py, focal_pro2.py: rotate clockwise to upright) are made "
                          "and tested for portrait phone video (rotation -90) only")
        fd = self.W / "frames_all"
        have = len(list(fd.glob("f_*.jpg")))
        if have and have == meta["nb_frames"]:
            say(f"decode: {have} frames already in {fd} (= nb_frames), not decoded again")
        else:
            if have:
                raise Stop(2, f"{fd} holds {have} frames != nb_frames {meta['nb_frames']} (partial decode?): move it aside")
            fd.mkdir(parents=True, exist_ok=True)
            run(["ffmpeg", "-v", "error", "-noautorotate", "-i", mov, "-map", "0:v:0", "-vsync", "0", "-q:v", "2", "-start_number", "0",
                 fd / "f_%05d.jpg"], L)
        meta["n_decoded"] = len(list(fd.glob("f_*.jpg"))) if not PLAN else meta["nb_frames"]
        write_new(self.W / "video_meta.json", json.dumps(meta, indent=1))

    # ---------------- select ----------------
    def done_select(self):
        return (self.W / "select.json").is_file() and (self.W / "colmap/keyframes.txt").is_file()

    def select(self, L):
        sj = self.W / "select.json"
        if not sj.is_file():
            run(scope(12, [tool("ROOMTWIN_PY"), "-IB", PKG / "select_frames.py", self.W / "frames_all", sj, "--keyframes", self.c["keyframes"]]), L, tee=True)
        if PLAN:
            return
        sel = json.loads(sj.read_text())
        if not sel.get("keyframes"):
            raise Stop(2, f"{sj} has no keyframes (made with --keyframes 0?)")
        im = self.W / "colmap/images"; im.mkdir(parents=True, exist_ok=True)
        for i in sel["kept"]:
            p = im / f"f_{i:05d}.jpg"
            if not p.exists():
                p.symlink_to((self.W / "frames_all" / p.name).resolve())
        write_new(self.W / "colmap/keyframes.txt", "".join(f"f_{i:05d}.jpg\n" for i in sel["keyframes"]))
        say(f"select: kept {sel['n_kept']} of {sel['n_frames']}, keyframes {sel['n_keyframes']}")

    # ---------------- focal ----------------
    def torch_home(self):
        h = os.environ.get("ROOMTWIN_DEPTH_TORCH_HOME")
        return {"TORCH_HOME": h} if h else {}

    def done_focal(self):
        return (self.W / "focal.json").is_file()

    def focal(self, L):
        fj = self.W / "focal.json"
        meta = json.loads((self.W / "video_meta.json").read_text()) if (self.W / "video_meta.json").is_file() else {}
        if self.c["focal"]:
            if PLAN:
                print(f"   PLAN: write {fj} (focal from --set focal)"); return
            f = float(self.c["focal"]); w, h = meta["width"], meta["height"]
            write_new(fj, json.dumps({"f_px": f, "fix_f": f"{f:.1f},{w / 2:.1f},{h / 2:.1f},0", "source": "override (--set focal=...)"}, indent=1))
        else:
            run(scope(self.c["mem_pro2"], [tool("ROOMTWIN_DEPTH_PY"), "-IB", PKG / "focal_pro2.py", self.W / "frames_all", self.W / "select.json", fj,
                                         "--n", self.c["focal_n"]], gpu=self.gpu), L, env=self.torch_home(), tee=True)
        if PLAN:
            return
        f = json.loads(fj.read_text())["f_px"]; t = meta.get("focal_tag_px_4x3_rule")
        say(f"focal: f = {f} px (fixed COLMAP camera)" + (f"; MOV tag on the 4:3 still diagonal = {t} px ({(f - t) / t:+.1%})" if t else ""))
        if t and abs(f - t) / t > 0.15:
            say(f"WARNING: focal differs > 15 % from the MOV tag rule ({t} px): check the video (zoom lens? crop?) or --set focal=<px>")

    # ---------------- features ----------------
    def done_features(self):
        return (self.W / "colmap/features.done").is_file()

    def features(self, L):
        fx = json.loads((self.W / "focal.json").read_text())["fix_f"] if not PLAN else "<focal.json fix_f>"
        on_path("colmap")
        run(scope(self.c["mem_colmap"], ["bash", PKG / "run_colmap.sh", self.W / "colmap"]), L, env={"PRIOR": fx, "NO_MAPPER": "1"})
        write_new(self.W / "colmap/features.done", f"{dt.datetime.now():%F %T} run_colmap.sh NO_MAPPER=1 PRIOR={fx}\n")

    # ---------------- map ----------------
    def done_map(self):
        return (self.W / "map.json").is_file()

    def _mapper(self, L, name, klist, fx, db_src=None):
        C = self.W / "colmap"
        if (C / f"{name}.done").is_file():
            say(f"map: {name} exists (kept)"); return
        env = {"FIX_F": fx}
        if db_src:
            env["DB_SRC"] = str(db_src)
        run(scope(self.c["mem_map"], ["bash", PKG / "run_colmap_keyframes.sh", C, klist, name, self.c["colmap_threads"], self.c["nb"]]), L, env=env)
        write_new(C / f"{name}.done", f"{dt.datetime.now():%F %T} FIX_F={fx} DB_SRC={db_src or ''} list={klist}\n")

    def _cover(self, L, name, out):
        C = self.W / "colmap"
        txt = []
        for m in sorted((C / name).iterdir(), key=lambda p: p.name) if not PLAN else []:
            if not (m / "cameras.bin").is_file() and not (m / "cameras.txt").is_file():
                continue
            t = C / f"{name}_txt" / m.name
            if not (t / "images.txt").is_file():
                t.mkdir(parents=True, exist_ok=True)
                run(["colmap", "model_converter", "--input_path", m, "--output_path", t, "--output_type", "TXT"], L)
            txt.append(t)
        fps = self.meta()["fps"] if not PLAN else 30
        if not (self.W / out).is_file():
            run([tool("ROOMTWIN_PY"), "-IB", PKG / "coverage.py", self.W / "select.json", "keyframes", fps, self.W / out] + txt
                + ["--min-share", self.c["min_share"]], L, tee=True)
        return json.loads((self.W / out).read_text()) if not PLAN else {"ok": False, "best": "<best>", "best_share": 0}

    def map(self, L):
        C = self.W / "colmap"
        fx = json.loads((self.W / "focal.json").read_text())["fix_f"] if not PLAN else "<fix_f>"
        self._mapper(L, "sparse_k", C / "keyframes.txt", fx)
        cov = self._cover(L, "sparse_k", "coverage_k.json"); fin = ("sparse_k", cov)
        if not cov["ok"]:
            say(f"map: best model holds {cov['best_share']:.0%} of the keyframes < {self.c['min_share']:.0%} -> densify + map again")
            if not (C / "keyframes_dense.txt").is_file():
                run([tool("ROOMTWIN_PY"), "-IB", PKG / "densify_keyframes.py", self.W / "select.json", Path(cov["best"]) / "images.txt",
                     C / "keyframes_dense.txt"], L, tee=True)
            self._mapper(L, "sparse_kd", C / "keyframes_dense.txt", fx, db_src=C / "db_sparse_k.db")
            cov2 = self._cover(L, "sparse_kd", "coverage_kd.json")
            if cov2["best_share"] >= cov["best_share"]:
                fin = ("sparse_kd", cov2)
        name, cov = fin
        if PLAN:
            return
        shutil.copyfile(self.W / ("coverage_k.json" if name == "sparse_k" else "coverage_kd.json"), self.W / "coverage.json")
        if not cov["ok"]:
            lines = [f"WARNING ({dt.datetime.now():%F %T}): best COLMAP model {cov['best']} holds {cov['best_share']:.0%} of the keyframes "
                     f"(< {cov['min_share']:.0%}). Parts of the VIDEO not in that model (build_scan.py joins the other models by the bridge "
                     "(bridge_models.py); read scan_report/scan_report.json 'join' and 'video_seconds'):"]
            lines += [f"  video frames {x['video_frames'][0]}-{x['video_frames'][1]} = {x['seconds'][0]:.1f}-{x['seconds'][1]:.1f} s "
                      f"({x['duration_s']:.1f} s, {x['list_frames']} keyframes), other model: {x['held_by_other_model'] or 'none'}"
                      for x in cov["lost_runs"]]
            write_new(self.W / "COVERAGE_WARNING.txt", "\n".join(lines) + "\n")
            bar = "!" * 100
            print(f"{bar}\n" + "\n".join(lines) + f"\n{bar}", flush=True)
        write_new(self.W / "map.json", json.dumps({"final": name, "order": cov["order"], "ok": cov["ok"], "best_share": cov["best_share"],
                                                  "coverage": str(self.W / "coverage.json")}, indent=1))

    # ---------------- depth ----------------
    def done_depth(self):
        r = self.W / "pro2_raw"
        if not (r / "meta.json").is_file() or not (self.W / "select.json").is_file():
            return False
        return all((r / f"inv_{i:05d}.npy").is_file() for i in json.loads((self.W / "select.json").read_text())["keyframes"])

    def depth(self, L):
        run(scope(self.c["mem_pro2"], [tool("ROOMTWIN_DEPTH_PY"), "-IB", PKG / "infer_pro2_video.py", self.W / "frames_all", self.W / "select.json",
                                     self.W / "pro2_raw", self.c["depth_window"], self.c["depth_overlap"], "--list", "keyframes", "--skip-existing"], gpu=self.gpu), L,
            env=self.torch_home())

    # ---------------- scan ----------------
    def done_scan(self):
        return (self.scan / "metadata.json").is_file() and (self.W / "scan" / f"{self.S}__frames" / "frames_ALL.json").is_file() and \
            (self.W / "scan" / f"{self.S}__frames" / "frames_A.json").is_file()

    def scan_step(self, L):
        order = json.loads((self.W / "map.json").read_text())["order"] if (self.W / "map.json").is_file() else ["<models best first>"]
        run(scope(self.c["mem_scan"], [tool("ROOMTWIN_PY"), "-IB", PKG / "build_scan.py", self.W / "frames_all", self.W / "pro2_raw", self.scan,
                                     self.W / "scan_report", self.W / "select.json", "keyframes"] + order), L)
        if not PLAN:
            fps = self.meta()["fps"]
            run([tool("ROOMTWIN_PY"), "-IB", PKG / "coverage.py", "--scan-report", self.W / "scan_report/scan_report.json", self.W / "select.json",
                 "keyframes", fps, self.scan / "video_frames.json"], L, tee=True)
            r = json.loads((self.W / "scan_report/scan_report.json").read_text())
            say(f"scan: {r['n_scan_frames']} frames; joined {[(j['model'], j['joined']) for j in r['join']['joins']]}; left out: "
                f"{len(r['dropped_unjoined_model_frames'])} frames of unjoined models + {len(r['not_registered_in_any_model'])} keyframes "
                f"registered nowhere; video out: {[o['seconds'] for o in r['video_seconds']['out']]}")

    # ---------------- cloud ----------------
    def done_cloud(self):
        return (self.W / "gsam_cloud_pro2.pcd").is_file()

    def cloud(self, L):
        run(scope(16, [tool("ROOMTWIN_PY"), "-IB", REPO / "stage1/run/pro2_cloud.py", self.scan, self.W / "gsam_cloud_pro2.pcd"]), L)

    # ---------------- gsam ----------------
    def done_gsam(self):
        return (self.W / "gsam" / self.S / "gsam" / "atoms.npz").is_file()

    def gsam(self, L):
        for k in ("ROOMTWIN_PY", "ROOMTWIN_GSAM_PY", "ROOMTWIN_BOXES_PY", "MC_DIR", "GROUNDED_SAM_CKPT", "GROUNDING_DINO_CKPT"):
            tool(k)
        run(["bash", PKG / "setup_gsam.sh", tool("GROUNDED_SAM_ROOT", must_exist=False)], L, tee=True)   # clones and builds it when absent
        if not PLAN:
            (self.W / "gsam").mkdir(exist_ok=True)
        run(["bash", REPO / "stage1/run/build_gsam_all_pro2.sh", self.scan, self.W / "gsam_cloud_pro2.pcd", self.W / "gsam" / self.S], L,
            env={"BOXES": "none", "MEM": self.c["mem_gsam"]})
        if not PLAN and not self.done_gsam():   # a step killed by its memory limit can still end with exit 0
            raise Stop(3, f"gsam: no {self.W / 'gsam' / self.S / 'gsam' / 'atoms.npz'} after build_gsam_all_pro2.sh (a step died; see journalctl --user for oom-kill); raise --set mem_gsam=")

    # ---------------- stage 1 ----------------
    def _s1_paths(self):
        run_dir = Path(self.c["s1_run"] or runs_root() / f"{self.name}_stage1").resolve()
        return run_dir, Path(self.c["s1_settings"] or run_dir / "settings.env").resolve()

    def done_stage1(self):
        run_dir, st = self._s1_paths()
        if not st.is_file():
            return False
        e = read_env(st)
        rl = run_dir / "s1/_logs/chain/run.log"
        return (Path(e.get("IN", "/nonexistent")) / "inventory_list.json").is_file() and rl.is_file() and \
            any(l.startswith("END run rc=0") and "DRY" not in l for l in rl.read_text().splitlines()[-3:])

    def stage1(self, L):
        run_dir, st = self._s1_paths()
        vals = {"SCENE": self.S, "WORK": self.W, "S1_RUN": run_dir, "PY": tool("ROOMTWIN_PY"), "BOXES_PY": tool("ROOMTWIN_BOXES_PY"),
                "GPU": self.gpu, "CODEX_HOME": os.environ.get("ROOMTWIN_CODEX_HOME", "")}
        tool("CUBIFY_ROOT"); tool("CUTR_CKPT")
        if not st.is_file():
            txt = fill((PKG / "settings_stage1_template.env").read_text(), vals)
            txt = f"# {st.name} - made by video/run_video.py stage1 ({dt.datetime.now():%F %T}) from settings_stage1_template.env\n" + txt
            write_new(st, txt)
        write_new(run_dir / "settings.env", st.read_text() if st.is_file() else "")
        write_new(run_dir / "launch.sh", fill((PKG / "launch_stage1_template.sh").read_text(), {"RUN": run_dir, "SET": st, "SCENE": self.S, "REPO": REPO, "CONFIG": CONFIG}), 0o755)
        dry = run_dir / "launch_dry.stdout"
        if not (dry.is_file() and "DRY END" in dry.read_text()):
            say(f"stage1: DRY=1 (0 calls) in {run_dir}; log {dry}")
            if PLAN:
                print(f"   PLAN: cd {run_dir} && DRY=1 bash launch.sh > launch_dry.stdout 2>&1")
            else:
                again = {"S1_RESUME": "1"} if (run_dir / "s1/_logs/chain").is_dir() else {}   # an earlier try stopped: keep its finished steps
                with open(dry, "a") as f:
                    rc = subprocess.run(["bash", "launch.sh"], cwd=run_dir, env=dict(os.environ, DRY="1", **again), stdout=f, stderr=subprocess.STDOUT).returncode
                if rc != 0 or "DRY END" not in dry.read_text():
                    raise Stop(rc or 1, f"stage-1 DRY failed: {dry}\n   " + "\n   ".join(dry.read_text().splitlines()[-4:]) + "\n   Fix the cause and run the same command again.")
        if not PLAN:
            nxt = [l for l in dry.read_text().splitlines() if "NEXT = first paid call" in l]
            cap = read_env(st).get("T3_PREP_CAP", "?")
            say("stage1 PAID part: " + (nxt[-1].strip() if nxt else "(count line not found)") +
                f"; step g <= T3_PREP_CAP={cap} Codex calls (agree2 can ask twice)")
        cmd = f"cd {run_dir} && S1_RESUME=1 bash launch.sh >> launch.stdout 2>&1"
        if not self.paid:
            raise Stop(10, f"STOP before the PAID stage-1 part. Run it with --paid, or by hand: {cmd}")
        on_path("codex")
        say(f"stage1: PAID run ({cmd})")
        if PLAN:
            print("   PLAN:", cmd); return
        with open(run_dir / "launch.stdout", "a") as f:
            rc = subprocess.run(["bash", "launch.sh"], cwd=run_dir, env=dict(os.environ, S1_RESUME="1"), stdout=f, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not self.done_stage1():
            raise Stop(rc or 1, f"stage 1 did not end rc=0: {run_dir}/launch.stdout")

    # ---------------- pack ----------------
    def done_pack(self):
        return (self.W / "pack/stage1_pack/pack.json").is_file()

    def pack(self, L):
        _, st = self._s1_paths()
        e = read_env(st) if not (PLAN and not Path(st).is_file()) else {k: f"<{k} from {Path(st).name}>" for k in ("T3_SCAN", "IN", "T3_V1", "LR_T3_PERSON_MASK")}
        cmd = [tool("ROOMTWIN_PY"), PKG / "make_pack.py", e["T3_SCAN"], e["IN"], self.W / "pack", "--v1", e["T3_V1"], "--person-mask", e["LR_T3_PERSON_MASK"], "--copy", self.W / "stage1_evidlist" / self.S, "--frame-refs-py", tool("ROOMTWIN_PY"),
               "--cameras-scan", self.s1scan, "--cameras-all-scan", self.scan]   # cameras.json = __A (usable poses); cameras_all.json = every frame (provenance); frame refs on T3_SCAN (__ALL, as stage 1)
        run(scope(self.c["mem_pack"], cmd), L, env={"PYTHONPATH": REPO / "src", "CUDA_VISIBLE_DEVICES": ""})
        if PLAN:
            return
        p = json.loads((self.W / "pack/stage1_pack/pack.json").read_text())
        pairs = sum(len(o["frames"]) for o in p["objects"].values())
        say(f"pack: {len(p['objects'])} objects, {pairs} object-frame pairs, unlinked {len(p['unlinked'])}")

    # ---------------- judge frames ----------------
    def done_judge(self):
        return (self.W / "judge_frames/frames.json").is_file()

    def judge(self, L):
        code = ("import importlib.util, json, sys; from pathlib import Path; s = importlib.util.spec_from_file_location('vj', sys.argv[1]); "
                "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                "d = m.choose_frames(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), 'walk'); Path(sys.argv[5]).parent.mkdir(parents=True, exist_ok=True); "
                "Path(sys.argv[5]).write_text(json.dumps(d, indent=1)); print(len(d['frames']), 'judge frames', d['frames'])")
        run([tool("ROOMTWIN_PY"), "-IB", "-c", code, REPO / "tools/visual_judge.py", self.s1scan, self.c["judge_anchors"], self.c["judge_offset"],
             self.W / "judge_frames/frames.json"], L, tee=True)

    # ---------------- harness run dir ----------------
    def _h_paths(self):
        run_dir = Path(self.c["harness_run"] or runs_root() / f"{self.name}_{self.c['harness_label']}").resolve()
        return run_dir, Path(self.c["harness_settings"] or run_dir / "settings.env").resolve()

    def done_harness(self):
        return (self._h_paths()[0] / "launch.sh").is_file()

    def harness(self, L):
        run_dir, st = self._h_paths()
        tpl = self.c["harness_launch_template"]
        if not tpl or not Path(tpl).is_file():
            raise Stop(2, "harness: --set harness_launch_template=<launch template with @@RUN@@ / @@SET@@>")
        lt = Path(tpl).read_text()
        if "@@RUN@@" not in lt or "@@SET@@" not in lt:
            raise Stop(2, f"{tpl} has no @@RUN@@ / @@SET@@ placeholders")
        if not st.is_file():
            mesh = mesh_on()
            say("harness: generated meshes and small props " + ("ON (TRELLIS set up in config.env; needs OPENAI_API_KEY in .env, PAID image API)" if mesh else
                f"OFF ({', '.join(MESH_KEYS)} not set in config.env): objects without a fitting part and small props are left out"))
            txt = fill((PKG / "settings_template.env").read_text(), {
                "SCENE": self.S, "PACK_DIR": self.W / "pack/stage1_pack", "CAMERAS_JSON": self.W / "pack/cameras.json", "JUDGE_FRAMES_DIR": self.W / "judge_frames",
                "PY": tool("ROOMTWIN_PY"), "MUJOCO_PY": tool("ROOMTWIN_MUJOCO_PY"), "GPU": self.gpu, "CODEX_HOME": os.environ.get("ROOMTWIN_CODEX_HOME", ""),
                "MESH": "on" if mesh else "off", **{n: tool(k) if mesh else os.environ.get(k, "") for n, k in
                                                    (("GSAM_PY", "ROOMTWIN_GSAM_PY"), ("GROUNDED_SAM_ROOT", "GROUNDED_SAM_ROOT"), ("SAM_CKPT", "GROUNDED_SAM_CKPT"))}})
            ch = []
            if self.c["harness_set"].get("HARNESS_MESH") == "off":      # small props are generated meshes: off together
                self.c["harness_set"].setdefault("HARNESS_PROPS", "off")
            for k, v in self.c["harness_set"].items():   # named key changes vs the template, stated in the header
                txt, n = re.subn(rf"^{re.escape(k)}=.*$", f"{k}={v}", txt, flags=re.M)
                if n == 0:
                    txt += f"{k}={v}\n"
                ch.append(f"{k}={v}")
            txt = f"# {st.name} - made by video/run_video.py harness ({dt.datetime.now():%F %T}) from settings_template.env; " \
                  f"changed keys: {', '.join(ch) or 'none'}\n" + txt
            write_new(st, txt)
        write_new(run_dir / "settings.env", st.read_text() if st.is_file() else "")
        write_new(run_dir / "launch.sh", fill(lt, {"RUN": run_dir, "SET": st, "SCENE": self.S, "REPO": REPO, "CONFIG": CONFIG}), 0o755)
        say(f"harness run dir ready (NOT launched; PAID): cd {run_dir} && PREFLIGHT_ONLY=1 bash launch.sh && bash launch.sh")

    # ---------------- visuals ----------------
    def done_visuals(self):
        V = self.W / "video"
        return all((V / x).is_file() for x in ("abc.mp4", "walk_photo_mujoco_blender.mp4")) and any((V / "objcheck").glob("sheet_*.jpg"))

    def _room(self):
        if self.c["room_xml"] and self.c["room_qpos"]:
            return Path(self.c["room_xml"]), Path(self.c["room_qpos"])
        R = self._h_paths()[0] / "room"
        vs = sorted((int(d.name[1:]), d) for d in (R / "build").glob("v*") if d.name[1:].isdigit() and (d / "mjcf/scene.xml").is_file())
        for n, d in reversed(vs):
            q = R / f"evidence/tests/_room/settled_qpos.v{n}.npy"
            if q.is_file():
                return d / "mjcf/scene.xml", q
        raise Stop(2, f"no room/build/v<N>/mjcf/scene.xml with settled_qpos.v<N>.npy under {R} (or --set room_xml=... room_qpos=...)")

    def visuals(self, L):
        V = self.W / "video"
        if not PLAN:
            V.mkdir(exist_ok=True)
        c, BL, g = self.c, tool("BLENDER_BIN"), self.gpu
        on_path("ffmpeg")
        bl = lambda args, env=None: run(scope(c["mem_blender"], [BL, "-b"] + args, gpu=g), L, env=env)
        mv = lambda d, lab: run(["bash", PKG / "make_video.sh", d, lab], L)
        if not (V / "a_points/orbit.mp4").is_file():
            bl(["-P", PKG / "orbit_render.py", "--", "--out", V / "a_points", "--cam", V / "cam_orbit.json", "--make-cam", "--points",
                self.W / "scan_report/cloud_xyz.npy", self.W / "scan_report/cloud_rgb.npy", "--arkit"])
            mv(V / "a_points", f"{self.S}: point cloud (video -> SfM + Depth Pro 2)")
        if not (V / "b_seed/orbit.mp4").is_file():
            run([tool("ROOMTWIN_PY"), "-IB", PKG / "seed_boxes.py", self.W / "pack/stage1_pack/pack.json", V / "seed_boxes.json"], L)
            bl(["-P", PKG / "orbit_render.py", "--", "--out", V / "b_seed", "--cam", V / "cam_orbit.json", "--boxes", V / "seed_boxes.json"])
            mv(V / "b_seed", f"{self.S}: stage-1 seed boxes")
        xml, qp = self._room() if not PLAN else ("<scene.xml>", "<settled_qpos.npy>")
        mj = {"MUJOCO_GL": "egl"}
        if not (V / "rec/blend/job.json").is_file():
            run(scope(16, [tool("ROOMTWIN_MUJOCO_PY"), PKG / "walk/mkrec.py", xml, qp, V / "rec", 45.7]), L, env=mj)
            run(scope(16, [tool("ROOMTWIN_MUJOCO_PY"), PKG / "walk/export_walk.py", V / "rec"]), L, env=mj)
        lights = ceil_lights(xml) if not PLAN else "<ceiling light pos x,y,z;...>"
        if not (V / "c_room/orbit.mp4").is_file():
            run([tool("ROOMTWIN_PY"), "-IB", PKG / "walk/orbit_path.py", V / "cam_orbit.json", V / "cam_orbit_path.json", 720], L)
            bl(["--factory-startup", "--python", PKG / "walk/blend_walk.py", "--", V / "rec/blend/job.json", V / "c_room/frames", 1280, 720, 16],
               env={"CAM_PATH": V / "cam_orbit_path.json", "ROOM_LIGHTS": lights, "KEY_W": 130, "AMB": 0.3})
            mv(V / "c_room", f"{self.S}: final room (MuJoCo MJCF, Blender)")
        if not (V / "abc.mp4").is_file():
            run(["bash", PKG / "make_video.sh", "combine", V / "abc.mp4", V / "a_points/orbit.mp4", V / "b_seed/orbit.mp4", V / "c_room/orbit.mp4"], L)
        meta = self.meta() if not PLAN else {"width": 1920, "height": 1080}
        w3, h3 = meta["width"] // 3, meta["height"] // 3
        if not (V / "walk_photo_mujoco_blender.mp4").is_file():
            run([tool("ROOMTWIN_PY"), "-IB", PKG / "walk/photo_cams.py", self.W / "pack/cameras.json", V / "cam_photo.json", 2], L)
            run(scope(16, [tool("ROOMTWIN_MUJOCO_PY"), PKG / "walk/mj_photo.py", xml, qp, V / "cam_photo.json", V / "mjp", w3, h3]), L, env=mj)
            bl(["--factory-startup", "--python", PKG / "walk/blend_walk.py", "--", V / "rec/blend/job.json", V / "blp", w3, h3, 32],
               env={"CAM_C2W_PATH": V / "cam_photo.json", "ROOM_LIGHTS": lights, "KEY_W": 130, "AMB": 0.3})
            run([tool("ROOMTWIN_PY"), "-IB", PKG / "walk/compose.py", "cmp", V / "cam_photo.json", V / "mjp", V / "blp", V / "walk_photo_mujoco_blender.mp4"], L)
        if not any((V / "objcheck").glob("sheet_*.jpg")):
            st = self._h_paths()[0] / "room/state.json"
            run([tool("ROOMTWIN_PY"), "-IB", PKG / "walk/object_sheets.py", st, V / "cam_photo.json", V / "mjp", V / "objcheck", 8], L)
        say(f"visuals in {V}: compare the videos and sheets with your photos")


def check():
    """--check: every tool of config.env and every program: found / missing, with the steps that need it. 0 work. -> exit code."""
    bad = 0

    def row(ok, name, note, steps, optional=False):
        nonlocal bad
        bad += not ok and not optional
        print(f"{'found  ' if ok else 'missing' if not optional else 'absent '} {name:27s} {steps:22s} {note}")

    print(f"config: {CONFIG}" + ("" if CONFIG.is_file() else "  NOT THERE: cp config.example.env config.env, then edit it"))
    print(f"{'state':7s} {'tool':27s} {'needed by':22s} note")
    for p, st in (("ffmpeg", "decode visuals"), ("ffprobe", "decode"), ("colmap", "features map"), ("git", "gsam (setup)"), ("codex", "stage1(paid) harness")):
        w = shutil.which(p); row(bool(w), p, w or "not on PATH", st)
    for k, (what, st, mods) in PYTHONS.items():
        v = os.environ.get(k, "")
        if not v or not os.access(v, os.X_OK):
            row(False, k, f"{what}: " + (f"{v} is not an executable" if v else "not set"), st); continue
        r = subprocess.run([v, "-c", "import importlib.util as u, sys; print(sys.version.split()[0], ' '.join(m for m in sys.argv[1].split() if u.find_spec(m) is None))", mods],
                           capture_output=True, text=True, cwd="/")
        ver, _, miss = r.stdout.strip().partition(" ")
        row(r.returncode == 0 and not miss, k, f"{v} (python {ver})" + (f"  MISSING PACKAGES: {miss}" if miss else "") + (r.stderr[-200:] if r.returncode else ""), st)
    hub = Path(os.environ.get("ROOMTWIN_DEPTH_TORCH_HOME") or "~/.cache/torch").expanduser() / "hub/checkpoints"
    for part in ("h", "fov"):
        row(any(hub.glob(f"depthpro2-{part}-*.pt")), f"depthpro2-{part}-*.pt", f"Depth Pro 2 weights in {hub} (ROOMTWIN_DEPTH_TORCH_HOME)", "focal depth")
    for k, (what, st) in PATHS.items():
        v = os.environ.get(k, "")
        row(bool(v) and Path(v).exists(), k, f"{what}: " + (v or "not set") + ("" if not v or Path(v).exists() else "  does not exist"), st)
    g = os.environ.get("GROUNDED_SAM_ROOT", "")
    if g and Path(g).is_dir():
        so = list(Path(g).glob("GroundingDINO/groundingdino/_C*.so")); row(bool(so), "GroundingDINO _C", so[0].name if so else "not built: bash video/setup_gsam.sh", "gsam", optional=True)
    hf = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or "~/.cache/huggingface").expanduser() / "hub")
    row((hf / "models--bert-base-uncased").is_dir(), "bert-base-uncased", f"text encoder of GroundingDINO in {hf} (downloaded at first use)", "gsam", optional=True)
    b = shutil.which(os.environ.get("BLENDER_BIN") or "blender"); row(bool(b), "BLENDER_BIN", b or f"{os.environ.get('BLENDER_BIN') or 'blender'} not found", "harness visuals")
    tx = Path(os.environ.get("LITEREALITY_TEXCACHE") or "~/.litereality_texcache").expanduser()
    row(tx.is_dir() and any(tx.iterdir()), "LITEREALITY_TEXCACHE", f"{tx}: Poly Haven textures (without them walls / floors get plain colours)", "harness", optional=True)
    ch = Path(os.environ.get("ROOMTWIN_CODEX_HOME") or "~/.codex").expanduser()
    row((ch / "auth.json").exists(), "Codex login", f"{ch}/auth.json (codex login)", "stage1(paid) harness")
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
        row(Path(f).is_file(), Path(f).name, f + " (packages fonts-dejavu-core, fonts-noto-cjk)", "stage1 harness visuals")
    n = [k for k in MESH_KEYS if os.environ.get(k)]
    for k in MESH_KEYS:
        v = os.environ.get(k, ""); row(bool(v) and Path(v).exists(), k, (v or "not set") + (" (meshes off)" if not n else "" if v and Path(v).exists() else "  does not exist" if v else "  half set up"),
                                       "harness(meshes)", optional=not n)
    if n:
        dv = os.environ.get("LITEREALITY_DINOV3") or os.path.join(os.environ.get("LITEREALITY_WEIGHTS", ""), "dinov3")
        row(Path(dv).is_dir(), "LITEREALITY_DINOV3", dv, "harness(meshes)")
        row((hf / "models--IDEA-Research--grounding-dino-tiny").is_dir(), "grounding-dino-tiny", f"in {hf}; must be downloaded before the run (props step works offline)", "harness(props)")
        env = REPO / ".env"
        row(env.is_file() and any(re.match(r"OPENAI_API_KEY=\S", l) for l in env.read_text().splitlines()), "OPENAI_API_KEY", f"in {env} (value never shown)", "harness(meshes)")
    gpu = os.environ["ROOMTWIN_GPU"]; free = gpu_free_gb(gpu)
    row(free is not None, f"GPU {gpu}", f"{free:.0f} GiB free (the depth step used 27 GiB in a test)" if free is not None else "nvidia-smi does not show it (ROOMTWIN_GPU)", "focal depth gsam stage1")
    row(scope_ok(), "systemd-run --user", "memory limits per step", "every step", optional=True)
    lim = float(os.environ.get("ROOMTWIN_MIN_FREE_GB") or 20); d = disk_gb(runs_root())
    print(f"runs folder {runs_root()}: {d:.0f} GB free" + (f"  WARNING: below ROOMTWIN_MIN_FREE_GB={lim:.0f}" if d < lim else "") + (f"; RAM available {ram_gb():.0f} GB" if ram_gb() else ""))
    print("all required tools found" if not bad else f"{bad} required item(s) missing (a step only needs the tools listed for it)")
    return 1 if bad else 0


def main(argv):
    global PLAN
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__); return 0
    load_config()
    os.environ["ROOMTWIN_GPU"] = os.environ.get("ROOMTWIN_GPU") or "0"
    if "--check" in argv:
        return check()
    W = Path(argv[0]).resolve()
    opts = {"--video": None, "--scene": None, "--from": None, "--to": None, "--only": None}
    sets, flags, i = [], set(), 1
    while i < len(argv):
        a = argv[i]
        if (a in opts or a == "--set") and i + 1 >= len(argv):
            print(f"{a} needs a value"); return 64
        if a in opts:
            opts[a] = argv[i + 1]; i += 2
        elif a == "--set":
            sets.append(argv[i + 1]); i += 2
        elif a in ("--paid", "--plan", "--list"):
            flags.add(a); i += 1
        else:
            print(f"unknown argument {a}"); return 64
    PLAN = "--plan" in flags
    cf = W / "run_video.json"
    cfg = dict(DEFAULTS)
    if cf.is_file():
        cfg.update(json.loads(cf.read_text()))
    for k in ("video", "scene"):
        if opts[f"--{k}"]:
            if cfg.get(k) and cfg[k] != opts[f"--{k}"]:
                print(f"{cf} has {k}={cfg[k]}; a work dir holds one video / scene"); return 2
            cfg[k] = opts[f"--{k}"]
    for s in sets:
        k, v = s.split("=", 1)
        if k.startswith("HARNESS_"):
            cfg["harness_set"] = dict(cfg["harness_set"], **{k: v})
        elif k not in DEFAULTS:
            print(f"--set {k}: unknown key (known: {', '.join(DEFAULTS)}, or HARNESS_*)"); return 64
        else:
            cfg[k] = type(DEFAULTS[k])(v) if isinstance(DEFAULTS[k], (int, float)) and not isinstance(DEFAULTS[k], bool) else v
    if not cfg.get("video") or not cfg.get("scene"):
        print("first call needs --video <MOV> --scene <Name>"); return 64
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9]+", cfg["scene"]):
        print("scene name = <Word>_<id> (e.g. Room_1234): the stage-1 chain reads <scene>__ALL / <scene>__frames"); return 64
    for d in (W, runs_root(), REPO):
        if re.search(r"\s", str(d)):
            print(f"{d}: a path with spaces does not work here (settings files are read by the shell)"); return 64
    W.mkdir(parents=True, exist_ok=True)
    if not PLAN:
        cf.write_text(json.dumps(cfg, indent=1))
    if cfg["gpu"] != "":     # --set gpu=N: this work dir's GPU instead of ROOMTWIN_GPU
        os.environ["ROOMTWIN_GPU"] = str(cfg["gpu"])
    ch = Chain(W, cfg, "--paid" in flags)
    if "--list" in flags:
        for s in STEPS:
            d = getattr(ch, f"done_{s}")()
            print(f"{STEPS.index(s) + 1:2d} {s:9s} {'done' if d else '-'}")
        return 0
    for o in ("--only", "--from", "--to"):
        if opts[o] and opts[o] not in STEPS:
            print(f"{o} {opts[o]}: unknown step (known: {' '.join(STEPS)})"); return 64
    lim = float(os.environ.get("ROOMTWIN_MIN_FREE_GB") or 20)
    for d in (W, runs_root()):
        if not PLAN and disk_gb(d) < lim:
            say(f"WARNING: only {disk_gb(d):.0f} GB free on the disk of {d} (ROOMTWIN_MIN_FREE_GB={lim:.0f})")
    lo = STEPS.index(opts["--only"] or opts["--from"] or STEPS[0]); hi = STEPS.index(opts["--only"] or opts["--to"] or STEPS[-1])
    for s in STEPS[lo:hi + 1]:
        L = ch.log(s)
        if getattr(ch, f"done_{s}")():
            say(f"{s}: skip (outputs exist)"); continue
        say(f"{s}: start ({dt.datetime.now():%T}); log {L}")
        free = gpu_free_gb(ch.gpu) if s in GPU_GB and not PLAN else None
        if free is not None and free < GPU_GB[s]:
            say(f"WARNING: GPU {ch.gpu} has {free:.0f} GiB free; this step used up to {GPU_GB[s]} GiB in our tests")
        try:
            getattr(ch, "scan_step" if s == "scan" else s)(L)
        except Stop as e:
            say(f"{s}: STOP rc {e.code}: {e}"); return e.code
        say(f"{s}: {'planned (nothing run)' if PLAN else 'done'} ({dt.datetime.now():%T})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
