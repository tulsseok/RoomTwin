"""run_masks: wrapper around the MaskClustering clone $MC_DIR (commit eb2d41c, used unedited).
0 model calls of ours (CropFormer is a local 2D mask net), one GPU (CUDA_VISIBLE_DEVICES, else $ROOMTWIN_GPU, else 0), no src import.

  masks    (env cropformer): runs mask_predict.py (MaskClustering's CropFormer step, run.py:80) on <scannet>/color/*.jpg
           (every frame, step 1) -> <scannet>/output/mask/<i>.png (uint8 ids, 0 = none). Config = run.py:80 mask2former_hornet_3x.yaml.
  cluster  (env with torch + pytorch3d + open3d + networkx, e.g. boxes): MaskClustering on the mc_adapter output with
           - image_size = the depth size (256, 192), not the hardcoded (640, 480) (dataset/scannet.py:22, :72), via a subclass;
           - per-frame K from intrinsic/per_frame/<i>.txt (one median K misses the per-frame projection by up to 0.6 cm);
           - step = 1 (configs/scannet.json has 10 for ScanNet's 0,10,20.. ids; our ids are 0..N-1 frame-A keyframes);
           - every other value = published configs/scannet.json defaults.
           Graph construction = construction.py:16-19 (same calls, intermediates kept); the iteration loop = iterative_clustering.py:39-43
           with each level kept (the original overwrites `nodes`, :43); instances = post_process.py:180-195 with the source node tracked,
           then the original export() (object_dict.npy, class-agnostic npz) into <out>/mc_export/. State -> <out>/mc_state.npz,
           then export_e.export -> hierarchy.json, atoms.npz, pairs_per_frame.npz, config.json, sha256.txt.
usage:
  <cropformer python> run_masks.py masks <scannet_dir> --weights <Mask2Former_hornet_3x.pth>
  <boxes python> run_masks.py cluster <scannet_dir> <out_dir> [--mask_dir D] [--mask_source cropformer]
                                            (--boxes boxes.json | --no-boxes) [--extra_config mask_config.json]
"""
import argparse, hashlib, json, os, runpy, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

MC = Path(os.environ.get("MC_DIR") or "MC_DIR_not_set")                          # MaskClustering clone (commit eb2d41c)
CROPFORMER = Path(os.environ.get("CROPFORMER_DIR") or "CROPFORMER_DIR_not_set")   # detectron2 projects/CropFormer; only the `masks` command
HERE = Path(__file__).resolve().parent


def set_gpu(*dirs):
    """One GPU ($CUDA_VISIBLE_DEVICES, else $ROOMTWIN_GPU, else 0), set before torch is imported; stops when a needed clone is missing."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("ROOMTWIN_GPU") or "0")
    for k, d in dirs:
        if not d.is_dir():
            raise SystemExit(f"{k}={os.environ.get(k) or '<unset>'} is not a folder: set it in config.env")


def sha256_bytes(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def cmd_masks(a):
    set_gpu(("MC_DIR", MC), ("CROPFORMER_DIR", CROPFORMER))
    sd = Path(a.scannet).resolve(); assert not (sd / "output" / "mask").exists(), f"{sd}/output/mask exists (never overwritten)"
    argv = ["mask_predict.py", "--config-file", str(CROPFORMER / "configs/entityv2/entity_segmentation/mask2former_hornet_3x.yaml"),
            "--root", str(sd.parent), "--seq_name_list", sd.name, "--image_path_pattern", "color/*.jpg", "--dataset", "scannet",
            "--opts", "MODEL.WEIGHTS", str(a.weights)]
    sys.argv = argv; sys.path[0] = str(CROPFORMER / "demo_cropformer")      # mask_predict.py:9 adds sys.path[0]/.. (CropFormer root)
    runpy.run_path(str(MC / "mask_predict.py"), run_name="__main__")


def mc_dataset(scannet_dir, seq, mask_dir, object_dir):
    import cv2, open3d as o3d
    from dataset.scannet import ScanNetDataset

    class ARDataset(ScanNetDataset):
        """ScanNetDataset with absolute paths, the depth-grid image_size and per-frame K (the clone stays unedited)."""
        def __init__(self):
            super().__init__(seq)
            r = str(scannet_dir); self.root = r
            self.rgb_dir, self.depth_dir, self.extrinsics_dir, self.intrinsic_dir = f"{r}/color", f"{r}/depth", f"{r}/pose", f"{r}/intrinsic"
            self.segmentation_dir, self.object_dict_dir = str(mask_dir), str(object_dir)
            self.point_cloud_path = self.mesh_path = f"{r}/{seq}_vh_clean_2.ply"
            h, w = cv2.imread(f"{r}/depth/0.png", -1).shape
            self.image_size = (w, h)          # scannet.py:22 hardcodes (640, 480); used to resize masks to the depth grid (:72)

        def get_intrinsics(self, frame_id):   # scannet.py:34-40 reads one intrinsic_depth.txt; ours is per frame
            K = np.loadtxt(f"{self.intrinsic_dir}/per_frame/{int(frame_id)}.txt")
            p = o3d.camera.PinholeCameraIntrinsic(); p.set_intrinsics(self.image_size[0], self.image_size[1], K[0, 0], K[1, 1], K[0, 2], K[1, 2])
            return p
    return ARDataset()


def mc_args(seq, step=1):
    cfg = json.load(open(MC / "configs" / "scannet.json"))
    cfg.update(step=step, config="scannet", seq_name=seq, debug=False)
    return SimpleNamespace(**cfg), cfg


def records(nodes):
    return [dict(level=n.node_info[0], idx=n.node_info[1], children=sorted(j for _, j in (n.son_node_info or ())),
                 n_masks=len(n.mask_list), n_points=len(n.point_ids), n_vis=int(n.visible_frame.sum().item()),
                 mask=list(n.mask_list[0]) if n.node_info[0] == 0 else None,
                 points=np.fromiter(n.point_ids, np.int64) if n.node_info[0] == 1 else None) for n in nodes]


def cluster(scannet_dir, out, mask_dir=None, mask_source="cropformer", keep_nodes=False):
    """MaskClustering with every level kept. Returns (state dict, level-0 nodes or None, final nodes or None, extras)."""
    import torch
    sys.path.insert(0, str(MC)); sys.path.insert(0, str(HERE))
    from graph.construction import build_point_in_mask_matrix, process_masks, get_observer_num_thresholds, init_nodes
    from graph.iterative_clustering import update_graph, cluster_into_new_nodes
    from utils.post_process import dbscan_process, filter_point, merge_overlapping_objects, export as mc_export
    sd, out = Path(scannet_dir).resolve(), Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(sd / "mc_adapter_meta.json")); seq = meta["seq"]
    mask_dir = Path(mask_dir).resolve() if mask_dir else sd / "output" / "mask"
    assert not (out / "mc_state.npz").exists() and not (out / "mc_export").exists(), f"{out} has a previous run (never overwritten)"
    ds = mc_dataset(sd, seq, mask_dir, out / "mc_export" / "object")
    args, cfg = mc_args(seq)
    t0 = time.time()
    with torch.no_grad():
        scene_points = ds.get_scene_points(); frame_list = ds.get_frame_list(args.step)
        # construction.py:16-19, same calls, intermediates kept
        boundary_points, pim, mask_point_clouds, point_frame_matrix, gfml = build_point_in_mask_matrix(args, scene_points, frame_list, ds)
        visible_frames, contained_masks, underseg = process_masks(frame_list, gfml, pim, boundary_points, mask_point_clouds, args)
        thresholds = get_observer_num_thresholds(visible_frames)
        nodes = init_nodes(gfml, visible_frames, contained_masks, underseg, mask_point_clouds)
        level0 = list(nodes) if keep_nodes else None
        recs = records(nodes)
        # iterative_clustering.py:39-43 with every level kept (the original overwrites `nodes` at :43)
        for iterate_id, observer_num_threshold in enumerate(thresholds):
            graph = update_graph(nodes, observer_num_threshold, args.view_consensus_threshold)
            nodes = cluster_into_new_nodes(iterate_id + 1, nodes, graph)
            recs += records(nodes)
        t1 = time.time()
        # post_process.py:180-195 with the source node of each instance tracked
        tp, tb, tm, src = [], [], [], []
        for k, node in enumerate(nodes):
            if len(node.mask_list) < 2:
                continue
            pcld, point_ids = node.get_point_cloud(scene_points)
            pcld_list, point_ids_list = dbscan_process(pcld, point_ids)
            point_ids_list, bbox_list, mask_list = filter_point(point_frame_matrix, node, pcld_list, point_ids_list, mask_point_clouds, frame_list, args)
            tp.extend(point_ids_list); tb.extend(bbox_list); tm.extend(mask_list); src.extend([k] * len(point_ids_list))
        pos = {id(x): i for i, x in enumerate(tp)}
        kp, km = merge_overlapping_objects(tp, tb, tm, overlapping_ratio=0.8)
        inst_src = [src[pos[id(x)]] for x in kp]
        if kp:   # original export (post_process.py:148-170); writes data/prediction/... relative to cwd
            cwd = os.getcwd(); (out / "mc_export").mkdir(); os.chdir(out / "mc_export")
            try:
                mc_export(ds, kp, km, args)
            finally:
                os.chdir(cwd)
    L = max(r["level"] for r in recs)
    from export_e import csr
    l1 = [r for r in recs if r["level"] == 1]
    ch_ptr, ch_val = csr([r["children"] for r in recs])
    l1_ptr, l1_pts = csr([r["points"] for r in l1])
    inst_ptr, inst_pts = csr([np.asarray(x, np.int64) for x in kp])
    try:
        import torch as _t, pytorch3d, open3d
        vers = dict(torch=_t.__version__, pytorch3d=pytorch3d.__version__, open3d=open3d.__version__)
    except Exception as e:   # recorded, not hidden
        vers = dict(error=repr(e))
    masks = sorted(mask_dir.glob("*.png"), key=lambda p: int(p.stem))
    run = dict(seq=seq, scannet_dir=str(sd), mask_dir=str(mask_dir), mask_source=mask_source, n_mask_files=len(masks),
               masks_sha256=sha256_bytes(masks), mc_snapshot=str(MC),
               mc_args=cfg, image_size=list(ds.image_size), intrinsics="per_frame (intrinsic/per_frame/<i>.txt)",
               adapter_meta_sha256=sha256_bytes([sd / "mc_adapter_meta.json"]), python=sys.executable, versions=vers,
               cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), n_levels=L + 1,
               seconds=dict(graph_and_clustering=round(t1 - t0, 1), post_process=round(time.time() - t1, 1)))
    state = dict(scene_points=np.asarray(scene_points, np.float64), pim=pim, boundary=np.array(sorted(boundary_points), np.int64),
                 frames_src=np.asarray(meta["new_to_src"], np.int64)[np.asarray(frame_list, np.int64)],
                 node_level=np.array([r["level"] for r in recs], np.int32), node_idx=np.array([r["idx"] for r in recs], np.int32),
                 child_ptr=ch_ptr, child_val=ch_val, node_n_masks=np.array([r["n_masks"] for r in recs], np.int32),
                 node_n_points=np.array([r["n_points"] for r in recs], np.int64), node_n_vis=np.array([r["n_vis"] for r in recs], np.int32),
                 l0_mask=np.array([r["mask"] for r in recs if r["level"] == 0], np.int64).reshape(-1, 2), l1_ptr=l1_ptr, l1_pts=l1_pts,
                 thresholds=np.asarray(thresholds, np.float64), underseg=np.array([gfml[i] for i in underseg], np.int64).reshape(-1, 2),
                 inst_ptr=inst_ptr, inst_pts=inst_pts, inst_node_level=np.full(len(kp), L, np.int32), inst_node_idx=np.asarray(inst_src, np.int32),
                 run_config=json.dumps(run))
    np.savez_compressed(out / "mc_state.npz", **state)
    return state, level0, (nodes if keep_nodes else None), dict(thresholds=thresholds, kp=kp)


def cmd_cluster(a):
    set_gpu(("MC_DIR", MC))
    sys.path.insert(0, str(HERE)); import export_e
    boxes = json.load(open(a.boxes))["boxes"] if a.boxes else None
    cluster(a.scannet, a.out, a.mask_dir, a.mask_source)
    extra = dict(mask_config=json.load(open(a.extra_config)), mask_config_path=a.extra_config) if a.extra_config else None
    cfg = export_e.export(Path(a.out) / "mc_state.npz", a.out, boxes, box_source=a.boxes or "none", extra_config=extra)
    print(json.dumps(cfg["export"]))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("masks"); m.add_argument("scannet"); m.add_argument("--weights", required=True)
    c = sp.add_parser("cluster"); c.add_argument("scannet"); c.add_argument("out"); c.add_argument("--mask_dir")
    c.add_argument("--mask_source", default="cropformer"); c.add_argument("--extra_config", help="json merged into config.json (e.g. gsam config_masks.json)")
    g = c.add_mutually_exclusive_group(required=True); g.add_argument("--boxes"); g.add_argument("--no-boxes", action="store_true")
    a = ap.parse_args()
    cmd_masks(a) if a.cmd == "masks" else cmd_cluster(a)


if __name__ == "__main__":
    main()
