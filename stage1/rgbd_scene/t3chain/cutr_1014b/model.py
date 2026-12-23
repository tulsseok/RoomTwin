"""CuTR load + one-frame forward. CuTR repo ($CUBIFY_ROOT) on sys.path, nothing installed. Imports nothing from the pipeline package.
Loading, sample layout and pre-processing are adapted from ml-cubifyanything, Copyright (C) 2025 Apple Inc. All Rights Reserved.; see the
LICENSE file of that repository ($CUBIFY_ROOT/LICENSE).

Load / sample / forward follow CuTR's own code: model build = CuTR tools/demo.py; sample dict = what
CubifyAnythingDataset._map_sample yields (CuTR dataset.py); package / preprocess = CuTR tools/demo.py. Output boxes are in the (upright)
OpenCV camera frame: T_gravity is applied inside the model (cubify_transformer.py:991-992).
"""
from __future__ import annotations

import sys
import time

import numpy as np

from common import CU_REPO, cam_box_to_world, cutr_corners


def _cu_path() -> None:
    if str(CU_REPO) not in sys.path:
        sys.path.insert(0, str(CU_REPO))


def load_model(ckpt_path, device: str):
    """-> (model, is_depth, info). Raises if CUDA is asked for and missing (no silent CPU fallback)."""
    _cu_path()
    import torch
    from cubifyanything.cubify_transformer import make_cubify_transformer
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available (check CUDA_VISIBLE_DEVICES)")
    t0 = time.time()
    ckpt = torch.load(str(ckpt_path), map_location="cpu")["model"]
    dim = ckpt["backbone.0.patch_embed.proj.weight"].shape[0]
    is_depth = any(k.startswith("backbone.0.patch_embed_depth.") for k in ckpt)
    m = make_cubify_transformer(dimension=dim, depth_model=is_depth).eval()
    m.load_state_dict(ckpt)
    m = m.to(device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return m, is_depth, {"load_s": round(time.time() - t0, 2), "backbone_dim": int(dim), "is_depth": bool(is_depth),
                         "torch": torch.__version__, "device": device}


def make_sample(rgb: np.ndarray, depth_m, K_rgb, K_d, T_grav, want_depth: bool) -> dict:
    """Image before depth (Preprocessor.batch assumes it, preprocessor.py:157). RT = identity: inputs are already
    in the camera frame, T_gravity carries the pitch/roll (dataset.py:135,146)."""
    _cu_path()
    import torch
    from cubifyanything.measurement import DepthMeasurementInfo, ImageMeasurementInfo
    from cubifyanything.sensor import PosedSensorInfo, SensorArrayInfo
    wide = PosedSensorInfo()
    wide.RT = torch.eye(4)[None]
    wide.image = ImageMeasurementInfo(size=(rgb.shape[1], rgb.shape[0]), K=torch.tensor(K_rgb, dtype=torch.float32)[None])
    data = {"image": torch.tensor(np.ascontiguousarray(np.moveaxis(rgb, -1, 0)))[None]}
    if want_depth:
        wide.depth = DepthMeasurementInfo(size=(depth_m.shape[1], depth_m.shape[0]),
                                          K=torch.tensor(K_d, dtype=torch.float32)[None])
        data["depth"] = torch.tensor(np.ascontiguousarray(depth_m))[None].float()
    wide.T_gravity = torch.tensor(T_grav, dtype=torch.float32)[None]
    si = SensorArrayInfo()
    si.wide = wide
    return {"sensor_info": si, "wide": data, "meta": {"video_id": 0, "timestamp": 0.0}}


def forward(model, is_depth: bool, sample: dict):
    """-> tensor (N,6) [x,y,z,l,h,w] camera frame, R (N,3,3), scores (N,), seconds. No score threshold here: every
    detection is kept with its score (analysis applies 0.25)."""
    _cu_path()
    import torch
    from cubifyanything.preprocessor import Augmentor, Preprocessor, move_input_to_current_device
    aug = Augmentor(("wide/image", "wide/depth") if is_depth else ("wide/image",))
    pre = Preprocessor()
    t0 = time.time()
    packaged = move_input_to_current_device(aug.package(sample), model.pixel_mean)
    with torch.no_grad():
        inst = model(pre.preprocess([packaged]))[0]
    if model.pixel_mean.is_cuda:
        torch.cuda.synchronize()
    dt = time.time() - t0
    b = inst.pred_boxes_3d
    return (b.tensor[:, :6].detach().cpu().numpy().astype(np.float64), b.R.detach().cpu().numpy().astype(np.float64),
            inst.scores.detach().cpu().numpy().astype(np.float64), dt)


def detections(tensor, R, scores, c2w) -> list[dict]:
    """Camera-frame CuTR boxes -> records with world (ARKit, +Y up) centre / rotation / corners."""
    out = []
    for t, Rc, s in zip(tensor, R, scores):
        cw, Rw = cam_box_to_world(t[:3], Rc, c2w)
        out.append({"score": round(float(s), 5), "center_cam": [float(x) for x in t[:3]],
                    "lhw": [float(x) for x in t[3:6]], "R_cam": Rc.tolist(), "center_w": cw.tolist(), "R_w": Rw.tolist(),
                    "corners_w": cutr_corners(cw, t[3:6], Rw).round(5).tolist(), "depth_z": float(t[2])})
    return out


def run_frame(model, is_depth: bool, prep: dict) -> dict:
    """One prepared frame (common.prepare_frame) -> json-able record."""
    if prep["T_gravity"] is None:
        return {"scene": prep["scene"], "frame": prep["frame"], "skipped": "T_gravity undefined (camera vertical)",
                "detections": []}
    s = make_sample(prep["rgb"], prep["depth"], prep["K_rgb"], prep["K_d"], prep["T_gravity"], is_depth)
    tensor, R, scores, dt = forward(model, is_depth, s)
    return {"scene": prep["scene"], "frame": prep["frame"], "orientation": prep["orientation"],
            "cw_steps": prep["cw_steps"], "orientation_after": prep["orientation_after"],
            "rgb_hw": list(prep["rgb"].shape[:2]), "depth_hw": list(prep["depth"].shape),
            "K_rgb": prep["K_rgb"].tolist(), "K_d": prep["K_d"].tolist(), "T_gravity": prep["T_gravity"].tolist(),
            "c2w_cv_upright": prep["c2w"].tolist(), "forward_s": round(dt, 4), "n_det": int(len(scores)),
            "detections": detections(tensor, R, scores, prep["c2w"])}
