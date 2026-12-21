# -*- coding: utf-8 -*-
"""Reading ground-truth depth of the supported sequence layouts and the result files written by run_streaming.py."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scale_fusion import fill

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_like_loader(arr: np.ndarray) -> np.ndarray:
    """Center-crop to aspect ratio in [0.5, 2.0], mirroring vggt_omega's image loader."""
    h, w = arr.shape[:2]
    aspect = h / max(w, 1)
    if aspect < 0.5:
        cw = min(w, max(1, int(round(h / 0.5))))
        left = max((w - cw) // 2, 0)
        return arr[:, left:left + cw]
    if aspect > 2.0:
        ch = min(h, max(1, int(round(w * 2.0))))
        top = max((h - ch) // 2, 0)
        return arr[top:top + ch]
    return arr


def read_gt_depth(seq: Path, stem: str):
    for suffix in (".npz", ".npy"):
        p = seq / "depths" / (stem + suffix)
        if p.is_file():
            if suffix == ".npz":
                with np.load(p) as z:
                    return z["depth"].astype(np.float32)
            return np.load(p).astype(np.float32)
    return None


def crop_offsets(h, w):
    """(left, top, crop_w, crop_h) of the loader's center crop for an h x w source image."""
    aspect = h / max(w, 1)
    if aspect < 0.5:
        cw = min(w, max(1, int(round(h / 0.5))))
        return max((w - cw) // 2, 0), 0, cw, h
    if aspect > 2.0:
        ch = min(h, max(1, int(round(w * 2.0))))
        return 0, max((h - ch) // 2, 0), w, ch
    return 0, 0, w, h


def load_bench_depth(seq: Path, stem: str, meta: dict, src_hw, out_hw, dev):
    """Ground-truth depth of one bench frame, resampled to the model's (H, W). 0 = no measurement."""
    p = seq / (stem + "_depth")
    if meta is None or not p.exists():
        return None
    H, W = out_hw
    kind = meta["kind"]
    if kind == "kitti_lidar":
        sh, sw = src_hw
        left, top, cw, ch = crop_offsets(sh, sw)
        pts = np.fromfile(p, dtype=np.float32).reshape(-1, 4)
        pts = pts[pts[:, 0] > 2.0]
        Tr = np.eye(4); Tr[:3, :4] = np.array(meta["Tr"]).reshape(3, 4)
        P2 = np.array(meta["P2"]).reshape(3, 4)
        cam = (Tr @ np.c_[pts[:, :3], np.ones(len(pts))].T)
        uvz = P2 @ cam
        z = uvz[2]
        u = (uvz[0] / z - left) * (W / cw)
        v = (uvz[1] / z - top) * (H / ch)
        ok = (z > 0.5) & (u >= 0) & (u < W - 0.5) & (v >= 0) & (v < H - 0.5)
        ui, vi, z = np.round(u[ok]).astype(int), np.round(v[ok]).astype(int), z[ok]
        order = np.argsort(-z)                      # write far first so the nearest point wins
        d = np.zeros((H, W), np.float32)
        d[vi[order], ui[order]] = z[order]
        return torch.from_numpy(d).to(dev)
    if kind == "tum16":
        import cv2
        d = cv2.imread(str(p.resolve()), cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0
    elif kind == "npy":
        d = np.load(p.resolve()).astype(np.float32)
    elif kind == "ta2png":
        import cv2
        raw = cv2.imread(str(p.resolve()), cv2.IMREAD_UNCHANGED)
        d = np.ascontiguousarray(raw).view("<f4").reshape(raw.shape[0], raw.shape[1])
    else:
        raise ValueError(kind)
    d = np.nan_to_num(crop_like_loader(d), nan=0.0, posinf=0.0, neginf=0.0)
    d = torch.from_numpy(np.ascontiguousarray(d)).to(dev)[None, None]
    return F.interpolate(d, size=(H, W), mode="nearest")[0, 0]


def masked_log_ratio(num: torch.Tensor, den: torch.Tensor, mask: torch.Tensor):
    """Return (median, MAD, count) of log(num/den) over mask."""
    m = mask & (num > 1e-6) & (den > 1e-6) & torch.isfinite(num) & torch.isfinite(den)
    n = int(m.sum())
    if n < 50:
        return float("nan"), float("nan"), n
    v = torch.log(num[m].float()) - torch.log(den[m].float())
    med = v.median()
    mad = (v - med).abs().median()
    return float(med), float(mad), n


def load_seq(path):
    """One result file of run_streaming.py: chain increments, metric observations (focal-corrected), ground-truth scale and camera centres.
    Returns None for sequences without ground-truth depth or shorter than 60 frames."""
    with np.load(path, allow_pickle=False) as npz:
        z = {k: npz[k] for k in npz.files}
    meta = json.loads(str(z["meta"]))
    T = int(meta["frames"])
    if np.isfinite(z["g"]).mean() < 0.2 or T < 60:
        return None
    delta = np.nan_to_num(z["delta"], nan=0.0)
    focal_c = np.array([np.median(z["focal"][:t + 1]) for t in range(T)])
    o = fill(z["o_raw"] + np.log(focal_c / 300.0))
    gt = z["gt_pose"]
    c2w = np.linalg.inv(gt) if meta.get("gt_kind", "w2c") == "w2c" else gt
    return {"name": Path(path).stem, "T": T, "delta": delta.astype(np.float32), "o": o.astype(np.float32), "g": fill(z["g"]).astype(np.float32),
            "gt_c": c2w[:, :3, 3], "z": z}
