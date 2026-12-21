# -*- coding: utf-8 -*-
"""Shared by the rotation diagnosis and the rotation correction module.
load()     per-step rotation residual r = log(R_pred_rel^T R_gt_rel) of the causal trajectory, in the camera frame
           (x right = pitch, y down = yaw, z forward = roll)
rechain()  trajectory error after adding a correction to every step
feats()    motion features of each step; loss_fn() makes the accumulated corrected yaw match over several horizons
The two folds make sure every real sequence is corrected by a model that never saw it."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation as Rot

import pose_graph as pg
from scale_fusion import ate, fuse, kalman_gains

FOLD_A_TEST = ("kitti/01", "kitti/03", "kitti/04", "kitti/07", "kitti/09", "vbr/", "tartanair_heldout/")
FOLD_B_TEST = ("kitti/00", "kitti/02", "kitti/05", "kitti/06", "kitti/08", "kitti/10", "vbr/", "tartanair_heldout/")


def feats(s):
    w = s["wp"]; t = s["rel"][:, :3, 3]; sp = np.linalg.norm(t, axis=1)
    med = np.array([np.median(sp[max(0, i - 50):i + 1]) for i in range(len(sp))])           # causal running speed
    d = t / np.maximum(sp, 1e-9)[:, None]
    f = np.c_[w * 50.0, d, np.log(np.maximum(sp, 1e-9) / np.maximum(med, 1e-9)).clip(-3, 3), np.abs(w[:, 1]) * 50.0]
    return np.nan_to_num(f).astype(np.float32)


def load(f):
    with np.load(f, allow_pickle=False) as npz:
        z = {k: npz[k] for k in npz.files}
    meta = json.loads(str(z["meta"])); T = int(meta["frames"])
    gt = z["gt_pose"]; gt = np.linalg.inv(gt) if meta.get("gt_kind", "w2c") == "w2c" else gt
    focal_c = np.array([np.median(z["focal"][:t + 1]) for t in range(T)])
    o = pg.fill(z["o_raw"] + np.log(focal_c / 300.0)); d = np.nan_to_num(z["delta"], nan=0.0)
    kg = kalman_gains(d, o, z["shared_med"], z["n_shared"]); x = fuse(d, o, lambda t: kg[t])[0]
    pg.USE_LOOPS = False; live = pg.average_init(z, x); pg.USE_LOOPS = True
    rel = np.einsum("nij,njk->nik", np.linalg.inv(live[:-1]), live[1:]); grel = np.einsum("nij,njk->nik", np.linalg.inv(gt[:-1]), gt[1:])
    r = Rot.from_matrix(np.einsum("nji,njk->nik", rel[:, :3, :3], grel[:, :3, :3])).as_rotvec()
    return dict(name=Path(f).stem, rel=rel, r=r, gt=gt, w=Rot.from_matrix(grel[:, :3, :3]).as_rotvec(), wp=Rot.from_matrix(rel[:, :3, :3]).as_rotvec())

def rechain(s, corr):
    R = np.einsum("nij,njk->nik", s["rel"][:, :3, :3], Rot.from_rotvec(corr).as_matrix())
    c = np.tile(np.eye(4), (len(R) + 1, 1, 1))
    for t in range(len(R)):
        c[t + 1, :3, :3] = c[t, :3, :3] @ R[t]; c[t + 1, :3, 3] = c[t, :3, 3] + c[t, :3, :3] @ s["rel"][t, :3, 3]
    return ate(c[:, :3, 3], s["gt"][:, :3, 3], True)


def loss_fn(dy, ry, horizons, sigma=np.radians(0.1)):
    e = torch.cumsum(dy - ry, 1); e = torch.cat([torch.zeros_like(e[:, :1]), e], 1); L = 0
    for h in horizons:
        if h < e.shape[1]:
            L = L + nn.functional.huber_loss((e[:, h:] - e[:, :-h]) / (sigma * h ** 0.5), torch.zeros_like(e[:, h:]), delta=3.0)
    return L / len(horizons) + 1e-2 * (dy / sigma).pow(2).mean()
