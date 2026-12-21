# -*- coding: utf-8 -*-
"""Streaming reconstruction of one sequence with frozen models (GPU).

Per incoming frame t a window of up to 10 frames is run through the frozen multi-view model (VGGT-Omega) and the current
frame through the frozen metric depth model (DA3-Metric).  The window is
  [older frames picked by view overlap (--map), or revisited frames (--loop)] + [frame t-1] + [frame t].
Covisibility window (--map): a past frame becomes a candidate once the camera has moved --map_dist metres or turned
--map_deg degrees; the nearest candidates that see at least --map_cov of the current view fill up to --map_slots slots.
Revisits (--loop): appearance matching first, estimated position as a fallback (--loop_pos --loop_pos_fallback).

Everything the back-end needs is saved so that scale fusion, revisit selection and the pose graph run on CPU afterwards:
  win_idx[t, k]     frame index of window slot k (-1 = empty); the last used slot is t
  win_extr[t, k]    world(window)->camera 3x4 of that slot, in the window's own units
  win_conf[t, k]    median depth confidence of that slot
  win_loop / win_loop_pos    slot is a revisit / a revisit proposed by position
  win_pcons[t, k]   share of the current frame's points that land in slot k and agree with its depth (revisit verification)
  delta, o_raw, focal, g     chain increment, metric observation, focal length, ground-truth scale
  c2w_online[t]     causal pose: average of the candidates given by every already-localised window frame
With --tok the backbone tokens of three frames are saved for the rotation correction module, with --depth the per-frame
depth (own window, and the mean of log depth over every window that held the frame).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from data_io import IMAGENET_MEAN, IMAGENET_STD, crop_like_loader, load_bench_depth, masked_log_ratio, read_gt_depth


def to44(e):
    m = np.eye(4)
    m[:3, :4] = e
    return m


def average_poses(cands):
    """Chordal mean of rotations, mean of translations."""
    if len(cands) == 1:
        return cands[0]
    M = sum(c[:3, :3] for c in cands)
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    out = np.eye(4)
    out[:3, :3] = R
    out[:3, 3] = np.median(np.stack([c[:3, 3] for c in cands]), axis=0) if len(cands) >= 3 else np.mean([c[:3, 3] for c in cands], axis=0)
    return out


def backproject(depth, conf, K, sub):
    """Confident points of one frame in its camera frame (numpy)."""
    d = depth[::sub, ::sub]
    c = conf[::sub, ::sub]
    H, W = depth.shape
    v, u = torch.meshgrid(torch.arange(0, H, sub, device=depth.device), torch.arange(0, W, sub, device=depth.device), indexing="ij")
    m = (c >= c.median()) & (d > 1e-6)
    z = d[m].double()
    x = (u[m].double() - K[0, 2]) / K[0, 0] * z
    y = (v[m].double() - K[1, 2]) / K[1, 1] * z
    return torch.stack([x, y, z], 1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", action="store_true", help="also save backbone tokens of the current and previous frame (for the rotation add-on) to <out dir>_tok/")
    ap.add_argument("--tok_dim", type=int, default=256)
    ap.add_argument("--tok_grid", type=int, nargs=2, default=[4, 8], help="rows and columns the patch tokens are pooled to")
    ap.add_argument("--tok_ref", action="store_true", help="also save the tokens of the oldest non-revisit frame of the window")
    ap.add_argument("--depth", action="store_true",
                    help="save per-frame depth to <out dir>_depth/: the frame's own window (single step) and the mean of log depth over every window that held it")
    ap.add_argument("--map", action="store_true",
                    help="covisibility window: a past frame becomes a candidate once the camera has moved --map_dist or turned --map_deg since the last one; "
                         "the nearest candidates that see at least --map_cov of the current view fill the window")
    ap.add_argument("--map_dist", type=float, default=2.0)
    ap.add_argument("--map_deg", type=float, default=5.0)
    ap.add_argument("--map_cov", type=float, default=0.3)
    ap.add_argument("--map_ratio", type=float, default=2.5, help="a point counts as seen only if its distance in the two views differs by less than this factor")
    ap.add_argument("--map_range", type=int, default=150, help="candidates older than this many frames are left to revisit detection")
    ap.add_argument("--map_slots", type=int, default=8)
    ap.add_argument("--map_fb_deg", type=float, default=0.0,
                    help=">0: redo the frame with the sliding window when a map frame's pose in the window differs from its stored pose by more than this many degrees")
    ap.add_argument("--map_fb_trans", type=float, default=0.3, help="... or by more than this share of the distance between the two frames")
    ap.add_argument("--omega_repo", required=True)
    ap.add_argument("--omega_ckpt", required=True)
    ap.add_argument("--da3_repo", required=True)
    ap.add_argument("--metric_name", default="depth-anything/DA3METRIC-LARGE")
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--max_kf", type=int, default=8, help="keyframes kept in the window")
    ap.add_argument("--res", type=int, default=416)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--kf_overlap_thr", type=float, default=0.1)
    ap.add_argument("--kf_percentile", type=float, default=85.0)
    ap.add_argument("--kf_conf_pct", type=float, default=30.0)
    ap.add_argument("--kf_conf_hist", type=int, default=30)
    ap.add_argument("--kf_max_gap", type=int, default=40, help="force a keyframe after this many frames without one")
    ap.add_argument("--kf_subsamp", type=int, default=4)
    ap.add_argument("--recent", type=int, default=1, help="most recent frames always kept in the window")
    ap.add_argument("--kf_min_overlap", type=float, default=0.0,
                    help=">0: a stored keyframe enters the window only if this share of the latest frame's points lies on it")
    ap.add_argument("--kf_store", type=int, default=8, help="keyframes remembered as window candidates")
    ap.add_argument("--loop", action="store_true", help="put revisited keyframes (found by appearance) into the window")
    ap.add_argument("--loop_thr", type=float, default=0.65)
    ap.add_argument("--loop_gap", type=int, default=150)
    ap.add_argument("--loop_top", type=int, default=2)
    ap.add_argument("--loop_pos", action="store_true",
                    help="also propose old keyframes whose estimated position is close (catches revisits from another direction)")
    ap.add_argument("--loop_pos_fallback", action="store_true", help="propose by position only when appearance found nothing for this frame")
    ap.add_argument("--loop_pos_base", type=float, default=10.0, help="search radius at zero travelled distance")
    ap.add_argument("--loop_pos_frac", type=float, default=0.03, help="radius growth per unit of distance travelled since that keyframe")
    ap.add_argument("--alpha", type=float, default=0.1, help="online gain towards the metric observation")
    ap.add_argument("--gt_max_depth", type=float, default=200.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    seq = Path(args.seq)
    if (seq / "frames.txt").is_file():
        names = [l.strip() for l in (seq / "frames.txt").read_text().splitlines() if l.strip()]
        with np.load(seq / "cameras.npz") as cams:
            gt_pose = cams["extrinsics"].astype(np.float64)
        img_dir, gt_kind = seq / "images", "w2c"
    else:
        names = sorted(p.name for p in seq.glob("*_rgb.*"))
        gt_pose = np.stack([np.load(seq / (n.split("_rgb")[0] + "_cam.npz"))["camera_pose"] for n in names]).astype(np.float64)
        img_dir, gt_kind = seq, "c2w"
    depth_meta = json.loads((seq / "depth_meta.json").read_text()) if (seq / "depth_meta.json").is_file() else None
    if depth_meta:
        args.gt_max_depth = float(depth_meta.get("max_depth", args.gt_max_depth))
    if args.max_frames:
        names, gt_pose = names[:args.max_frames], gt_pose[:args.max_frames]
    T = len(names)

    sys.path.insert(0, args.omega_repo)
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    dev = args.device
    state = torch.load(args.omega_ckpt, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        state = state.get("model", state.get("state_dict", state))
    backbone = VGGTOmega()
    backbone.load_state_dict(state, strict=True)
    backbone = backbone.eval().to(dev)
    tok_store, tok_proj = {}, None
    if args.tok:
        backbone.aggregator.register_forward_hook(lambda m, i, o: tok_store.__setitem__("o", o))
    del state
    sys.path.insert(0, args.da3_repo)
    from depth_anything_3.api import DepthAnything3
    metric = DepthAnything3.from_pretrained(args.metric_name).to(dev).eval()
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 1, 3, 1, 1)

    W = args.window
    out = {
        "win_idx": np.full((T, W), -1, int), "win_extr": np.zeros((T, W, 3, 4)), "win_conf": np.full((T, W), np.nan),
        "delta": np.full(T, np.nan), "n_shared": np.zeros(T, int), "shared_med": np.full((T, W - 1), np.nan),
        "o_raw": np.full(T, np.nan), "o_mad": np.full(T, np.nan), "focal": np.full(T, np.nan), "sky_frac": np.full(T, np.nan),
        "g": np.full(T, np.nan), "x_online": np.full(T, np.nan), "c2w_online": np.tile(np.eye(4), (T, 1, 1)),
        "is_kf": np.zeros(T, bool), "kf_score": np.full(T, np.nan), "n_cand": np.zeros(T, int),
        "t_backbone": np.zeros(T), "t_metric": np.zeros(T), "t_kf": np.zeros(T), "t_sel": np.zeros(T),
    }
    out["win_loop"] = np.zeros((T, W), bool)
    out["loop_score"] = np.full(T, np.nan)
    out["loop_pos"] = np.zeros(T, bool)
    out["win_loop_pos"] = np.zeros((T, W), bool)      # window slots proposed by position rather than appearance
    # covisibility window bookkeeping
    out["win_map"] = np.zeros((T, W), bool)           # slot filled from the candidate pool
    out["win_cov"] = np.full((T, W), np.nan)          # overlap that admitted the slot (from stored poses, before the forward pass)
    out["win_pcov"] = np.full((T, W), np.nan)         # overlap measured inside the window's own prediction (every slot, revisits too)
    out["win_pcons"] = np.full((T, W), np.nan)        # ... and agreeing with that slot's predicted depth within 10%
    out["is_cand"] = np.zeros(T, bool)
    out["n_map"] = np.zeros(T, int)
    out["fallback"] = np.zeros(T, bool)
    out["map_dev_deg"] = np.full(T, np.nan)           # largest disagreement between a map frame's pose in this window and its stored pose
    out["map_dev_tr"] = np.full(T, np.nan)
    out["tok_ref_idx"] = np.full(T, -1, int)
    path_len = np.zeros(T)
    tok_cam, tok_patch = None, None
    d_sum = d_one = d_conf = None; d_cnt = np.zeros(T, np.int32)
    det, kf_keep = None, set()
    if args.loop:
        from place_recognition import LoopDetector
        det = LoopDetector(device=dev, sim_thr=args.loop_thr, min_gap=args.loop_gap, top_k=args.loop_top)
    imgs = {}                 # frame -> image tensor (cpu), kept for keyframes, candidates and the last few frames
    kf_buf, kf_pts = [], {}   # keyframes used by the new-area gate and their world points
    kf_store, kf_tree, prev_pts = [], {}, None   # candidate keyframes for the window, one KD-tree each
    cand, last_cand, Kh = [], None, np.zeros((T, 3, 3))   # candidate pool of the covisibility window, intrinsics per frame
    tree = None
    conf_hist, prev, x_prev, last_kf = [], {}, None, 0
    nf_tok = 3 if args.tok_ref else 2
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    def forward_overlap(pw, pz, c2w, K, hw):
        """Share of the current view's points (world pw, depth pz in the current view) that each stored camera sees at a comparable distance."""
        pc = np.einsum("cji,cnj->cni", c2w[:, :3, :3], pw[None] - c2w[:, None, :3, 3])
        z = pc[..., 2]; zs = np.maximum(z, 1e-9)
        u = K[:, None, 0, 0] * pc[..., 0] / zs + K[:, None, 0, 2]
        v = K[:, None, 1, 1] * pc[..., 1] / zs + K[:, None, 1, 2]
        ok = (z > 1e-6) & (u >= 0) & (u < hw[1]) & (v >= 0) & (v < hw[0]) & (z < args.map_ratio * pz[None]) & (z * args.map_ratio > pz[None])
        return ok.mean(1)

    for t, name in enumerate(names):
        imgs[t] = load_and_preprocess_images([str(img_dir / name)], mode="max_size", image_resolution=args.res, patch_size=16)[0]
        recent = list(range(t - 1, max(-1, t - 1 - args.recent), -1))
        tic = time.time()
        cov_of = {}
        if args.map:
            ok = []
            if prev_pts is not None and cand:
                cs = [j for j in reversed(cand) if j >= t - args.map_range and j not in recent and j in imgs]    # nearest first
                if cs:
                    ov = forward_overlap(prev_pts[0][::2], prev_pts[1][::2], out["c2w_online"][cs], Kh[cs], imgs[t].shape[-2:])
                    acc = [(j, float(o)) for j, o in zip(cs, ov) if o >= args.map_cov][:args.map_slots]
                    cov_of = dict(acc); ok = sorted(cov_of)
        elif args.kf_min_overlap > 0 and prev_pts is not None:
            qp, qz = prev_pts[0][::6], prev_pts[1][::6]          # a sparse sample is enough to measure overlap
            ov = {k: float((kf_tree[k].query(qp, k=1)[0] < args.kf_overlap_thr * qz).mean())
                  for k in kf_store if k not in recent}
            ok = sorted(k for k, v in ov.items() if v >= args.kf_min_overlap)
        else:
            ok = [k for k in kf_store if k not in recent]
        out["t_sel"][t] = time.time() - tic
        budget = W - 1 - len(recent)
        if len(ok) > budget:                      # spread the choice over the co-visible keyframes
            ok = [ok[i] for i in sorted(set(np.linspace(0, len(ok) - 1, budget).round().astype(int)))]
        filler = [i for i in range(t - 1 - args.recent, -1, -1) if i not in ok and i in imgs][: max(0, budget - len(ok))]
        win = sorted(set(ok) | set(filler) | set(recent)) + [t]
        win = win[-W:]
        loops, d_t = [], None
        if det is not None:
            d_t = det.describe(imgs[t])
            loops = [(f, sc) for f, sc in det.query(t, d_t) if f in imgs and f not in win]
            if args.loop_pos and t > 0 and kf_keep and not (args.loop_pos_fallback and loops):
                c = out["c2w_online"][t - 1][:3, 3]
                olds = [k for k in kf_keep if t - k >= args.loop_gap and k not in win and k in imgs and all(k != f for f, _ in loops)]
                if olds:
                    dist = np.array([np.linalg.norm(out["c2w_online"][k][:3, 3] - c) for k in olds])
                    rad = args.loop_pos_base + args.loop_pos_frac * (path_len[t - 1] - path_len[olds])
                    near = np.where(dist < rad)[0]
                    if len(near):
                        loops.append((olds[int(near[np.argmin(dist[near] / rad[near])])], -1.0))
                        out["loop_pos"][t] = True
        loop_set = {f for f, _ in loops}
        if loops:
            out["loop_score"][t] = max(sc for _, sc in loops)

        def with_loops(base):                     # revisited keyframes replace the oldest non-recent slots
            if not loops:
                return base
            drop = [i for i in base[:-1] if i not in recent][:len(loops)]
            return sorted((set(base[:-1]) - set(drop)) | loop_set) + [t]

        win = with_loops(win)
        raw = non_sky = None
        for attempt in (0, 1):
            x = torch.stack([imgs[i] for i in win]).to(dev)
            H, Wd = x.shape[-2:]
            tic = time.time()
            with torch.inference_mode():
                pred = backbone(x)
                extr_t, intr_t = encoding_to_camera(pred["pose_enc"], (H, Wd))
            torch.cuda.synchronize()
            out["t_backbone"][t] += time.time() - tic
            depth = pred["depth"][0].float()
            if depth.ndim == 4:
                depth = depth[..., 0]
            conf = pred["depth_conf"][0].float()
            extr = extr_t[0].double().cpu().numpy()
            intr = intr_t[0].double().cpu().numpy()
            n = len(win)
            conf_ok = conf[-1] >= conf[-1].median()

            # chain increment on every frame shared with the previous window (keyframes stay shared for a long time)
            meds, num, den = [], [], []
            for k, fi in enumerate(win[:-1]):
                if fi in prev:
                    okm = conf[k] >= conf[k].median()
                    med, _, cnt = masked_log_ratio(prev[fi], depth[k], okm)
                    if cnt >= 50:
                        meds.append(med); num.append(prev[fi][okm][::4]); den.append(depth[k][okm][::4])
            delta_t = np.nan
            if meds:
                a, b = torch.cat(num), torch.cat(den)
                delta_t = masked_log_ratio(a, b, torch.ones_like(a, dtype=torch.bool))[0]

            # metric observation on the current frame (the metric model itself runs once per frame)
            h14, w14 = max(14, round(H / 14) * 14), max(14, round(Wd / 14) * 14)
            if raw is None:
                xm = F.interpolate(x[-1:], size=(h14, w14), mode="bilinear", align_corners=False, antialias=True)
                tic = time.time()
                mo = metric(((xm.unsqueeze(0) - mean) / std), export_feat_layers=[])
                torch.cuda.synchronize()
                out["t_metric"][t] = time.time() - tic
                get = (lambda k: mo[k] if isinstance(mo, dict) else getattr(mo, k, None))
                raw = F.interpolate(get("depth").float().reshape(1, 1, h14, w14), size=(H, Wd), mode="bilinear", align_corners=False)[0, 0]
                sky = get("sky")
                non_sky = (F.interpolate(sky.float().reshape(1, 1, h14, w14), size=(H, Wd), mode="bilinear", align_corners=False)[0, 0] < 0.3
                           if sky is not None else torch.ones_like(conf_ok))
                out["sky_frac"][t] = float((~non_sky).float().mean())
            out["o_raw"][t], out["o_mad"][t], _ = masked_log_ratio(raw, depth[-1], conf_ok & non_sky)
            out["focal"][t] = 0.5 * (intr[-1, 0, 0] + intr[-1, 1, 1]) * (w14 / Wd)
            o_t = out["o_raw"][t] + np.log(np.median(out["focal"][:t + 1]) / 300.0)

            # online scale: chain prediction pulled towards the metric observation
            if x_prev is None:
                x_s = o_t if np.isfinite(o_t) else 0.0
            else:
                xc = x_prev + (delta_t if np.isfinite(delta_t) else 0.0)
                x_s = xc + (args.alpha * (o_t - xc) if np.isfinite(o_t) else 0.0)
            s = float(np.exp(x_s))

            # map frames whose pose in this window disagrees with their stored pose: measure, and optionally fall back to the sliding window
            if args.map and attempt == 0 and (t - 1) in win:
                Ep_inv = np.linalg.inv(to44(extr[win.index(t - 1)]))
                P1 = out["c2w_online"][t - 1]
                dd, dt_ = [], []
                for k, fi in enumerate(win[:-1]):
                    if fi in cov_of and fi not in loop_set:
                        rel = to44(extr[k]) @ Ep_inv; rel[:3, 3] *= s          # camera t-1 expressed in camera fi, as this window sees it
                        old = np.linalg.inv(out["c2w_online"][fi]) @ P1        # ... and as already estimated
                        cosv = (np.trace(rel[:3, :3].T @ old[:3, :3]) - 1.0) / 2.0
                        dd.append(float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0)))))
                        dt_.append(float(np.linalg.norm(rel[:3, 3] - old[:3, 3]) / max(np.linalg.norm(old[:3, 3]), 1.0)))
                if dd:
                    out["map_dev_deg"][t], out["map_dev_tr"][t] = max(dd), max(dt_)
                    if args.map_fb_deg > 0 and (max(dd) > args.map_fb_deg or max(dt_) > args.map_fb_trans):
                        out["fallback"][t] = True
                        cov_of = {}
                        win = with_loops([i for i in range(max(0, t - W + 1), t) if i in imgs] + [t])
                        continue
            break

        out["delta"][t] = delta_t
        if meds:
            out["n_shared"][t] = len(meds)
            out["shared_med"][t, :len(meds)] = meds
        prev = {fi: depth[k].clone() for k, fi in enumerate(win)}
        x_prev = x_s
        out["x_online"][t] = x_s
        Kh[t] = intr[-1]
        out["win_idx"][t, :n] = win
        out["win_extr"][t, :n] = extr
        out["win_conf"][t, :n] = [float(conf[k].median()) for k in range(n)]
        out["win_loop"][t, :n] = [fi in loop_set for fi in win]
        out["win_loop_pos"][t, :n] = [any(f == fi and sc < 0 for f, sc in loops) for fi in win]
        out["win_map"][t, :n] = [fi in cov_of for fi in win]
        out["win_cov"][t, :n] = [cov_of.get(fi, np.nan) for fi in win]
        out["n_map"][t] = len(cov_of)

        if args.depth:                           # log depth in each window's own units; the window scales are added afterwards (they are per-window scalars)
            if d_sum is None:
                d_sum = np.zeros((T, H, Wd), np.float32); d_one = np.zeros((T, H, Wd), np.float16); d_conf = np.zeros((T, H, Wd), np.float16)
            ld = torch.log(depth.clamp_min(1e-6)).cpu().numpy()
            for k, fi in enumerate(win):
                if fi not in loop_set:
                    d_sum[fi] += ld[k]; d_cnt[fi] += 1
            d_one[t] = ld[-1]; d_conf[t] = conf[-1].cpu().numpy()

        # overlap of the current frame with every slot inside the window's own prediction (no dependence on stored poses)
        with torch.inference_mode():
            E, Kt = extr_t[0].float(), intr_t[0].float()
            dz = depth[-1][::4, ::4]; cm = (conf[-1][::4, ::4] >= conf[-1].median()) & (dz > 1e-6)
            vv, uu = torch.meshgrid(torch.arange(0, H, 4, device=dev), torch.arange(0, Wd, 4, device=dev), indexing="ij")
            z0 = dz[cm]
            if len(z0) >= 20:
                Xc = torch.stack([(uu[cm] - Kt[-1, 0, 2]) / Kt[-1, 0, 0] * z0, (vv[cm] - Kt[-1, 1, 2]) / Kt[-1, 1, 1] * z0, z0], 1)
                Xw = (Xc - E[-1, :, 3]) @ E[-1, :, :3]                                   # R^T (Xc - t)
                Xk = torch.einsum("kij,nj->kni", E[:, :, :3], Xw) + E[:, None, :, 3]     # (n, N, 3)
                zk = Xk[..., 2]; zc = zk.clamp_min(1e-9)
                uk = Kt[:, None, 0, 0] * Xk[..., 0] / zc + Kt[:, None, 0, 2]
                vk = Kt[:, None, 1, 1] * Xk[..., 1] / zc + Kt[:, None, 1, 2]
                inside = (zk > 1e-6) & (uk >= 0) & (uk <= Wd - 1) & (vk >= 0) & (vk <= H - 1)
                vis = inside & (zk < args.map_ratio * z0[None]) & (zk * args.map_ratio > z0[None])
                dk = torch.gather(depth.reshape(n, -1), 1, (vk.round().clamp(0, H - 1).long() * Wd + uk.round().clamp(0, Wd - 1).long()))
                cons = inside & ((dk - zk).abs() < 0.1 * zc)
                out["win_pcov"][t, :n] = vis.float().mean(1).cpu().numpy()
                out["win_pcons"][t, :n] = cons.float().mean(1).cpu().numpy()

        if args.tok:
            with torch.inference_mode():
                toks, ps = tok_store["o"][0][-1][0].float(), int(tok_store["o"][1])            # (S, N, C)
                C = toks.shape[-1]; P = toks.shape[1] - ps
                psz = int(round((H * Wd / P) ** 0.5)); hp, wp = H // psz, Wd // psz
                gh, gw = args.tok_grid
                if tok_proj is None:
                    g = torch.Generator().manual_seed(0)
                    tok_proj = (torch.randn(C, args.tok_dim, generator=g) / C ** 0.5).to(dev)
                    tok_cam = np.zeros((T, nf_tok, C), np.float16); tok_patch = np.zeros((T, nf_tok, gh * gw, args.tok_dim), np.float16)
                    print("tokens", tuple(toks.shape), "patch start", ps, "grid", hp, wp, "->", gh, gw, flush=True)
                kprev = win.index(t - 1) if (t - 1) in win else max(len(win) - 2, 0)
                ks = [kprev, len(win) - 1]
                if args.tok_ref:                  # the oldest frame of the window that is not a revisit
                    kref = next((k for k, fi in enumerate(win) if fi not in loop_set), 0)
                    ks = [kref] + ks; out["tok_ref_idx"][t] = win[kref]
                sel = toks[ks]
                tok_cam[t] = sel[:, 0].cpu().numpy()
                grid = (sel[:, ps:] @ tok_proj).reshape(len(ks), hp, wp, -1).permute(0, 3, 1, 2)
                tok_patch[t] = torch.nn.functional.adaptive_avg_pool2d(grid, (gh, gw)).flatten(2).permute(0, 2, 1).cpu().numpy()

        # online pose: every already-localised window frame proposes a pose for t
        if t > 0:
            Et_inv = np.linalg.inv(to44(extr[-1]))
            cands = []
            for k, fi in enumerate(win[:-1]):
                if fi in loop_set:                    # revisit edges are left to the pose graph
                    continue
                rel = to44(extr[k]) @ Et_inv          # camera t expressed in camera fi
                rel[:3, 3] *= s
                cands.append(out["c2w_online"][fi] @ rel)
            out["c2w_online"][t] = average_poses(cands)
            path_len[t] = path_len[t - 1] + np.linalg.norm(out["c2w_online"][t][:3, 3] - out["c2w_online"][t - 1][:3, 3])
            out["n_cand"][t] = len(cands)

        # candidate pool of the covisibility window: a frame is kept once the camera has moved or turned enough since the last one
        if args.map:
            if last_cand is None:
                make = True
            else:
                P0, P1 = out["c2w_online"][last_cand], out["c2w_online"][t]
                ang = np.degrees(np.arccos(np.clip((np.trace(P0[:3, :3].T @ P1[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
                make = np.linalg.norm(P1[:3, 3] - P0[:3, 3]) >= args.map_dist or ang >= args.map_deg
            if make:
                cand.append(t); last_cand = t; out["is_cand"][t] = True
            cand = [j for j in cand if j >= t - args.map_range - 1]

        # ground-truth scale of this window, measured on the current frame
        if gt_kind == "w2c":
            gt = read_gt_depth(seq, Path(name).stem)
            if gt is not None:
                gt = F.interpolate(torch.from_numpy(crop_like_loader(gt)).to(dev)[None, None], size=(H, Wd), mode="nearest")[0, 0]
        else:
            if t == 0:
                from PIL import Image
                with Image.open(img_dir / name) as im:
                    src_hw = (im.size[1], im.size[0])
            gt = load_bench_depth(seq, name.split("_rgb")[0], depth_meta, src_hw, (H, Wd), dev)
        if gt is not None:
            out["g"][t] = masked_log_ratio(gt, depth[-1], conf_ok & (gt > 1e-3) & (gt < args.gt_max_depth))[0]

        # keyframe gate: how much of this frame is new with respect to the stored keyframes
        tic = time.time()
        pts = backproject(depth[-1] * s, conf[-1], intr[-1], args.kf_subsamp)
        med_conf = float(conf[-1].median())
        c2w = out["c2w_online"][t]
        pts_w = pts @ c2w[:3, :3].T + c2w[:3, 3]
        if tree is None:
            is_kf, score = True, float("inf")
        else:
            d, _ = tree.query(pts_w, k=1)
            score = float(np.percentile(d / np.maximum(pts[:, 2], 1e-9), args.kf_percentile)) if len(d) else 0.0
            is_kf = score > args.kf_overlap_thr
            if is_kf and args.kf_conf_pct > 0 and len(conf_hist) >= 5:
                is_kf = med_conf >= float(np.percentile(conf_hist, args.kf_conf_pct))
            if t - last_kf >= args.kf_max_gap:
                is_kf = True
        conf_hist.append(med_conf)
        conf_hist = conf_hist[-args.kf_conf_hist:]
        out["kf_score"][t], out["is_kf"][t] = (score if np.isfinite(score) else np.nan), is_kf
        if is_kf and len(pts_w):
            kf_buf.append(t); kf_pts[t] = pts_w; last_kf = t
            for old in kf_buf[:-args.max_kf]:
                kf_pts.pop(old, None)
            kf_buf = kf_buf[-args.max_kf:]
            tree = cKDTree(np.concatenate([kf_pts[k] for k in kf_buf]))
            kf_store.append(t); kf_tree[t] = cKDTree(pts_w)
            if det is not None:
                det.add(t, d_t); kf_keep.add(t)
            for old in kf_store[:-max(args.kf_store, args.max_kf)]:
                kf_tree.pop(old, None)
            kf_store = kf_store[-max(args.kf_store, args.max_kf):]
        prev_pts = (pts_w, np.maximum(pts[:, 2], 1e-9)) if len(pts_w) else prev_pts
        out["t_kf"][t] = time.time() - tic
        keep_c = set(cand)
        for i in [i for i in imgs if i not in kf_store and i not in kf_keep and i not in keep_c and i < t - (W + 1)]:
            del imgs[i]

        if t % 50 == 0 or t == T - 1:
            print(f"[{t + 1}/{T}] kf={int(out['is_kf'][:t + 1].sum())} win={win[:3]}..{win[-2:]} map={len(cov_of)} fb={int(out['fallback'][:t + 1].sum())} delta={out['delta'][t]:+.4f} "
                  f"g={out['g'][t]:+.3f} x={x_s:+.3f} {out['t_backbone'][t] * 1000:.0f}+{out['t_metric'][t] * 1000:.0f}+{out['t_kf'][t] * 1000:.0f}+{out['t_sel'][t] * 1000:.0f}ms", flush=True)

    meta = {"seq": str(seq), "frames": T, "window": W, "max_kf": args.max_kf, "res": args.res, "gt_kind": gt_kind,
            "kf_overlap_thr": args.kf_overlap_thr, "alpha": args.alpha, "recent": args.recent,
            "kf_min_overlap": args.kf_min_overlap, "kf_store": args.kf_store,
            "map": bool(args.map), "map_dist": args.map_dist, "map_deg": args.map_deg, "map_cov": args.map_cov, "map_ratio": args.map_ratio,
            "map_range": args.map_range, "map_slots": args.map_slots, "map_fb_deg": args.map_fb_deg, "map_fb_trans": args.map_fb_trans,
            "tok_grid": list(args.tok_grid), "tok_ref": bool(args.tok_ref),
            "loop": bool(args.loop), "loop_frames": int(out["win_loop"].any(1).sum()), "loop_pos_frames": int(out["loop_pos"].sum()), "n_kf": int(out["is_kf"].sum()),
            "image_hw": [int(H), int(Wd)], "peak_vram_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "seconds": time.time() - t_start}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(args.out) + ".part.npz"
    np.savez_compressed(tmp, gt_pose=gt_pose, names=np.array(names), meta=json.dumps(meta), **out)
    if args.tok:
        td = Path(str(Path(args.out).parent) + "_tok"); td.mkdir(parents=True, exist_ok=True)
        np.savez(td / Path(args.out).name, cam=tok_cam, patch=tok_patch, ref=out["tok_ref_idx"])
    if args.depth:
        dd = Path(str(Path(args.out).parent) + "_depth"); dd.mkdir(parents=True, exist_ok=True)
        np.savez(dd / Path(args.out).name, single=d_one, fused=(d_sum / np.maximum(d_cnt, 1)[:, None, None]).astype(np.float16), count=d_cnt, conf=d_conf, intr=Kh.astype(np.float32))
    Path(tmp).replace(args.out)                    # the result file appears only when everything, tokens included, is written
    print("saved", args.out, json.dumps(meta))


if __name__ == "__main__":
    main()
