# -*- coding: utf-8 -*-
"""Depth and point-cloud evaluation of the streaming system on the driving sets (CPU).
Needs caches written with --depth (<root>/<set>_depth/<seq>.npz).  Two depth outputs are compared:
  single  each frame's depth from the window in which it was the newest frame, times that window's scale
  fused   mean of log depth over every window that held the frame, each with its own scale (per-pixel geometric mean)
Depth: AbsRel and delta<1.25 against the sparse LiDAR depth, (a) as output in metres, (b) one scale per sequence, (c) one scale per frame.
Point cloud: pixels with LiDAR depth are lifted with the final poses (full system, Sim3-aligned to the ground-truth trajectory) and
compared with the LiDAR points lifted with the ground-truth poses: accuracy / completeness / Chamfer (m) and F-score at 1 m after 0.25 m voxels.
  python eval_depth.py <cache root> <out json> [--step 5] [--rot_dir rot/full] [sets...]"""
import argparse, glob, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
import revisit
import pose_graph as pg
from data_io import crop_offsets, load_bench_depth, load_seq
from scale_fusion import fuse, kalman_gains

ARGS = None


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0); S, Dm = src - mu_s, dst - mu_d
    U, sv, Vt = np.linalg.svd(Dm.T @ S / len(src)); d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt; s = (sv * [1, 1, d]).sum() / (S ** 2).sum() * len(src)
    return s, R, mu_d - s * R @ mu_s


def voxel(p, v=0.25):
    if len(p) == 0:
        return p
    _, idx = np.unique(np.floor(p / v).astype(np.int64), axis=0, return_index=True)
    return p[idx]


def poses_of(z, x, name, st):
    """Final poses of the full system; with --rot_dir the yaw refinement is applied to the local edges first."""
    orig = pg.edges_of
    try:
        if ARGS.rot_dir:
            pg.USE_LOOPS = False; live0 = pg.average_init(z, x); pg.USE_LOOPS = True
            wy = Rot.from_matrix(np.einsum("nij,njk->nik", np.linalg.inv(live0[:-1]), live0[1:])[:, :3, :3]).as_rotvec()[:, 1]
            fs = sorted(glob.glob(f"{ARGS.rot_dir}/{st}__{name}__*.npy"))
            if fs:
                dy = np.mean([np.clip(np.load(q), -0.2 * np.abs(wy), 0.2 * np.abs(wy)) for q in fs], 0); c = np.r_[0.0, np.cumsum(dy)]
                def corrected(z_, x_):
                    for j, t, rel, gap, conf in orig(z_, x_):
                        if gap < 150:
                            rel = rel.copy(); rel[:3, :3] = rel[:3, :3] @ Rot.from_rotvec([0, c[t] - c[j], 0]).as_matrix()
                        yield j, t, rel, gap, conf
                pg.edges_of = corrected
        pg.USE_LOOPS = False; nl = pg.pose_graph(z, x, pg.average_init(z, x))[0]; pg.USE_LOOPS = True
        if not z["win_loop"].any():
            return nl
        ks, fn = revisit.select(z, x, nl)
        return pg.pose_graph(z, x, pg.average_init(z, x), sigma_fn=fn, keep=lambda j, t: (j, t) in ks)[0]
    finally:
        pg.edges_of = orig


def one(job):
    path, st = job
    s = load_seq(path)
    if s is None:
        return None
    z, T, name = s["z"], s["T"], s["name"]
    meta = json.loads(str(z["meta"])); seq = Path(meta["seq"]); H, W = meta["image_hw"]
    dm = json.loads((seq / "depth_meta.json").read_text()); maxd = float(dm.get("max_depth", 80.0))
    dz = np.load(Path(path).parent.parent / (st + "_depth") / Path(path).name)
    single, fused, cnt, conf, Kp = dz["single"], dz["fused"], dz["count"], dz["conf"], dz["intr"].astype(np.float64)
    d, o = s["delta"].astype(np.float64), s["o"].astype(np.float64)
    x = fuse(d, o, lambda t, kg=kalman_gains(d, o, z["shared_med"], z["n_shared"]): kg[t])[0]
    xs, xn = np.zeros(T), np.zeros(T)                       # mean window scale over the windows that held each frame
    for t in range(T):
        for k, fi in enumerate(z["win_idx"][t]):
            if fi >= 0 and not z["win_loop"][t, k]:
                xs[fi] += x[t]; xn[fi] += 1
    xbar = xs / np.maximum(xn, 1)
    c2w = poses_of(z, x, name, st); gt = z["gt_pose"] if meta.get("gt_kind") == "c2w" else np.linalg.inv(z["gt_pose"])
    sc, Rg, tg = umeyama(c2w[:, :3, 3], gt[:, :3, 3])
    names = [str(n) for n in z["names"]]
    from PIL import Image
    with Image.open(seq / names[0]) as im:
        src_hw = (im.size[1], im.size[0])
    if dm["kind"] == "kitti_lidar":
        left, top, cw, ch = crop_offsets(*src_hw); P2 = np.array(dm["P2"]).reshape(3, 4)
        Kg = np.array([[P2[0, 0] * W / cw, 0, (P2[0, 2] - left) * W / cw], [0, P2[1, 1] * H / ch, (P2[1, 2] - top) * H / ch], [0, 0, 1]])
    else:
        Kg = np.median(Kp[: T], 0)                           # no calibration in the bench copy: the predicted intrinsics stand in
    vv, uu = np.mgrid[0:H, 0:W]
    acc = {m: {"lr": [], "fr": [], "pts": []} for m in ("single", "fused")}; gpts = []
    for i in range(0, T, ARGS.step):
        g = load_bench_depth(seq, names[i].split("_rgb")[0], dm, src_hw, (H, W), "cpu")
        if g is None:
            continue
        g = g.numpy(); m = (g > 1e-3) & (g < maxd)
        if m.sum() < 50:
            continue
        u, v, gz = uu[m], vv[m], g[m].astype(np.float64)
        gc = np.stack([(u - Kg[0, 2]) / Kg[0, 0] * gz, (v - Kg[1, 2]) / Kg[1, 1] * gz, gz], 1)
        gpts.append((gc @ gt[i][:3, :3].T + gt[i][:3, 3])[::2].astype(np.float32))
        K = Kp[i]
        for mth, arr, sx in (("single", single, x[i]), ("fused", fused, xbar[i])):
            pz = np.exp(arr[i][m].astype(np.float64) + sx)
            acc[mth]["lr"].append(np.log(pz / gz)); acc[mth]["fr"].append(len(pz))
            pc = np.stack([(u - K[0, 2]) / K[0, 0] * pz, (v - K[1, 2]) / K[1, 1] * pz, pz], 1)
            pw = pc @ c2w[i][:3, :3].T + c2w[i][:3, 3]
            acc[mth]["pts"].append((sc * pw @ Rg.T + tg)[::2].astype(np.float32))
    G = np.concatenate(gpts); Gv = voxel(G); gtree = cKDTree(Gv)
    r = {"name": name, "T": T, "frames_eval": len(gpts), "mean_windows_per_frame": float(cnt.mean()), "traj_scale": float(sc)}
    for mth in acc:
        lr = np.concatenate(acc[mth]["lr"]); fr = np.cumsum([0] + acc[mth]["fr"])
        rel = lambda v: float(np.mean(np.abs(np.exp(v) - 1)))
        seq_al = lr - np.median(lr); frm_al = np.concatenate([lr[a:b] - np.median(lr[a:b]) for a, b in zip(fr[:-1], fr[1:])])
        P = np.concatenate(acc[mth]["pts"]); Pv = voxel(P)
        d_acc = gtree.query(Pv, k=1)[0]; d_cmp = cKDTree(Pv).query(Gv, k=1)[0]
        pr, rc = float((d_acc < 1.0).mean()), float((d_cmp < 1.0).mean())
        r[mth] = {"absrel_metric": rel(lr), "absrel_seq": rel(seq_al), "absrel_frame": rel(frm_al), "d1_seq": float((np.abs(seq_al) < np.log(1.25)).mean()),
                  "scale_bias": float(np.exp(np.median(lr))), "acc": float(d_acc.mean()), "comp": float(d_cmp.mean()), "chamfer": float(0.5 * (d_acc.mean() + d_cmp.mean())),
                  "acc_med": float(np.median(d_acc)), "comp_med": float(np.median(d_cmp)), "f1": 2 * pr * rc / max(pr + rc, 1e-9), "point_err": float(np.linalg.norm(P - G, axis=1).mean()),
                  "point_err_med": float(np.median(np.linalg.norm(P - G, axis=1)))}
    f = lambda q: "AbsRel m %.3f seq %.3f frame %.3f d1 %.3f | acc %.2f comp %.2f chamfer %.2f F@1m %.3f pt-err med %.2f" % (q["absrel_metric"], q["absrel_seq"], q["absrel_frame"], q["d1_seq"], q["acc"], q["comp"], q["chamfer"], q["f1"], q["point_err_med"])
    print(f"{st}/{name} ({r['frames_eval']} frames, {r['mean_windows_per_frame']:.1f} windows/frame)\n   single: {f(r['single'])}\n   fused : {f(r['fused'])}", flush=True)
    return r


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out"); ap.add_argument("sets", nargs="*", default=["kitti", "vbr"])
    ap.add_argument("--step", type=int, default=5); ap.add_argument("--rot_dir", default=""); ap.add_argument("--procs", type=int, default=5)
    ARGS = ap.parse_args(); res = {}; Path(ARGS.out).parent.mkdir(parents=True, exist_ok=True)
    for st in ARGS.sets:
        jobs = [(f, st) for f in sorted(glob.glob(f"{ARGS.root}/{st}/*.npz")) if not f.endswith(".part.npz")]
        with Pool(min(ARGS.procs, max(len(jobs), 1))) as p:
            rows = [r for r in p.map(one, jobs) if r]
        res[st] = rows
        for mth in ("single", "fused"):
            print("MEAN %s %-6s (n=%d): " % (st, mth, len(rows)) + "  ".join("%s %.3f" % (k, np.mean([r[mth][k] for r in rows])) for k in rows[0][mth]), flush=True)
        json.dump(res, open(ARGS.out, "w"))
    print("DEPTHEVAL_DONE")


if __name__ == "__main__":
    main()
