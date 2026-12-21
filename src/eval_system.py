# -*- coding: utf-8 -*-
"""Trajectory error of the full system, with and without the rotation correction (CPU, needs gtsam).

Per sequence: Kalman scale -> causal trajectory -> pose graph without revisits -> revisit selection (verified revisits are
kept, the others go through the rotation vote) -> final pose graph.  With the rotation correction, every local window edge
gets the accumulated yaw correction between its two frames (limited to --clamp of the predicted turn per step); revisit
edges are left alone.  The corrections come from train_rotation.py, so each sequence uses the model that never saw it.
  python eval_system.py --root <cache root> --rot_dir rot/full --out results/system.json --sets kitti vbr
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import pose_graph as pg
import revisit
from scale_fusion import ate, fuse, kalman_gains


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="cache root written by run_streaming.py (one folder per set)")
    ap.add_argument("--rot_dir", required=True, help="folder with the per-step yaw corrections (<set>__<seq>__<fold>.npy)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="+", default=["kitti", "vbr"])
    ap.add_argument("--clamp", type=float, default=0.2)
    ap.add_argument("--verify", type=float, default=0.3, help="overlap that keeps a revisit without a vote")
    args = ap.parse_args()
    orig_edges = pg.edges_of
    out = []
    for name in args.sets:
        for f in sorted(q for q in glob.glob(f"{args.root}/{name}/*.npz") if not q.endswith(".part.npz")):
            with np.load(f, allow_pickle=False) as npz:
                z = {k: npz[k] for k in npz.files}
            meta = json.loads(str(z["meta"])); T = int(meta["frames"])
            gt = z["gt_pose"]; gt = np.linalg.inv(gt) if meta.get("gt_kind", "w2c") == "w2c" else gt; gc = gt[:, :3, 3]
            focal_c = np.array([np.median(z["focal"][:t + 1]) for t in range(T)])
            o = pg.fill(z["o_raw"] + np.log(focal_c / 300.0)); d = np.nan_to_num(z["delta"], nan=0.0)
            kg = kalman_gains(d, o, z["shared_med"], z["n_shared"]); x = fuse(d, o, lambda t: kg[t])[0]
            pg.edges_of = orig_edges; pg.USE_LOOPS = False; live0 = pg.average_init(z, x); pg.USE_LOOPS = True
            wy = Rot.from_matrix(np.einsum("nij,njk->nik", np.linalg.inv(live0[:-1]), live0[1:])[:, :3, :3]).as_rotvec()[:, 1]
            fs = sorted(glob.glob(str(Path(args.rot_dir) / f"{name}__{Path(f).stem}__*.npy")))
            if not fs:
                print("no rotation correction for", name, Path(f).stem, "- skipped"); continue
            dy = np.mean([np.clip(np.load(q), -args.clamp * np.abs(wy), args.clamp * np.abs(wy)) for q in fs], 0)
            c = np.r_[0.0, np.cumsum(dy)]                                   # accumulated yaw correction up to frame t

            def corrected(z_, x_):
                for j, t, rel, gap, conf in orig_edges(z_, x_):
                    if gap < 150:
                        rel = rel.copy(); rel[:3, :3] = rel[:3, :3] @ Rot.from_rotvec([0, c[t] - c[j], 0]).as_matrix()
                    yield j, t, rel, gap, conf

            r = {"seq": name + "/" + Path(f).stem}
            for lab, fn in (("none", orig_edges), ("refined", corrected)):
                pg.edges_of = fn
                pg.USE_LOOPS = False; live = pg.average_init(z, x); noloop = pg.pose_graph(z, x, live)[0]; pg.USE_LOOPS = True
                r[lab + "_live"] = ate(live[:, :3, 3], gc, True); r[lab + "_noloop"] = ate(noloop[:, :3, 3], gc, True)
                fin = noloop
                if "win_loop" in z and z["win_loop"].any():
                    ks, sfn = revisit.select(z, x, noloop, thr=args.verify)
                    fin = pg.pose_graph(z, x, pg.average_init(z, x), keep=lambda j, t: (j, t) in ks, sigma_fn=sfn)[0]
                r[lab + "_final"] = ate(fin[:, :3, 3], gc, True); r[lab + "_final_rigid"] = ate(fin[:, :3, 3], gc, False)
            pg.edges_of = orig_edges
            out.append(r)
            print("%-36s live %6.2f -> %6.2f | no revisits %6.2f -> %6.2f | full system %6.2f -> %6.2f" % (
                r["seq"], r["none_live"], r["refined_live"], r["none_noloop"], r["refined_noloop"], r["none_final"], r["refined_final"]), flush=True)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(out, open(args.out, "w"))
    for g in args.sets:
        v = [r for r in out if r["seq"].startswith(g + "/")]
        if not v:
            continue
        m = lambda k: np.mean([r[k] for r in v]); md = lambda k: np.median([r[k] for r in v])
        print("MEAN %-31s live %6.2f -> %6.2f | no revisits %6.2f -> %6.2f | full system %6.2f -> %6.2f (median %5.2f -> %5.2f; rigid %5.2f -> %5.2f) wins %d/%d" % (
            g, m("none_live"), m("refined_live"), m("none_noloop"), m("refined_noloop"), m("none_final"), m("refined_final"), md("none_final"), md("refined_final"),
            m("none_final_rigid"), m("refined_final_rigid"), sum(r["refined_final"] < r["none_final"] - 0.05 for r in v), len(v)))


if __name__ == "__main__":
    main()
