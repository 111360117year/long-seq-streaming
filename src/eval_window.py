# -*- coding: utf-8 -*-
"""Compare window-selection variants on cached runs (CPU only).

For every sequence of every cache folder: Kalman scale, then
  live          causal pose without revisits
  no revisits   pose graph over the local edges only
  full          revisits judged by rotation voting, position-proposed ones used for rotation only (the current system, no yaw refinement)
plus what the windows looked like.  Writes a json with the per-set means.
  python eval_window.py --run base=/path/cache_tok --run win30=/path/cache_win30 --sets kitti vbr --out logs/eval_window.json
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

import revisit
import pose_graph as pg
from scale_fusion import ate, fuse, kalman_gains
from data_io import load_seq


THR = 0.3


def one(path, weight=None):
    s = load_seq(path)
    if s is None:
        return None
    z, T = s["z"], s["T"]
    d, o = s["delta"].astype(np.float64), s["o"].astype(np.float64)
    x = fuse(d, o, lambda t, kg=kalman_gains(d, o, z["shared_med"], z["n_shared"]): kg[t])[0]
    gt = s["gt_c"]
    pg.USE_LOOPS = False
    live = pg.average_init(z, x)
    noloop = pg.pose_graph(z, x, live)[0]
    pg.USE_LOOPS = True
    fn, keep, final = None, None, noloop
    if "win_loop" in z and z["win_loop"].any():
        ks, fn = revisit.select(z, x, noloop, thr=THR)
        keep = lambda j, t: (j, t) in ks
        final = pg.pose_graph(z, x, pg.average_init(z, x), sigma_fn=fn, keep=keep)[0]
    w = z["win_idx"]; t = np.arange(T)[:, None]
    lp = z["win_loop"] if "win_loop" in z else np.zeros_like(w, bool)
    gap = np.where((w >= 0) & (w < t) & ~lp, t - w, 0)
    c = live[:, :3, 3]
    span = np.array([np.linalg.norm(c[w[i][(w[i] >= 0) & (w[i] < i) & ~lp[i]]] - c[i], axis=1).max() if ((w[i] >= 0) & (w[i] < i) & ~lp[i]).any() else 0.0 for i in range(T)])
    r = {"name": s["name"], "T": T, "live": ate(c, gt, True), "noloop": ate(noloop[:, :3, 3], gt, True), "full": ate(final[:, :3, 3], gt, True),
         "full_rigid": ate(final[:, :3, 3], gt, False), "scale_err": float(np.median(np.abs(x - s["g"]))),
         "oldest": float(np.median(gap.max(1))), "span": float(np.median(span)),
         "ms": float(np.median(z["t_backbone"] + z["t_metric"] + z["t_kf"] + (z["t_sel"] if "t_sel" in z else 0)) * 1000)}
    if "n_map" in z:
        r.update(n_map=float(z["n_map"].mean()), full8=float((z["n_map"] >= 8).mean()), fallback=float(z["fallback"].mean()),
                 dev_deg95=float(np.nanpercentile(z["map_dev_deg"], 95)) if np.isfinite(z["map_dev_deg"]).any() else np.nan,
                 dev_tr95=float(np.nanpercentile(z["map_dev_tr"], 95)) if np.isfinite(z["map_dev_tr"]).any() else np.nan)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="tag=cache_root (the root holds one folder per set)")
    ap.add_argument("--sets", nargs="+", default=["kitti", "vbr"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", type=float, default=0.3, help="overlap that keeps a revisit without a vote (0 = vote on everything, the old behaviour)")
    args = ap.parse_args()
    global THR
    THR = args.verify
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(Path(args.out).read_text()) if Path(args.out).is_file() else {}
    for spec in args.run:
        tag, root = spec.split("=", 1)
        for st in args.sets:
            rows = [r for r in (one(f) for f in sorted(glob.glob(f"{root}/{st}/*.npz")) if not f.endswith(".part.npz")) if r]
            if not rows:
                print(f"#### {tag} {st}: no sequences"); continue
            print(f"#### {tag} {st} ({len(rows)} seqs)")
            for r in rows:
                print(f"{r['name']:<18} live {r['live']:7.2f}  no-revisit {r['noloop']:7.2f}  full {r['full']:7.2f} (rigid {r['full_rigid']:7.2f})  scale err {100 * r['scale_err']:5.1f}%  "
                      f"oldest {r['oldest']:4.0f}f span {r['span']:5.1f}m  {r['ms']:4.0f}ms" + (f"  map {r['n_map']:.2f} full8 {100 * r['full8']:3.0f}% fb {100 * r['fallback']:4.1f}% dev95 {r['dev_deg95']:.2f}deg/{r['dev_tr95']:.2f}" if "n_map" in r else ""), flush=True)
            m = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0] if k not in ("name", "T")}
            m["full_median"] = float(np.median([r["full"] for r in rows])); m["n"] = len(rows)
            m["frames"] = int(sum(r["T"] for r in rows)); m["rows"] = rows
            print(f"MEAN {tag} {st}: live {m['live']:.2f}  no-revisit {m['noloop']:.2f}  full {m['full']:.2f} (median {m['full_median']:.2f}, rigid {m['full_rigid']:.2f})  "
                  f"oldest {m['oldest']:.0f}f span {m['span']:.1f}m {m['ms']:.0f}ms" + (f"  map {m['n_map']:.2f} full8 {100 * m['full8']:.0f}% fb {100 * m['fallback']:.1f}%" if "n_map" in m else ""), flush=True)
            res.setdefault(tag, {})[st] = m
            Path(args.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
