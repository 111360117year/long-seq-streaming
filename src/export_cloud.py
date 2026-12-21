# -*- coding: utf-8 -*-
"""Dense coloured point cloud of one sequence from the fused depth and the final poses (full system with yaw refinement),
plus a top-down picture.  CPU.   python export_cloud.py <cache root> <set> <seq> <out dir> [--rot_dir rot/full]"""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image
import eval_depth as ed
from scale_fusion import fuse, kalman_gains
from data_io import load_seq

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("set"); ap.add_argument("seq"); ap.add_argument("out")
ap.add_argument("--rot_dir", default="rot/full"); ap.add_argument("--step", type=int, default=2); ap.add_argument("--sub", type=int, default=3)
ap.add_argument("--max_depth", type=float, default=35.0); ap.add_argument("--voxel", type=float, default=0.12); ap.add_argument("--px", type=int, default=1800)
args = ap.parse_args(); ed.ARGS = args
path = f"{args.root}/{args.set}/{args.seq}.npz"
s = load_seq(path); z, T = s["z"], s["T"]; meta = json.loads(str(z["meta"])); seq = Path(meta["seq"]); H, W = meta["image_hw"]
dz = np.load(f"{args.root}/{args.set}_depth/{args.seq}.npz"); fused, conf, Kp = dz["fused"], dz["conf"], dz["intr"].astype(np.float64)
d, o = s["delta"].astype(np.float64), s["o"].astype(np.float64)
x = fuse(d, o, lambda t, kg=kalman_gains(d, o, z["shared_med"], z["n_shared"]): kg[t])[0]
xs, xn = np.zeros(T), np.zeros(T)
for t in range(T):
    for k, fi in enumerate(z["win_idx"][t]):
        if fi >= 0 and not z["win_loop"][t, k]:
            xs[fi] += x[t]; xn[fi] += 1
xbar = xs / np.maximum(xn, 1)
c2w = ed.poses_of(z, x, args.seq, args.set)
gt = z["gt_pose"] if meta.get("gt_kind") == "c2w" else np.linalg.inv(z["gt_pose"])
sc, Rg, tg = ed.umeyama(c2w[:, :3, 3], gt[:, :3, 3])            # only so that the picture can show the true path at the same place and size
names = [str(n) for n in z["names"]]
vv, uu = np.mgrid[0:H:args.sub, 0:W:args.sub]
P, C = [], []
for i in range(0, T, args.step):
    dep = np.exp(fused[i][::args.sub, ::args.sub].astype(np.float64) + xbar[i]); cf = conf[i][::args.sub, ::args.sub]
    m = (cf >= np.median(conf[i])) & (dep < args.max_depth) & (dep > 0.3)
    K = Kp[i]; pz = dep[m]
    pc = np.stack([(uu[m] - K[0, 2]) / K[0, 0] * pz, (vv[m] - K[1, 2]) / K[1, 1] * pz, pz], 1)
    pw = sc * (pc @ c2w[i][:3, :3].T + c2w[i][:3, 3]) @ Rg.T + tg
    with Image.open(seq / names[i]) as im:
        im = im.convert("RGB"); w0, h0 = im.size; a = h0 / w0
        if a < 0.5:
            cw = int(round(h0 / 0.5)); l = (w0 - cw) // 2; im = im.crop((l, 0, l + cw, h0))
        rgb = np.asarray(im.resize((W, H), Image.BILINEAR))[::args.sub, ::args.sub]
    P.append(pw.astype(np.float32)); C.append(rgb[m])
P = np.concatenate(P); C = np.concatenate(C)
_, idx = np.unique(np.floor(P / args.voxel).astype(np.int64), axis=0, return_index=True); P, C = P[idx], C[idx]
out = Path(args.out); out.mkdir(parents=True, exist_ok=True); tag = f"{args.set}__{args.seq}"
with open(out / f"{tag}.ply", "wb") as f:
    f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
    rec = np.zeros(len(P), dtype=[("p", "<f4", 3), ("c", "u1", 3)]); rec["p"] = P; rec["c"] = C; f.write(rec.tobytes())
# top-down picture: ground plane = the two principal directions of the ground-truth path; "up" = the remaining one
g = gt[:, :3, 3]; mu = g.mean(0); _, _, Vt = np.linalg.svd(g - mu); up = Vt[2]
if np.dot(up, gt[:, :3, 1].mean(0)) > 0:                          # camera y points down
    up = -up
a2 = P @ Vt[0], P @ Vt[1]; hgt = P @ up
tp, tg2 = (sc * c2w[:, :3, 3] @ Rg.T + tg), g
lo = np.array([min(a2[0].min(), (tg2 @ Vt[0]).min()), min(a2[1].min(), (tg2 @ Vt[1]).min())]); hi = np.array([max(a2[0].max(), (tg2 @ Vt[0]).max()), max(a2[1].max(), (tg2 @ Vt[1]).max())])
scale = (args.px - 40) / max(hi - lo); Wp, Hp = int((hi[0] - lo[0]) * scale) + 40, int((hi[1] - lo[1]) * scale) + 40
img = np.full((Hp, Wp, 3), 255, np.uint8)
order = np.argsort(hgt)                                           # higher points are drawn last
px = ((a2[0][order] - lo[0]) * scale + 20).astype(int); py = (Hp - 1 - ((a2[1][order] - lo[1]) * scale + 20)).astype(int)
img[py, px] = C[order]
def draw(path, col, r):
    qx = ((path @ Vt[0] - lo[0]) * scale + 20).astype(int); qy = (Hp - 1 - ((path @ Vt[1] - lo[1]) * scale + 20)).astype(int)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            img[np.clip(qy + dy, 0, Hp - 1), np.clip(qx + dx, 0, Wp - 1)] = col
draw(np.concatenate([tg2[:-1] + (tg2[1:] - tg2[:-1]) * f for f in np.linspace(0, 1, 6)]), (30, 30, 30), 1)
draw(np.concatenate([tp[:-1] + (tp[1:] - tp[:-1]) * f for f in np.linspace(0, 1, 6)]), (220, 40, 40), 1)
Image.fromarray(img).save(out / f"{tag}.jpg", quality=88)
json.dump({"points": int(len(P)), "extent_m": [float(v) for v in (hi - lo)], "frames_used": len(range(0, T, args.step)), "voxel": args.voxel, "max_depth": args.max_depth}, open(out / f"{tag}.json", "w"))
print(tag, len(P), "points", Wp, Hp, "extent", (hi - lo).round(0))
