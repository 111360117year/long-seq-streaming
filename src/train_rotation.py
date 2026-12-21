# -*- coding: utf-8 -*-
"""Rotation correction module: a small causal model that outputs a yaw correction for every step.  The backbone stays frozen.
Inputs: motion features and the backbone tokens of three frames (oldest window frame, previous, current), 8x16 patch tokens each.
  --arch cross   the current frame's patch tokens query the previous and reference frames' tokens (cross-attention), then pooled
  --arch pool    one pooled query over all tokens (ablation)
Two folds: every sequence is corrected by the model that did not train on it.  Several variants can be trained in one process:
  --runs full:cross:0 pool:pool:0 novis:cross:0:novis nocam:cross:0:nocam s1:cross:1 s2:cross:2
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from rotation_common import load, rechain, feats, loss_fn, FOLD_A_TEST, FOLD_B_TEST

SETS = ("tartanair_v2", "kitti", "vbr", "tartanair_heldout")


def get_data(R, limit_ta):
    D = []
    for name in SETS:
        fs = sorted(f for f in glob.glob(f"{R}/{name}/*.npz") if not f.endswith(".part.npz"))
        if name.startswith("tartanair") and limit_ta:
            fs = fs[:limit_ta]
        for f in fs:
            tf = Path(f"{R}/{name}_tok") / Path(f).name
            if not tf.is_file():
                continue
            try:
                s = load(f)
            except Exception as e:
                print("skip", f, e); continue
            if len(s["r"]) < 200 or not np.isfinite(s["r"]).all():
                continue
            with np.load(tf) as z:
                s["cam"], s["patch"] = z["cam"][1:], z["patch"][1:]           # step t-1 -> t uses the tokens saved at frame t
                gap = (np.arange(len(z["ref"])) - z["ref"])[1:]
            s["set"] = name; s["F"] = np.c_[feats(s), np.log1p(np.maximum(gap, 0))[:len(s["r"])] / 3.0].astype(np.float32); s.pop("gt_full", None); D.append(s)
        print(name, sum(1 for s in D if s["set"] == name), flush=True)
    return D


class Refiner(nn.Module):
    def __init__(self, nf, d=128, arch="cross", use_vis=True, use_cam=True, drop=0.1, ntok=128):
        super().__init__()
        self.arch, self.use_vis, self.use_cam = arch, use_vis, use_cam
        self.cam = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, d), nn.GELU(), nn.Linear(d, d))
        self.pair = nn.Sequential(nn.Linear(8 * d, d), nn.GELU())
        self.pin = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, d)); self.pos = nn.Parameter(torch.zeros(3, ntok, d))
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True, dropout=drop); self.an = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)); self.fn = nn.LayerNorm(d)
        self.mot = nn.Sequential(nn.Linear(nf, 32), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(2 * d + 32, d), nn.GELU(), nn.Dropout(drop))
        self.tc = nn.ModuleList([nn.Conv1d(d, d, 3, dilation=k) for k in (1, 2, 4)])
        self.gate = nn.Conv1d(d, d, 1); self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, F, cam, patch):
        B, L = F.shape[:2]
        z = self.cam(cam)                                                     # (B, L, 3, d): reference, previous, current
        pd = lambda a, b: torch.cat([a, b, b - a, a * b], -1)
        m = self.pair(torch.cat([pd(z[:, :, 1], z[:, :, 2]), pd(z[:, :, 0], z[:, :, 2])], -1))
        if not self.use_cam:
            m = m * 0
        if self.use_vis:
            p = (self.pin(patch) + self.pos).flatten(0, 1)                    # (B*L, 3, N, d)
            if self.arch == "cross":
                q, kv = p[:, 2], p[:, :2].flatten(1, 2)
                h = self.an(q + self.attn(q, kv, kv, need_weights=False)[0])
                v = self.fn(h + self.ff(h)).mean(1)
            else:
                kv = p.flatten(1, 2); q = kv.mean(1, keepdim=True)
                v = self.an(q + self.attn(q, kv, kv, need_weights=False)[0])[:, 0]
            v = v.reshape(B, L, -1)
        else:
            v = torch.zeros_like(m)
        h = self.fuse(torch.cat([m, v, self.mot(F)], -1)).transpose(1, 2)     # (B, d, L)
        for c in self.tc:                                                     # causal: pad on the left only
            pad = (c.kernel_size[0] - 1) * c.dilation[0]
            h = h + torch.relu(c(nn.functional.pad(h, (pad, 0))))
        h = h * torch.sigmoid(self.gate(h))
        return self.out(h.transpose(1, 2))[..., 0] * 0.01


def run(D, test_prefix, args, tag, name, arch, seed, novis, nocam):
    import time
    is_test = lambda s: any((s["set"] + "/" + s["name"]).startswith(p) for p in test_prefix)
    tr = [s for s in D if not is_test(s)]; te = [s for s in D if is_test(s)]
    Fa = np.concatenate([s["F"] for s in tr]); mu, sd = Fa.mean(0), Fa.std(0) + 1e-6
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dev = args.device
    net = Refiner(tr[0]["F"].shape[1], args.dim, arch, not novis, not nocam, args.drop, tr[0]["patch"].shape[2]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.iters, pct_start=0.1)
    sets = sorted(set(s["set"] for s in tr)); by = {k: [s for s in tr if s["set"] == k] for k in sets}
    print(f"[{name} {tag}] train {len(tr)} seqs {dict((k, len(v)) for k, v in by.items())}, test {len(te)}, params {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M", flush=True)
    tot, tic = 0, time.time()
    for it in range(args.iters):
        net.train(); F, C, P, Y = [], [], [], []
        for b in range(args.batch):
            pool = by[sets[b % len(sets)]]; s = pool[rng.integers(len(pool))]
            a = rng.integers(0, len(s["r"]) - args.clip + 1) if len(s["r"]) > args.clip else 0
            sl = slice(a, a + args.clip)
            F.append((s["F"][sl] - mu) / sd); C.append(s["cam"][sl]); P.append(s["patch"][sl]); Y.append(s["r"][sl, 1])
        L = min(len(y) for y in Y); t = lambda q: torch.from_numpy(np.stack([x[:L] for x in q])).to(dev).float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            dy = net(t(F), t(C), t(P))
        loss = loss_fn(dy.float(), t(Y), [h for h in args.horizons if h < L])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); tot += float(loss)
        if (it + 1) % 100 == 0:
            print(f"[{name} {tag}] iter {it + 1:5d} loss {tot / 100:.4f}  {(time.time() - tic) / (it + 1):.2f} s/it", flush=True); tot = 0
    net.eval(); out = {}
    exp = Path(args.out) / name; exp.mkdir(parents=True, exist_ok=True)
    for s in te:
        dy = []
        with torch.no_grad():
            n = len(s["r"]); ov = 32                                              # chunks with left context (receptive field 15)
            for a in range(0, n, 400):
                b0 = max(0, a - ov); sl = slice(b0, min(n, a + 400)); t1 = lambda x: torch.from_numpy(np.asarray(x[sl])).to(dev).float()[None]
                dy.append(net(t1((s["F"] - mu) / sd), t1(s["cam"]), t1(s["patch"]))[0, a - b0:].float().cpu().numpy())
        dy = np.concatenate(dy).astype(np.float64); z = np.zeros_like(dy); yc = lambda v: np.c_[z, v, z]
        lim = args.clamp * np.abs(s["wp"][:, 1]); dc = np.clip(dy, -lim, lim)
        out[s["set"] + "/" + s["name"]] = dict(none=rechain(s, yc(z)), model=rechain(s, yc(dc)), free=rechain(s, yc(dy)), oracle=rechain(s, yc(s["r"][:, 1])),
                                               drift_none=float(np.degrees(np.abs(np.cumsum(s["r"][:, 1])).max())), drift_model=float(np.degrees(np.abs(np.cumsum(s["r"][:, 1] - dy)).max())))
        np.save(exp / (s["set"] + "__" + s["name"] + f"__{tag}.npy"), dy)
    torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "args": vars(args), "arch": arch}, str(Path(args.out) / f"{name}_{tag}.pt"))
    del net, opt; torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="cache root written by run_streaming.py (one folder per set, plus <set>_tok)"); ap.add_argument("--out", default="rot"); ap.add_argument("--limit_ta", type=int, default=0)
    ap.add_argument("--dim", type=int, default=128); ap.add_argument("--iters", type=int, default=3000); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--clip", type=int, default=160); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--horizons", type=int, nargs="+", default=[8, 32, 128])
    ap.add_argument("--device", default="cuda"); ap.add_argument("--clamp", type=float, default=0.2)
    ap.add_argument("--runs", nargs="+", default=["full:cross:0"]); ap.add_argument("--folds", default="AB")
    args = ap.parse_args()
    D = get_data(args.root, args.limit_ta)
    for spec in args.runs:
        p = spec.split(":"); name, arch, seed = p[0], p[1], int(p[2]); fl = p[3:]
        if (Path(args.out) / f"{name}.json").is_file():
            print("done already:", name); continue
        res = {}
        for tag, tp in (("A", FOLD_A_TEST), ("B", FOLD_B_TEST)):
            if tag in args.folds:
                for k, v in run(D, tp, args, tag, name, arch, seed, "novis" in fl, "nocam" in fl).items():
                    res.setdefault(k, []).append(v)
        res = {k: {m: float(np.mean([x[m] for x in v])) for m in v[0]} for k, v in res.items()}
        json.dump(res, open(Path(args.out) / f"{name}.json", "w"), indent=1)
        print("\n== %s\n%-36s %8s %8s %8s %8s | max yaw drift deg: %7s %7s" % (name, "held-out sequence", "none", "model", "no-limit", "oracle", "none", "model"))
        for k in sorted(res):
            v = res[k]
            if not k.startswith("tartanair"): print("%-36s %8.2f %8.2f %8.2f %8.2f | %25.1f %7.1f" % (k, v["none"], v["model"], v["free"], v["oracle"], v["drift_none"], v["drift_model"]))
        for g in ("kitti", "vbr", "tartanair_heldout"):
            v = [x for k, x in res.items() if k.startswith(g + "/")]
            if v: print("MEAN %s %-26s %8.2f %8.2f %8.2f %8.2f | %25.1f %7.1f   (n=%d)" % (name, g, *[np.mean([x[m] for x in v]) for m in ("none", "model", "free", "oracle", "drift_none", "drift_model")], len(v)), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
