# -*- coding: utf-8 -*-
"""What kind of rotation error accumulates?  Uses the ground truth; nothing is trained.  CPU.
Re-chains the causal trajectory (no revisits) with parts of the per-step rotation residual replaced by the ground truth:
only yaw, pitch + roll, everything.  Also tries a constant bias and a linear map fitted on the other sequences.
  python diagnose_rotation.py "<cache root>/kitti/*.npz" "<cache root>/vbr/*.npz" """
import glob
import sys
from pathlib import Path

import numpy as np

from rotation_common import load, rechain

if __name__ == "__main__":
    for pat in sys.argv[1:]:
        S = [load(f) for f in sorted(glob.glob(pat))]
        print("\n#### %s (%d sequences)" % (Path(pat).parent.name, len(S)))
        print("%-24s %28s %22s | ATE: %7s %7s %7s %7s %7s %9s %9s %8s" % ("seq", "mean residual deg/frame p,y,r", "std deg/frame p,y,r", "none", "yaw", "pit+rol", "all", "bias-own", "bias-other", "Chat-other", "smooth25"))
        rows = []
        for i, s in enumerate(S):
            r = s["r"]; dg = np.degrees
            others = np.concatenate([q["r"] for j, q in enumerate(S) if j != i]) if len(S) > 1 else r
            # linear map fitted on the other sequences: residual ~ C * predicted increment + b   (gyro-calibration style)
            Xo = np.concatenate([np.c_[q["wp"], np.ones(len(q["wp"]))] for j, q in enumerate(S) if j != i]) if len(S) > 1 else np.c_[s["wp"], np.ones(len(r))]
            Cb = np.linalg.lstsq(Xo, others, rcond=None)[0]
            k = np.ones(25) / 25; sm = np.stack([np.convolve(r[:, a], k, mode="same") for a in range(3)], 1)   # slowly varying part (oracle)
            v = [rechain(s, np.zeros_like(r)), rechain(s, r * [0, 1, 0]), rechain(s, r * [1, 0, 1]), rechain(s, r), rechain(s, np.tile(r.mean(0), (len(r), 1))),
                 rechain(s, np.tile(others.mean(0), (len(r), 1))), rechain(s, np.c_[s["wp"], np.ones(len(r))] @ Cb), rechain(s, sm)]
            rows.append(v)
            print("%-24s %8.4f %8.4f %8.4f   %6.3f %6.3f %6.3f |      %7.2f %7.2f %7.2f %7.2f %7.2f %9.2f %9.2f %8.2f" % (s["name"], *dg(r.mean(0)), *dg(r.std(0)), *v))
        print("%-24s %57s %7.2f %7.2f %7.2f %7.2f %7.2f %9.2f %9.2f %8.2f" % ("MEAN", "", *np.mean(rows, 0)))
        allr = np.concatenate([s["r"] for s in S]); allw = np.concatenate([s["wp"] for s in S])
        print("pooled mean residual deg/frame (pitch, yaw, roll): %.4f %.4f %.4f ; correlation of yaw residual with predicted yaw rate: %.3f" % (*np.degrees(allr.mean(0)), np.corrcoef(allr[:, 1], allw[:, 1])[0, 1]))
