# -*- coding: utf-8 -*-
"""Scale of each window (log units) and trajectory error.

Every window is predicted in its own arbitrary units.  Two causal cues give its scale x_t:
  delta_t   chain increment: ratio of the depth of the frames shared with the previous window
  o_t       metric observation: ratio between a single-image metric depth of the current frame and the window's depth
fuse() blends them,  x_t = (x_{t-1} + delta_t) + k_t (o_t - x_{t-1} - delta_t),  with the gain k_t of a 1-D Kalman filter
(kalman_gains).  This scale fusion is the baseline of the project, not one of its contributions.
"""
import numpy as np



def umeyama(src, dst, with_scale=True):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    c = (D * np.diag(S)).sum() / (xs ** 2).sum() * len(src) if with_scale else 1.0
    return c, R, mu_d - c * R @ mu_s


def ate(pred, gt, with_scale):
    c, R, t = umeyama(pred, gt, with_scale)
    return float(np.sqrt((((c * (R @ pred.T).T + t) - gt) ** 2).sum(1).mean()))


def integrate(rel_R, rel_t, x):
    T = len(x)
    pose = np.eye(4)
    centers = np.zeros((T, 3))
    for t in range(1, T):
        step = np.eye(4)
        step[:3, :3] = rel_R[t]
        step[:3, 3] = rel_t[t] * np.exp(x[t])
        pose = pose @ step
        centers[t] = pose[:3, 3]
    return centers


def fill(v):
    v = v.copy()
    ok = np.isfinite(v)
    if not ok.any():
        return v
    idx = np.arange(len(v))
    v[~ok] = np.interp(idx[~ok], idx[ok], v[ok])
    return v


def rolling_median(v, k):
    out = np.full(len(v), np.nan)
    for t in range(len(v)):
        w = v[max(0, t - k + 1):t + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[t] = np.median(w)
    return out


def fuse(delta, o, gain_fn):
    T = len(o)
    x = np.zeros(T)
    gains = np.zeros(T)
    x[0] = o[0]
    for t in range(1, T):
        xc = x[t - 1] + delta[t]
        g = gain_fn(t) if np.isfinite(o[t]) else 0.0
        x[t] = xc + g * (o[t] - xc)
        gains[t] = g
    return x, gains


def kalman_gains(delta, o, shared_med, n_shared, hist=50):
    """Gains of a 1-D Kalman filter with noise levels estimated causally: Q (chain increment) from the disagreement
    between the frames shared by two consecutive windows, R (metric observation) from the residual
    (o_t - o_{t-1}) - delta_t, whose variance is 2R + Q."""
    T = len(o)
    q_inst = np.nanvar(shared_med, axis=1) / np.maximum(n_shared, 1)
    q_inst[~np.isfinite(q_inst)] = np.nan
    d = np.full(T, np.nan)
    d[1:] = (o[1:] - o[:-1]) - delta[1:]
    P = 0.01
    gains = np.zeros(T)
    for t in range(1, T):
        qs = q_inst[max(1, t - hist):t + 1]
        Q = max(np.nanmean(qs) if np.isfinite(qs).any() else 1e-6, 1e-8)
        ds = d[max(1, t - hist):t + 1]
        ds = ds[np.isfinite(ds)]
        R = max((np.var(ds) - Q) / 2, 1e-6) if len(ds) >= 8 else 0.01
        P = P + Q
        g = P / (P + R)
        P = (1 - g) * P
        gains[t] = g
    return gains
