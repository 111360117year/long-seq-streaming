# -*- coding: utf-8 -*-
"""Pose graph over the relative poses every window provides (CPU, needs gtsam).

Each window gives a relative pose from the current frame to every other frame it holds; translations are multiplied by
that window's scale.  average_init() is the causal trajectory (every window frame proposes a pose for the new frame),
pose_graph() optimises all edges after the sequence ends, pose_graph_gnc() does the same with graduated non-convexity.
Set USE_LOOPS = False to leave the revisit edges out.
"""
import numpy as np

from scale_fusion import ate, fill  # noqa: F401  (re-exported for the scripts that use this module)


def to44(e):
    m = np.eye(4)
    m[:3, :4] = e
    return m


USE_LOOPS = True


def edges_of(z, x):
    """Yield (j, t, rel 4x4 [camera t in camera j, scaled], gap, conf) for every window edge."""
    T = len(x)
    has_loop = "win_loop" in z
    for t in range(1, T):
        idx = z["win_idx"][t]
        n = int((idx >= 0).sum())
        if has_loop and z["win_loop"][t, :n].any():
            lp = z["win_loop"][t, :n]
            ref = np.median(z["win_conf"][t, :n][~lp])
            skip = {k for k in range(n) if lp[k] and (not USE_LOOPS or z["win_conf"][t, k] < 0.6 * ref)}
        else:
            skip = ()
        Et_inv = np.linalg.inv(to44(z["win_extr"][t, n - 1]))
        s = float(np.exp(x[t]))
        for k in range(n - 1):
            if k in skip:
                continue
            rel = to44(z["win_extr"][t, k]) @ Et_inv
            rel[:3, 3] *= s
            yield int(idx[k]), t, rel, t - int(idx[k]), float(z["win_conf"][t, k])


def chain_poses(z, x):
    T = len(x)
    c2w = np.tile(np.eye(4), (T, 1, 1))
    for j, t, rel, gap, _ in edges_of(z, x):
        if gap == 1:
            c2w[t] = c2w[j] @ rel
    return c2w


def average_init(z, x):
    """Causal initialisation: every window frame proposes a pose for t; average them (as the cache script does)."""
    T = len(x)
    c2w = np.tile(np.eye(4), (T, 1, 1))
    cands, cur = [], 1
    def flush(t):
        if not cands:
            return
        M = sum(c[:3, :3] for c in cands)
        U, _, Vt = np.linalg.svd(M)
        c2w[t, :3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        P = np.stack([c[:3, 3] for c in cands])
        c2w[t, :3, 3] = np.median(P, axis=0) if len(P) >= 3 else P.mean(0)
    for j, t, rel, gap, _ in edges_of(z, x):
        if t != cur:
            flush(cur); cands, cur = [], t
        cands.append(c2w[j] @ rel)
    flush(cur)
    return c2w


def pose_graph(z, x, init, rot_sigma=0.01, trans_rel=0.05, trans_floor=0.02, huber=1.345, sigma_fn=None, keep=None, min_gap=150):
    import gtsam
    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    T = len(x)
    for t in range(T):
        values.insert(t, gtsam.Pose3(init[t]))
    graph.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(np.eye(4)), gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
    n_edges = 0
    for j, t, rel, gap, conf in edges_of(z, x):
        if keep is not None and gap >= min_gap and not keep(j, t):
            continue
        tn = float(np.linalg.norm(rel[:3, 3]))
        rs, ts = (rot_sigma, trans_floor + trans_rel * tn) if sigma_fn is None else sigma_fn(j, t, rel, gap, conf)
        base = gtsam.noiseModel.Diagonal.Sigmas(np.array([rs, rs, rs, ts, ts, ts]))
        noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(huber), base)
        graph.add(gtsam.BetweenFactorPose3(j, t, gtsam.Pose3(rel), noise))
        n_edges += 1
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(25)
    params.setRelativeErrorTol(1e-4)
    result = gtsam.LevenbergMarquardtOptimizer(graph, values, params).optimize()
    return np.stack([result.atPose3(t).matrix() for t in range(T)]), n_edges


def pose_graph_gnc(z, x, init, min_gap=150, prob=0.99, keep=None, far_scale=1.0, far_trans=None, near_scale=1.0, kept_out=None):
    """Same graph, solved with graduated non-convexity (truncated least squares): sequential edges are known inliers,
    every revisit edge (gap >= min_gap) gets a weight in [0, 1] and wrong ones end at 0. `keep(j, t)` can drop edges first.
    Returns poses, number of revisit edges, number kept (weight > 0.5)."""
    import gtsam
    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    T = len(x)
    for t in range(T):
        values.insert(t, gtsam.Pose3(init[t]))
    graph.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(np.eye(4)), gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
    inl, far, far_jt = [0], [], []
    for j, t, rel, gap, conf in edges_of(z, x):
        if gap >= min_gap and keep is not None and not keep(j, t):
            continue
        tn = float(np.linalg.norm(rel[:3, 3]))
        ts = 0.02 + 0.05 * tn
        rs = 0.01 * near_scale; ts *= near_scale
        if gap >= min_gap:
            rs, ts = 0.01 * far_scale, ts / near_scale * far_scale * (far_trans(j, t) if far_trans else 1.0)
            far_jt.append((j, t))
        graph.add(gtsam.BetweenFactorPose3(j, t, gtsam.Pose3(rel), gtsam.noiseModel.Diagonal.Sigmas(np.array([rs, rs, rs, ts, ts, ts]))))
        (far if gap >= min_gap else inl).append(graph.size() - 1)
    params = gtsam.GncLMParams()
    params.setKnownInliers(inl)
    params.setLossType(gtsam.GncLossType.TLS)
    opt = gtsam.GncLMOptimizer(graph, values, params)
    opt.setInlierCostThresholdsAtProbability(prob)
    result = opt.optimize()
    w = np.asarray(opt.getWeights())
    if kept_out is not None:
        kept_out.update(jt for jt, i in zip(far_jt, far) if w[i] > 0.5)
    return np.stack([result.atPose3(t).matrix() for t in range(T)]), len(far), int((w[far] > 0.5).sum()) if far else 0
