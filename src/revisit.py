# -*- coding: utf-8 -*-
"""Which revisit edges enter the final pose graph.
A revisit whose frame demonstrably shows the current view (win_pcons >= thr: share of the current frame's points that land in the
revisited frame and agree with its predicted depth) is kept without a vote; the others go through the rotation vote (GNC, truncated
least squares) started from the trajectory already corrected by the verified ones.  Caches without win_pcons behave as before."""
import numpy as np
import pose_graph as pg


def position_edges(z):
    return {(int(z["win_idx"][t, k]), int(t)) for t, k in zip(*np.nonzero(z["win_loop_pos"]))} if "win_loop_pos" in z else set()


def sigma_fn(pos):
    """Position-proposed revisits constrain rotation only."""
    return lambda j, t, rel, gap, conf: (0.01, (0.02 + 0.05 * float(np.linalg.norm(rel[:3, 3]))) * (50.0 if (j, t) in pos else 1.0))


def vote(z, x, init, forced=frozenset(), min_gap=150, prob=0.99):
    import gtsam
    graph = gtsam.NonlinearFactorGraph(); values = gtsam.Values()
    for t in range(len(x)):
        values.insert(t, gtsam.Pose3(init[t]))
    graph.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(np.eye(4)), gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
    inl, far, far_jt = [0], [], []
    for j, t, rel, gap, conf in pg.edges_of(z, x):
        ts = (0.02 + 0.05 * float(np.linalg.norm(rel[:3, 3]))) * (50.0 if gap >= min_gap else 1.0)
        graph.add(gtsam.BetweenFactorPose3(j, t, gtsam.Pose3(rel), gtsam.noiseModel.Diagonal.Sigmas(np.array([0.01, 0.01, 0.01, ts, ts, ts]))))
        if gap >= min_gap and (j, t) not in forced:
            far.append(graph.size() - 1); far_jt.append((j, t))
        else:
            inl.append(graph.size() - 1)
    if not far:
        return set(forced)
    params = gtsam.GncLMParams(); params.setKnownInliers(inl); params.setLossType(gtsam.GncLossType.TLS)
    opt = gtsam.GncLMOptimizer(graph, values, params); opt.setInlierCostThresholdsAtProbability(prob)
    opt.optimize(); w = np.asarray(opt.getWeights())
    return set(forced) | {jt for jt, i in zip(far_jt, far) if w[i] > 0.5}


def select(z, x, noloop, thr=0.3, min_gap=150, info=None):
    """Returns (kept set, sigma function) for pg.pose_graph(..., sigma_fn=, keep=lambda j, t: (j, t) in kept)."""
    pos = position_edges(z); fn = sigma_fn(pos)
    ver = set()
    if "win_pcons" in z and thr > 0:
        cons = {(int(z["win_idx"][t, k]), int(t)): float(np.nan_to_num(z["win_pcons"][t, k])) for t, k in zip(*np.nonzero(z["win_loop"]))}
        ver = {(j, t) for j, t, rel, gap, conf in pg.edges_of(z, x) if gap >= min_gap and cons.get((j, t), 0.0) >= thr}
    init = pg.pose_graph(z, x, pg.average_init(z, x), sigma_fn=fn, keep=lambda j, t: (j, t) in ver)[0] if ver else noloop
    kept = vote(z, x, init, ver, min_gap)
    if info is not None:
        info.update(verified=len(ver), kept=len(kept))
    return kept, fn
