"""Checks of the frozen-partition baselines (exp_common.py).

Run: python tests/test_baselines.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from exp_common import DtACI, FrozenBaseline, NexCP, kmeans, warm_scores  # noqa: E402

ALPHA, BETA, B, ETA = 0.10, 0.30, 3.0, 0.02


def setup(seed=0, d=2, K=4, n_warm=1000):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_warm, d))
    C, sig = kmeans(X, K=K, seed=seed)
    return rng, C, sig, warm_scores(X, C, sig, B)


def test_dtaci_own_errors():
    rng, C, sig, warm = setup()
    m = DtACI(C, sig, ALPHA, B, warm)
    m.theta["alpha"] = np.array([0.5, 1.0, 1.5, 2.0])
    m.theta["beta"] = np.array([0.2, 0.4, 0.6, 0.8])
    x = C[0] + np.array([1.2 * sig[0], 0.0])                 # a point at normalized distance 1.2
    dist = np.linalg.norm(x - C, axis=1) / sig
    s = min(dist.min(), B)
    th_a, th_b = m.theta["alpha"].copy(), m.theta["beta"].copy()
    m.step(x)
    exp_a = th_a + m.etas * ((s > th_a).astype(float) - ALPHA)
    exp_b = th_b + m.etas * ((s > th_b).astype(float) - BETA)
    assert np.allclose(m.theta["alpha"], exp_a), "each expert must use its own error (alpha level)"
    assert np.allclose(m.theta["beta"], exp_b), "each expert must use its own error (beta level)"
    assert len(set((s > th_a).tolist())) == 2, "the test point must separate the experts"
    for key in ("alpha", "beta"):
        w = m.w[key]
        assert np.all(w > 0) and abs(w.sum() - 1) < 1e-12
    print("dtaci: experts use their own errors; weights are a probability vector: ok")


def test_dtaci_learning_rate():
    rng, C, sig, warm = setup()
    m = DtACI(C, sig, ALPHA, B, warm, interval=500)
    k = len(m.etas)
    want = math.sqrt(3 / 500) * math.sqrt((math.log(k * 500) + 2) / ((1 - ALPHA) ** 2 * ALPHA ** 2))
    assert abs(m.lr["alpha"] - want) < 1e-12 and abs(m.mix - 1 / 1000) < 1e-15
    print(f"dtaci: learning rate {m.lr['alpha']:.3f} (alpha level), mixing rate {m.mix}: ok")


def test_long_run(cls_name):
    rng, C, sig, warm = setup(seed=1)
    if cls_name == "dtaci":
        m = DtACI(C, sig, ALPHA, B, warm)
    elif cls_name == "nexcp":
        m = NexCP(C, sig, ALPHA, B)
    else:
        m = FrozenBaseline(C, sig, ALPHA, ETA, B, "global", warm)
    n = 20000
    errs = np.empty(n)
    th0 = float(m.theta[0]) if cls_name == "global" else None
    for t in range(n):
        errs[t] = m.step(rng.standard_normal(2))["err"]
    mis = errs.mean()
    tol = 0.01 if cls_name != "nexcp" else 0.02
    assert abs(mis - ALPHA) < tol, (cls_name, mis)
    if cls_name == "global":                                  # ledger identity of the recursion
        assert abs((errs - ALPHA).sum() - (float(m.theta[0]) - th0) / ETA) < 1e-6
    print(f"{cls_name}: long-run miscoverage on an i.i.d. stream {mis:.4f}: ok")


def test_nexcp_point_mass():
    rng, C, sig, warm = setup()
    m = NexCP(C, sig, ALPHA, B)
    for _ in range(5):                                        # too few scores for a finite quantile
        m.step(rng.standard_normal(2))
    assert m._q[0] == B, "with few scores the weighted quantile is +infinity, i.e. B"
    for _ in range(3000):
        m.step(rng.standard_normal(2))
    s = np.array(m.scores)
    w = m.rho ** np.arange(len(s), 0, -1)
    order = np.argsort(s)
    cw = np.cumsum(w[order]) / (w.sum() + 1.0)
    q = s[order[int(np.searchsorted(cw, 1 - ALPHA))]]
    assert abs(m._q[0] - q) < 1e-12
    print("nexcp: weighted quantile with the test-point mass: ok")


if __name__ == "__main__":
    test_dtaci_own_errors()
    test_dtaci_learning_rate()
    for name in ("global", "dtaci", "nexcp"):
        test_long_run(name)
    test_nexcp_point_mass()
    print("ALL BASELINE CHECKS PASSED")
