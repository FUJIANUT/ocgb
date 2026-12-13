"""Shared pieces of the OCGB experiments: streams, baselines, metrics, detectors, statistics.

All baselines live on a frozen k-means structure fitted on the warm-up prefix and expose
one interface:

    step(x)  -> dict(err, miss, action, cell, sat)   process one stream point
    query(x) -> "accept" | "defer" | "abstain"       action for a point, no state change
    balls(level) -> (centers, radii)                 deployed balls at level "alpha" or "beta"

`err` is the ledger error of the assigned cell (truncated score above the multiplier in
force), `miss` the set-level miss (point outside the union of the level-alpha balls),
`sat` whether the multiplier used for `err` was at or above the truncation level B.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

ACTIONS = ("accept", "defer", "abstain")


# ------------------------------------------------------------------ streams
def make_stream(T, d, K=6, shift_comp=0, shift_mag=3.0, t_star=None, ramp=2000, seed=1,
                kind="mean"):
    """K-component Gaussian mixture in R^d with a localized drift of component `shift_comp`.

    kind="mean": the component's mean moves by shift_mag standard deviations along a random
    direction, linearly over `ramp` rounds starting at t_star (default T//2).
    kind="var":  the component's standard deviation grows by the factor 1 + shift_mag/3.
    shift_mag=0 gives a stationary stream with the same mixture and the same random draws.
    """
    rng = np.random.default_rng(seed)
    t_star = t_star or T // 2
    means = rng.uniform(-8, 8, size=(K, d))
    stds = rng.uniform(0.6, 1.4, size=K)
    direction = rng.standard_normal(d)
    direction /= np.linalg.norm(direction)
    comps = rng.integers(0, K, size=T)
    X = np.empty((T, d))
    for t in range(T):
        k = comps[t]
        mu, sd = means[k].copy(), stds[k]
        if k == shift_comp and t >= t_star:
            frac = min(1.0, (t - t_star) / ramp)
            if kind == "mean":
                mu = mu + frac * shift_mag * sd * direction
            else:
                sd = sd * (1 + frac * shift_mag / 3.0)
        X[t] = mu + sd * rng.standard_normal(d)
    return X, comps, means, stds, t_star


def stream_truth(seed, d, kind, means, stds, K=6, shift_mag=3.0):
    """Location of the drifting component before and after the drift."""
    rng = np.random.default_rng(seed)
    rng.uniform(-8, 8, size=(K, d))
    rng.uniform(0.6, 1.4, size=K)
    direction = rng.standard_normal(d)
    direction /= np.linalg.norm(direction)
    old_mu = means[0]
    if kind == "mean":
        new_mu, r_truth = old_mu + shift_mag * stds[0] * direction, stds[0]
    else:
        new_mu, r_truth = old_mu, (1 + shift_mag / 3.0) * stds[0]
    return {"old_mu": old_mu, "new_mu": new_mu, "r_truth": float(r_truth), "direction": direction}


def component_params_at(t, t_star, ramp, kind, means, stds, direction, shift_mag=3.0, drift=True):
    """Means and standard deviations of all components at round t."""
    means_t, stds_t = means.copy(), stds.copy()
    if drift and t >= t_star:
        frac = min(1.0, (t - t_star) / ramp)
        if kind == "mean":
            means_t[0] = means[0] + frac * shift_mag * stds[0] * direction
        else:
            stds_t[0] = stds[0] * (1 + frac * shift_mag / 3.0)
    return means_t, stds_t


def near_path(x, old_mu, new_mu, r):
    """Whether x lies within 3r of the segment from old_mu to new_mu."""
    seg = new_mu - old_mu
    L2 = max(np.dot(seg, seg), 1e-12)
    tproj = np.clip(np.dot(x - old_mu, seg) / L2, 0, 1)
    return bool(np.linalg.norm(x - (old_mu + tproj * seg)) <= 3.0 * r)


# ------------------------------------------------------------------ metrics
def mc_union_log10_volume(centers, radii, rng, n=4000):
    """Monte-Carlo estimate of log10 vol(union of balls): sample from the volume-weighted
    mixture of the balls and weight each sample by the inverse of its multiplicity."""
    centers = np.asarray(centers, float)
    radii = np.asarray(radii, float)
    keep = radii > 0
    centers, radii = centers[keep], radii[keep]
    if len(radii) == 0:
        return float("-inf")
    d = centers.shape[1]
    logv = d * np.log(radii)
    w = np.exp(logv - logv.max())
    w /= w.sum()
    idx = rng.choice(len(radii), size=n, p=w)
    u = rng.random(n) ** (1.0 / d)
    dirs = rng.standard_normal((n, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pts = centers[idx] + (u * radii[idx])[:, None] * dirs
    mult = (np.linalg.norm(pts[:, None, :] - centers[None], axis=2) <= radii[None]).sum(1)
    log_vd = (d / 2) * math.log(math.pi) - math.lgamma(d / 2 + 1)
    log_total = math.log(np.exp(logv - logv.max()).sum()) + logv.max() + log_vd
    return (log_total + math.log(np.mean(1.0 / np.maximum(mult, 1)))) / math.log(10)


def union_volume(centers, radii, rng, n=4000):
    """log10 union volume, or None when no ball has a positive radius."""
    v = mc_union_log10_volume(centers, radii, rng, n=n)
    return None if not np.isfinite(v) else float(v)


def auc(scores_pos, scores_neg):
    """Probability that a positive scores above a negative (ties count one half)."""
    if not len(scores_pos) or not len(scores_neg):
        return float("nan")
    wins = ties = 0
    for p in scores_pos:
        for q in scores_neg:
            wins += p > q
            ties += p == q
    return (wins + 0.5 * ties) / (len(scores_pos) * len(scores_neg))


def to_jsonable(obj):
    """Recursively convert to strict JSON types (NaN and infinities become None)."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, deque, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def action_fractions(codes):
    """Fractions [accept, defer, abstain] of an integer-coded action array (0, 1, 2)."""
    codes = np.asarray(codes)
    if codes.size == 0:
        return [None, None, None]
    return [float(np.mean(codes == i)) for i in range(3)]


def cov(errors):
    """Coverage = 1 - mean error, or None on an empty selection."""
    errors = np.asarray(errors)
    return None if errors.size == 0 else round(1.0 - float(errors.mean()), 5)


# ------------------------------------------------------------------ frozen k-means structure
def kmeans(X, K, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), K, replace=False)].copy()
    for _ in range(iters):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        for k in range(K):
            if (lab == k).any():
                C[k] = X[lab == k].mean(0)
    lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    sig = np.array([max(np.median(np.linalg.norm(X[lab == k] - C[k], axis=1)), 1e-3)
                    if (lab == k).any() else 1e-3 for k in range(K)])
    return C, sig


def warm_scores(X_warm, C, sig, B):
    """Truncated warm-up scores of every cell."""
    lab = ((X_warm[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    return [np.minimum(np.linalg.norm(X_warm[lab == k] - C[k], axis=1) / sig[k], B)
            for k in range(len(C))]


class _Frozen:
    """Common geometry and three-way logic of the frozen-structure baselines."""

    def __init__(self, C, sig, B):
        self.C, self.sig, self.B = np.asarray(C, float), np.asarray(sig, float), float(B)

    def _mult(self, level):
        """Per-cell multipliers at the given level (array of length K)."""
        raise NotImplementedError

    def _flags(self, dist):
        in_c = bool(np.any(dist <= np.maximum(self._mult("alpha"), 0.0)))
        in_a = bool(np.any(dist <= np.maximum(self._mult("beta"), 0.0)))
        return in_c, in_a

    @staticmethod
    def _action(in_c, in_a):
        return "accept" if in_a else ("defer" if in_c else "abstain")

    def query(self, x):
        dist = np.linalg.norm(np.asarray(x, float) - self.C, axis=1) / self.sig
        return self._action(*self._flags(dist))

    def balls(self, level="alpha"):
        return self.C, np.maximum(self._mult(level), 0.0) * self.sig


class FrozenBaseline(_Frozen):
    """mode "global": one ACI multiplier shared by all cells; "perball": one ACI tracker per
    cell; "static": fixed warm-up quantile per cell (split conformal, no adaptation)."""

    def __init__(self, C, sig, alpha, eta, B, mode, warm, beta=0.30):
        super().__init__(C, sig, B)
        self.a, self.b, self.eta, self.mode = alpha, beta, eta, mode
        K = len(self.C)
        pooled = np.concatenate([s for s in warm if len(s)])
        if mode == "global":
            self.theta = np.array([np.quantile(pooled, 1 - alpha)])
            self.theta_b = np.array([np.quantile(pooled, 1 - beta)])
        else:
            self.theta = np.array([np.quantile(warm[k], 1 - alpha) if len(warm[k]) else 1.5
                                   for k in range(K)])
            self.theta_b = np.array([np.quantile(warm[k], 1 - beta) if len(warm[k]) else 1.0
                                     for k in range(K)])

    def _mult(self, level):
        th = self.theta if level == "alpha" else self.theta_b
        return np.repeat(th, len(self.C)) if self.mode == "global" else th

    def step(self, x):
        dist = np.linalg.norm(x - self.C, axis=1) / self.sig
        k = int(dist.argmin())
        s = min(dist[k], self.B)
        in_c, in_a = self._flags(dist)
        j = 0 if self.mode == "global" else k
        th, thb = self.theta[j], self.theta_b[j]
        err = 1 if s > th else 0
        err_b = 1 if s > thb else 0
        if self.mode != "static":
            self.theta[j] += self.eta * (err - self.a)
            self.theta_b[j] += self.eta * (err_b - self.b)
        return {"err": err, "miss": not in_c, "action": self._action(in_c, in_a), "cell": k,
                "sat": bool(th >= self.B)}


class NexCP(_Frozen):
    """Nonexchangeable conformal prediction (Barber et al., 2023) with one global multiplier:
    the (1 - level) quantile of the weighted empirical distribution of the last `win` scores,
    with weight rho**age on a past score (age 1 for the newest) and weight 1 on the test point
    at +infinity; a quantile at +infinity is the truncation level B."""

    def __init__(self, C, sig, alpha, B, rho=0.995, win=1000, beta=0.30):
        super().__init__(C, sig, B)
        self.a, self.b, self.rho, self.win = alpha, beta, rho, win
        self.scores = deque(maxlen=win)
        self._q = (self.B, self.B)

    def _wq(self):
        if not self.scores:
            return self.B, self.B
        s = np.array(self.scores)
        w = self.rho ** np.arange(len(s), 0, -1)             # newest score: age 1
        order = np.argsort(s)
        cw = np.cumsum(w[order]) / (w.sum() + 1.0)           # the test point carries weight 1
        out = []
        for lev in (self.a, self.b):
            idx = int(np.searchsorted(cw, 1 - lev))
            out.append(float(s[order[idx]]) if idx < len(s) else self.B)
        return tuple(out)

    def _mult(self, level):
        return np.repeat(self._q[0] if level == "alpha" else self._q[1], len(self.C))

    def step(self, x):
        dist = np.linalg.norm(x - self.C, axis=1) / self.sig
        k = int(dist.argmin())
        s = min(dist[k], self.B)
        in_c, in_a = self._flags(dist)
        r = self._q[0]
        err = 1 if s > r else 0
        self.scores.append(s)
        self._q = self._wq()
        return {"err": err, "miss": not in_c, "action": self._action(in_c, in_a), "cell": k,
                "sat": bool(r >= self.B)}


class DtACI(_Frozen):
    """Dynamically tuned ACI (Gibbs and Candes, 2024, Algorithm 2) in threshold form, with one
    global multiplier. Expert i tracks the threshold theta_i with step size etas[i] and its own
    error 1{s > theta_i}. The experts are aggregated by exponential weights on the pinball loss
    of the scores rescaled to [0, 1], with the fixed-share mixing step; the learning rate and
    the mixing rate are those recommended there for intervals of length `interval`. The
    deployed multiplier is the weighted average of the experts."""

    def __init__(self, C, sig, alpha, B, warm, etas=(0.005, 0.02, 0.08, 0.16), interval=500,
                 beta=0.30):
        super().__init__(C, sig, B)
        pooled = np.concatenate([s for s in warm if len(s)])
        self.etas = np.asarray(etas, float)
        k = len(self.etas)
        self.mix = 1.0 / (2 * interval)
        self.lev = {"alpha": alpha, "beta": beta}
        self.lr = {key: math.sqrt(3.0 / interval) * math.sqrt((math.log(k * interval) + 2.0)
                                                              / ((1 - a) ** 2 * a ** 2))
                   for key, a in self.lev.items()}
        self.theta = {key: np.full(k, np.quantile(pooled, 1 - a), float) for key, a in self.lev.items()}
        self.w = {key: np.ones(k) / k for key in self.lev}

    def _agg(self, level):
        return float(np.dot(self.w[level], self.theta[level]))

    def _mult(self, level):
        return np.repeat(self._agg(level), len(self.C))

    def step(self, x):
        dist = np.linalg.norm(x - self.C, axis=1) / self.sig
        k = int(dist.argmin())
        s = min(dist[k], self.B)
        in_c, in_a = self._flags(dist)
        out_err, sat = 0, False
        for level, a in self.lev.items():
            agg = self._agg(level)                           # deployed multiplier of this round
            if level == "alpha":
                out_err, sat = (1 if s > agg else 0), bool(agg >= self.B)
            th = self.theta[level]
            u = (s - th) / self.B                            # scores rescaled to [0, 1]
            losses = np.where(u > 0, (1 - a) * u, -a * u)    # pinball loss at level 1 - a
            wbar = self.w[level] * np.exp(-self.lr[level] * losses)
            w_new = (1 - self.mix) * wbar + wbar.sum() * self.mix / len(wbar)
            self.w[level] = w_new / w_new.sum()
            self.theta[level] = th + self.etas * ((s > th).astype(float) - a)   # own errors
        return {"err": out_err, "miss": not in_c, "action": self._action(in_c, in_a), "cell": k,
                "sat": sat}


BASELINES = ("global", "perball", "static", "nexcp", "dtaci")


def make_baselines(X_warm, p, seed, K=8, which=BASELINES):
    """Frozen k-means structure on the warm-up prefix and the requested baselines."""
    K = max(1, min(K, len(X_warm) // 50))
    C, sig = kmeans(X_warm, K=K, seed=seed)
    warm = warm_scores(X_warm, C, sig, p.B)
    out = {}
    for name in which:
        if name in ("global", "perball", "static"):
            out[name] = FrozenBaseline(C, sig, p.alpha, p.eta, p.B, name, warm, beta=p.beta)
        elif name == "nexcp":
            out[name] = NexCP(C, sig, p.alpha, p.B, beta=p.beta)
        elif name == "dtaci":
            out[name] = DtACI(C, sig, p.alpha, p.B, warm, beta=p.beta)
        else:
            raise ValueError(name)
    return out, C, sig


def ocgb_balls(model, level="alpha"):
    """Centres and absolute radii of the alive OCGB balls at the given level."""
    alive = [b for b in model.balls.values() if b.alive]
    C = np.asarray([b.center for b in alive], float).reshape(len(alive), model.dim)
    th = np.asarray([b.theta if level == "alpha" else b.theta_beta for b in alive], float)
    return C, np.maximum(th, 0.0) * np.asarray([b.sigma for b in alive], float)


def apply_overrides(p, overrides):
    """Set OCGBParams fields from a dict; unknown names are an error."""
    for k, v in (overrides or {}).items():
        if not hasattr(p, k):
            raise AttributeError(f"unknown OCGB parameter: {k}")
        setattr(p, k, tuple(v) if isinstance(v, list) else v)
    return p


def event_locations(model, event):
    """Centres associated with a structural event (new balls, or the ball that died)."""
    _, kind, info = event
    if kind == "split":
        return [model.balls[k].center for k in info["kids"]]
    if kind == "merge":
        return [model.balls[info["into"]].center]
    if kind in ("birth", "D1", "D2", "decay"):
        return [model.balls[info["bid"]].center]
    return []


# ------------------------------------------------------------------ change detectors
try:
    import river
    from river import drift as _river_drift
    DETECTOR_INFO = {"library": "river", "version": river.__version__,
                     "adwin": "ADWIN(delta=0.002) (library defaults)",
                     "kswin": "KSWIN(alpha=0.005, window_size=100, stat_size=30)",
                     "input": "nearest-cell truncated score of the frozen k-means structure, divided by B"}
except Exception:                                             # river is optional
    _river_drift = None
    DETECTOR_INFO = {"library": None}


class _Detectors:
    def __init__(self, n_cells, seed):
        self.adwin = _river_drift.ADWIN()
        self.kswin = _river_drift.KSWIN(alpha=0.005, window_size=100, stat_size=30, seed=seed)
        self.cells = [_river_drift.ADWIN() for _ in range(n_cells)]

    def update(self, score01, cell):
        self.adwin.update(score01)
        self.kswin.update(score01)
        c = self.cells[cell]
        c.update(score01)
        return {"adwin": bool(self.adwin.drift_detected), "kswin": bool(self.kswin.drift_detected),
                "adwin_cell": bool(c.drift_detected)}


def make_detectors(n_cells, seed):
    """Global ADWIN and KSWIN plus one ADWIN per cell; None when river is unavailable."""
    return None if _river_drift is None else _Detectors(n_cells, seed)


# ------------------------------------------------------------------ statistics
def mean_ci(values, level=0.95):
    """Mean, half-width of the two-sided t interval, and sample size (None/NaN ignored)."""
    from scipy import stats
    v = np.asarray([x for x in values if x is not None], float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return float(v[0]), 0.0, 1
    h = float(stats.t.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / math.sqrt(n))
    return float(v.mean()), h, n


def paired_wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank test on paired samples."""
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    out = {"n": int(len(d)), "median_diff": float(np.median(d)) if len(d) else None,
           "mean_diff": float(np.mean(d)) if len(d) else None, "p": None}
    if len(d) >= 6 and np.any(d != 0):
        out["p"] = float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    return out


def holm(pvals):
    """Holm step-down adjustment; None entries are passed through and not counted."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    m = len(idx)
    out = [None] * len(pvals)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: pvals[i])):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        out[i] = running
    return out
