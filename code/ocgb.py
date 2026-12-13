"""OCGB: Online Conformal Granular Balls (reference implementation).

A streaming granular-ball model whose radii are online conformal quantiles.

  DR1  frozen geometry and lineage routing (routing forest; merges via a union-find map)
  DR2  dwell L and cooldown T_cool, both in the ball's own assignment rounds
  DR3  split trigger from disjoint design/statistics windows (quantile and compactness channels)
  DR4  merge trigger from window quantiles with a hysteresis rehearsal
  DR5  inheritance admission through the gates GEO, PA, NS, RP (mass sufficiency is a
       precondition of every split); children that fail a gate start cold
  DR6  two death channels: D1 (inflation, in-place rescaled successor) and D2
       (frozen-snapshot e-process with a Ville threshold)
  DR7  saturation alarm forces a structural review
  DR8  evidence-gated birth when a point saturates every alive ball
  DR9  fixed step size eta
  DR10 slice-budget governor: a token bucket charges every event that changes the partition
       (birth, split, merge); D1 rescaling is free but at least doubles the scale

Scores are truncated normalized distances; "coverage" is the per-ball ledger along the
realized assignment subsequence. Each ball carries a second tracker at level beta that
defines the accept region of the three-way rule.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------- parameters
@dataclass
class OCGBParams:
    alpha: float = 0.10          # target miscoverage
    eta: float = 0.02            # ACI step size (DR9)
    B: float = 3.0               # score truncation
    W: int = 200                 # statistics-window length; the design window has the same length
    W_min: int = 60              # minimal child mass in both windows (split precondition)
    L: int = 500                 # dwell in assignment rounds (DR2)
    T_cool: int = 300            # cooldown after a structural event (DR2)
    delta_split: float = 0.60    # quantile-channel split threshold (DR3), score units
    delta_merge: float = 0.15    # merge quantile redundancy (DR4)
    delta_c_merge: float = 1.0   # merge proximity, units of the merged scale (DR4)
    hyst: float = 0.10           # merge hysteresis margin (DR4)
    delta_c_admit: float = 2.0   # GEO gate: center shift in units of the child scale (DR5)
    rho_null_factor: float = 0.90  # compactness channel: split when the mass-weighted
                                 # child/parent scale ratio is below this factor times the
                                 # same ratio under a Gaussian null simulated for (d, W)
    w_prior: int = 100           # n0 of the inheritance weight w = W_j / (W_j + n0) (DR5)
    theta_cap_frac: float = 0.8  # theta_cap = frac * kappa_infl * B (DR5)
    kappa_infl: float = 0.95     # D1 threshold: theta >= kappa_infl * B (DR6)
    theta_cold: float = 1.5      # fixed cold-start radius
    T_cp: int = 150              # checkpoint spacing in assignment rounds (D2)
    H_cp: int = 1500             # active horizon of a checkpoint in assignment rounds
    J_max: int = 8               # number of simultaneously betting checkpoints per ball
    zeta: float = 0.15           # margin added to a frozen checkpoint radius
    zeta_p: float = 0.05         # payoff slack: alpha' = alpha + zeta_p
    lam: float = 0.5             # betting fraction when lam_grid has one entry
    lam_grid: tuple = (0.5,)     # betting fractions mixed with equal weights
    delta_kill: float = 0.05     # error budget of the D2 certificate
    split_mode: str = "calib"    # "calib": quantile + compactness channels; "purity": compactness only
    death_mode: str = "calib"    # "calib": D1 + D2; "decay": D1 + staleness decay (ablation)
    decay_stale: int = 2000      # staleness threshold of the decay ablation
    shrink_young: bool = False   # optional shrinkage of a young ball's deployed radius
    shrink_prior: int = 300      # n_s of the shrinkage weight T_b / (T_b + n_s)
    ebh_mbar: int = 128          # size of the deterministic e-BH family (birth indices < m_bar)
    delta_sat: float = 0.20      # saturation-alarm threshold (DR7)
    birth_evidence: int = 5      # number of co-located all-saturating points required for a birth
    birth_radius_factor: float = 2.0   # co-location radius, units of the median alive scale
    birth_window: int = 600      # horizon of the birth-evidence buffer (rounds)
    sigma_min: float = 1e-3
    sigma_max: float = 1e3
    check_every: int = 25        # period of the structural review (assignment rounds)
    seed: int = 0
    gate_mode: str = "full"      # DR5 admission: "full" = GEO+PA+NS+RP; "geo" = GEO only with
                                 # projection; "cold" = never inherit
    cold_mode: str = "window"    # cold start: "window" = the child's own window quantile clipped
                                 # to [0, theta_cap]; "fixed" = theta_cold
    beta: float = 0.30           # level of the accept-region tracker, beta in (alpha, 1)
    track_union: bool = True     # compute union membership (set-level miss, action) every round
    gov_mode: str = "struct"     # DR10: "struct" = births, splits, merges and the successor of a
                                 # last-ball D2 death are charged, D1 rescaling is free; "all" =
                                 # every slice-opening event is charged; "birth" = only births are
                                 # charged; "off" = no budget
    gov_capacity: float = 8.0    # token-bucket capacity K_0 (the bucket starts full)
    gov_rate: float = 3.3e-4     # refill rate rho (tokens per round); rho * (B + eta) / eta = 0.05
    gov_reserve: float = 0.0     # tokens that splits and merges must leave in the bucket
    d1_growth: float = 2.0       # a D1 successor's scale is at least d1_growth times the old scale
    delta_map: float = 0.10      # level of the e-BH drift map
    merge_scope: str = "local"   # "local": pairs containing the ball updated this round; "global": all pairs


# ---------------------------------------------------------------- structures
@dataclass
class Checkpoint:
    center: np.ndarray
    sigma: float
    r: float                 # frozen radius = window quantile + zeta
    born_rounds: int         # ball round count at the freeze
    j_global: int = 0        # ordinal of the checkpoint within its ball (never reused)
    wealth: float = 1.0      # mean of the sub-wealths over the betting grid
    wealth_grid: list = None
    active: bool = True      # still betting; a retired checkpoint keeps its wealth
    killed: bool = False     # its crossing executed a D2 death


@dataclass
class Ball:
    bid: int
    center: np.ndarray       # frozen (DR1)
    sigma: float             # frozen (DR1)
    theta: float             # level-alpha tracker
    birth_index: int         # creation index i used by the D2 weights
    birth_t: int
    theta_beta: float = 0.0  # level-beta tracker
    theta_init: float = 0.0
    alive: bool = True
    rounds: int = 0          # assignment count T_b
    last_event: int = -10**9 # ball round count at its last structural event
    buf: deque = None        # last 2W assigned points (saturating points included)
    buf_t: deque = None      # round at which each buffered point was assigned (-1 = seeded)
    buf_sat: deque = None    # whether the buffered point saturates this ball
    far_buf: deque = field(default_factory=lambda: deque(maxlen=200))  # (t, x) of saturating points
    cps: list = field(default_factory=list)   # betting checkpoints (at most J_max + 1)
    cp_counter: int = 0      # number of checkpoints laid so far
    ret_s: float = 0.0       # sum of pi_j * stopped wealth over the retired checkpoints
    ret_used: float = 0.0    # sum of pi_j over the retired checkpoints
    last_assigned: int = 0
    parent_ref: float = float("nan")  # parent's reference radius in the child's units
    err_sum: int = 0         # level-alpha ledger numerator
    err_beta_sum: int = 0    # level-beta ledger numerator
    sat_win: deque = field(default_factory=lambda: deque(maxlen=100))
    theta_ref: float = float("nan")  # window quantile at the last checkpoint
    peak_wealth: float = 0.0
    evalue: float = 1.0      # mixture e-value over the ball's checkpoints
    cold_start: bool = False
    parent: int = -1
    death_t: int = -1
    death_kind: str = ""
    inherit_info: dict = None

    def score(self, x, B):
        return min(np.linalg.norm(x - self.center) / self.sigma, B)


class _Node:
    """Routing node (DR1). A leaf holds a ball id; an internal node holds two child centers."""
    __slots__ = ("bid", "c1", "c2", "left", "right")

    def __init__(self, bid=None):
        self.bid, self.c1, self.c2, self.left, self.right = bid, None, None, None, None


# ---------------------------------------------------------------- main model
class OCGB:
    def __init__(self, p: OCGBParams, dim: int):
        if not all(0.0 <= lam <= 1.0 / (p.alpha + p.zeta_p) for lam in p.lam_grid):
            raise ValueError("betting fractions must lie in [0, 1/(alpha + zeta_p)]")
        if not (p.alpha < p.beta < 1.0):
            raise ValueError("beta must lie in (alpha, 1)")
        if p.theta_cap_frac * p.kappa_infl > 1.0:
            raise ValueError("theta_cap = theta_cap_frac * kappa_infl * B must not exceed B")
        self.p = p
        self.dim = dim
        self.rng = np.random.default_rng(p.seed)
        self.balls: dict[int, Ball] = {}
        self.ball_map: dict[int, int] = {}       # union-find for merges and successors
        self.roots: list[_Node] = []
        self.next_bid = 0
        self.n_births = 0
        self.t = 0
        self.events: list[tuple] = []            # (t, kind, info)
        self.theta_cap = p.theta_cap_frac * p.kappa_infl * p.B
        self.null_ratio = self._null_compactness_ratio()
        self.outlier_buf: deque = deque()        # (t, x) of all-saturating points
        self.last_struct_t = 0                   # round of the most recent structural event
        self.tokens = float(p.gov_capacity)
        self.gov_blocked: dict[str, int] = {}
        self.gov_spent: dict[str, float] = {}
        self.gate_log: list[dict] = []
        self._family: list[Ball] = []            # balls with creation index below m_bar
        self.beta_ratio = 1.0
        self._dirty = True
        self._ids: list[int] = []
        self._idx: dict[int, int] = {}
        self._C = np.zeros((0, dim))
        self._S = np.zeros(0)
        self._TH = np.zeros(0)
        self._THB = np.zeros(0)

    # ---------------- small helpers
    @staticmethod
    def _compactness(des):
        """Mass-weighted mean child scale after a 2-means fit, plus the fit."""
        i1 = int(np.linalg.norm(des - des[0], axis=1).argmax())
        c1 = des[i1].copy()
        c2 = des[int(np.linalg.norm(des - des[i1], axis=1).argmax())].copy()
        for _ in range(5):
            m = np.linalg.norm(des - c1, axis=1) <= np.linalg.norm(des - c2, axis=1)
            if m.all() or (~m).all():
                return None
            c1, c2 = des[m].mean(0), des[~m].mean(0)
        s1 = np.median(np.linalg.norm(des[m] - c1, axis=1))
        s2 = np.median(np.linalg.norm(des[~m] - c2, axis=1))
        w = m.mean()
        return w * s1 + (1 - w) * s2, c1, c2, m

    def _null_compactness_ratio(self, reps=20):
        """Gaussian null of the child/parent compactness ratio for this (d, W)."""
        rs = []
        for _ in range(reps):
            pts = self.rng.standard_normal((self.p.W, self.dim))
            parent = np.median(np.linalg.norm(pts - pts.mean(0), axis=1))
            c = self._compactness(pts)
            if c is not None:
                rs.append(c[0] / max(parent, 1e-12))
        return float(np.mean(rs)) if rs else 0.75

    def _window_quantile(self, pts, center, sigma):
        """(1-alpha) quantile of the truncated scores of `pts` w.r.t. (center, sigma)."""
        s = np.minimum(np.linalg.norm(np.asarray(pts) - center, axis=1) / sigma, self.p.B)
        return float(np.quantile(s, 1 - self.p.alpha))

    def _beta_ratio_of(self, b: Ball) -> float:
        if b.theta > 1e-9:
            return float(np.clip(b.theta_beta / b.theta, 0.0, 1.0))
        return self.beta_ratio

    def _find(self, bid):
        root = bid
        while self.ball_map.get(root, root) != root:
            root = self.ball_map[root]
        while self.ball_map.get(bid, bid) != root:        # path compression
            self.ball_map[bid], bid = root, self.ball_map[bid]
        return root

    def _struct(self):
        """Bookkeeping common to every structural event."""
        self.last_struct_t = self.t
        self._dirty = True

    def _rp(self, b: Ball) -> bool:
        """Routing purity: the last 2W assignments all follow the latest structural event."""
        return len(b.buf_t) == 2 * self.p.W and b.buf_t[0] > self.last_struct_t

    def _refresh(self):
        if not self._dirty:
            return
        alive = [b for b in self.balls.values() if b.alive]
        self._ids = [b.bid for b in alive]
        self._idx = {bid: i for i, bid in enumerate(self._ids)}
        self._C = np.asarray([b.center for b in alive], float).reshape(len(alive), self.dim)
        self._S = np.asarray([b.sigma for b in alive], float)
        self._TH = np.asarray([b.theta for b in alive], float)
        self._THB = np.asarray([b.theta_beta for b in alive], float)
        self._dirty = False

    def _new_ball(self, center, sigma, theta, parent=-1, cold=False, beta_ratio=None):
        th = float(np.clip(theta, 0.0, self.theta_cap))
        b = Ball(self.next_bid, np.asarray(center, float).copy(),
                 float(np.clip(sigma, self.p.sigma_min, self.p.sigma_max)), th,
                 birth_index=self.n_births, birth_t=self.t, parent=parent, cold_start=cold)
        b.theta_init = th
        b.theta_beta = th * (self.beta_ratio if beta_ratio is None else beta_ratio)
        b.buf = deque(maxlen=2 * self.p.W)
        b.buf_t = deque(maxlen=2 * self.p.W)
        b.buf_sat = deque(maxlen=2 * self.p.W)
        self.balls[b.bid] = b
        self.ball_map[b.bid] = b.bid
        if b.birth_index < self.p.ebh_mbar:
            self._family.append(b)
        self.next_bid += 1
        self.n_births += 1
        self._dirty = True
        return b

    def _seed(self, b: Ball, pts):
        """Seed a new ball's window with earlier points (not counted as assignments)."""
        for x in pts:
            x = np.asarray(x, float)
            b.buf.append(x)
            b.buf_t.append(-1)
            b.buf_sat.append(bool(np.linalg.norm(x - b.center) / b.sigma >= self.p.B))

    def init_root(self, X0):
        X0 = np.asarray(X0, float)
        c = X0.mean(axis=0)
        d = np.linalg.norm(X0 - c, axis=1)
        med = np.median(d)
        sc = d / max(med, 1e-9)
        qa = np.quantile(sc, 1 - self.p.alpha)
        qb = np.quantile(sc, 1 - self.p.beta)
        self.beta_ratio = float(np.clip(qb / qa, 0.0, 1.0)) if qa > 1e-12 else 1.0
        b = self._new_ball(c, med, qa)
        b.theta_beta = float(np.clip(qb, 0.0, b.theta))
        self.roots.append(_Node(b.bid))
        self._seed(b, X0[-2 * self.p.W:])

    # ---------------- slice-budget governor (DR10)
    def _gov_charged(self, kind) -> bool:
        m = self.p.gov_mode
        return m == "all" or (m == "struct" and kind != "D1") or (m == "birth" and kind == "birth")

    def _gov_ok(self, kind, n) -> bool:
        if not self._gov_charged(kind):
            return True
        need = n + (self.p.gov_reserve if kind in ("split", "merge") else 0.0)
        return self.tokens >= need - 1e-9

    def _gov_spend(self, kind, n):
        if self._gov_charged(kind):
            self.tokens -= n
            self.gov_spent[kind] = self.gov_spent.get(kind, 0.0) + n

    def _gov_block(self, kind):
        self.gov_blocked[kind] = self.gov_blocked.get(kind, 0) + 1

    # ---------------- routing (DR1)
    def _route(self, x, raw):
        """Lineage routing; `raw` holds the normalized distances to the cached alive balls."""
        best, bestd = None, np.inf
        for r in self.roots:
            node = r
            while node.bid is None:
                node = node.left if (np.linalg.norm(x - node.c1) <= np.linalg.norm(x - node.c2)) else node.right
            i = self._idx.get(self._find(node.bid))
            if i is not None and raw[i] < bestd:
                best, bestd = i, raw[i]
        if best is None and len(raw):
            best = int(np.argmin(raw))            # every lineage leaf is dead: nearest alive ball
        return None if best is None else self.balls[self._ids[best]]

    def _leaves_of(self, bid):
        out, stack = [], list(self.roots)
        while stack:
            n = stack.pop()
            if n.bid is not None:
                if self._find(n.bid) == bid:
                    out.append(n)
            else:
                stack.extend([n.left, n.right])
        return out

    # ---------------- structural operators
    def _try_split(self, b: Ball, forced=False):
        p = self.p
        if len(b.buf) < 2 * p.W or b.rounds - b.last_event < p.T_cool or b.rounds < p.L:
            return False
        pts = np.asarray(b.buf)
        sat = np.asarray(b.buf_sat, bool)
        sta = pts[p.W:]
        des = pts[:p.W][~sat[:p.W]]               # design points: non-saturating only
        if len(des) < 2 * p.W_min:
            return False
        # 2-means on the design window (farthest-pair initialisation, 5 Lloyd steps)
        i1 = int(np.linalg.norm(des - des[0], axis=1).argmax())
        c1, c2 = des[i1].copy(), des[int(np.linalg.norm(des - des[i1], axis=1).argmax())].copy()
        for _ in range(5):
            m = np.linalg.norm(des - c1, axis=1) <= np.linalg.norm(des - c2, axis=1)
            if m.all() or (~m).all():
                return False
            c1, c2 = des[m].mean(0), des[~m].mean(0)
        ms = np.linalg.norm(sta - c1, axis=1) <= np.linalg.norm(sta - c2, axis=1)
        md = np.linalg.norm(des - c1, axis=1) <= np.linalg.norm(des - c2, axis=1)
        sides = [(c1, sta[ms], des[md]), (c2, sta[~ms], des[~md])]
        has_ref = not math.isnan(b.theta_ref)
        theta_ref = b.theta_ref if has_ref else float("nan")
        stats = []
        for cj, staj, desj in sides:
            if len(staj) < p.W_min or len(desj) < p.W_min:      # mass sufficiency
                return False
            q = self._window_quantile(staj, b.center, b.sigma)   # parent coordinates
            sig = float(np.clip(np.median(np.linalg.norm(desj - cj, axis=1)), p.sigma_min, p.sigma_max))
            dmag = abs(q - theta_ref) if has_ref else 0.0
            stats.append((cj, staj, desj, q, dmag, sig))
        quantile_trig = (p.split_mode == "calib") and has_ref and max(s[4] for s in stats) >= p.delta_split
        n1, n2 = len(stats[0][2]), len(stats[1][2])
        wmean_sig = (n1 * stats[0][5] + n2 * stats[1][5]) / (n1 + n2)
        parent_scale = np.median(np.linalg.norm(des - des.mean(0), axis=1))
        ratio = wmean_sig / max(parent_scale, 1e-12)
        geo_trig = ratio <= p.rho_null_factor * self.null_ratio
        if not (forced or quantile_trig or geo_trig):
            return False
        leaves = self._leaves_of(b.bid)
        if not leaves:
            return False
        if not self._gov_ok("split", 2):
            self._gov_block("split")
            return False
        rp = self._rp(b)                           # evaluated before the split is executed
        r_beta = self._beta_ratio_of(b)
        kids = []
        for cj, staj, desj, qj, _, sig in stats:
            pi = b.sigma / sig
            delta = float(np.linalg.norm(cj - b.center) / sig)
            Wj = len(staj)
            w = Wj / (Wj + p.w_prior) if has_ref else 1.0
            theta_bar = w * qj + (1 - w) * theta_ref if has_ref else qj
            u = pi * theta_bar
            q_own = self._window_quantile(staj, cj, sig)
            geo = delta <= p.delta_c_admit
            pa = 0.0 <= u <= self.theta_cap
            ns = qj < p.B and theta_bar < p.B and u + delta < p.B
            if p.gate_mode == "full":
                admitted = bool(geo and pa and ns and rp)
            elif p.gate_mode == "geo":
                admitted = bool(geo)
            else:
                admitted = False
            if admitted:
                th = u
            elif p.cold_mode == "window":
                th = q_own
            else:
                th = p.theta_cold
            nb = self._new_ball(cj, sig, th, parent=b.bid, cold=not admitted, beta_ratio=r_beta)
            nb.last_event = 0
            nb.parent_ref = pi * theta_ref if has_ref else float("nan")
            nb.inherit_info = {
                "t": self.t, "parent": b.bid, "child": nb.bid, "delta": delta, "pi": float(pi),
                "q": float(qj), "theta_bar": float(theta_bar), "u": float(u), "w": float(w),
                "W_j": int(Wj), "has_ref": bool(has_ref), "geo": bool(geo), "pa": bool(pa),
                "ns": bool(ns), "rp": bool(rp), "admitted": bool(admitted),
                "theta_init": nb.theta_init, "q_own": float(q_own)}
            self.gate_log.append(nb.inherit_info)
            self._seed(nb, staj)
            kids.append(nb)
        for leaf in leaves:
            leaf.bid, leaf.c1, leaf.c2 = None, kids[0].center, kids[1].center
            leaf.left, leaf.right = _Node(kids[0].bid), _Node(kids[1].bid)
        b.alive, b.death_t, b.death_kind = False, self.t, "split"
        self._release(b)
        self.events.append((self.t, "split", {"parent": b.bid, "kids": [k.bid for k in kids],
                                              "forced": bool(forced)}))
        self._gov_spend("split", 2)
        self._struct()
        return True

    def _try_merge(self, b: Ball):
        p = self.p
        self._refresh()
        alive = [self.balls[i] for i in self._ids]
        if p.merge_scope == "global":
            pairs = ((alive[i], alive[j]) for i in range(len(alive)) for j in range(i + 1, len(alive)))
        else:
            k = next((i for i, x in enumerate(alive) if x.bid == b.bid), None)
            if k is None:
                return False
            pairs = ((alive[min(k, j)], alive[max(k, j)]) for j in range(len(alive)) if j != k)
        for a, c in pairs:
            if min(a.rounds, c.rounds) < p.L:
                # starvation-merge exception (DR2): a tiny ball may be absorbed
                if not (min(a.rounds, c.rounds) < p.W_min and max(a.rounds, c.rounds) > 3 * p.L):
                    continue
            if a.rounds - a.last_event < p.T_cool or c.rounds - c.last_event < p.T_cool:
                continue
            if len(a.buf) < p.W or len(c.buf) < p.W:
                continue
            Tm = a.rounds + c.rounds
            sig_m = (a.rounds * a.sigma + c.rounds * c.sigma) / Tm
            if np.linalg.norm(a.center - c.center) > p.delta_c_merge * sig_m:
                continue
            cm = (a.rounds * a.center + c.rounds * c.center) / Tm
            wa, wc = list(a.buf)[-p.W:], list(c.buf)[-p.W:]
            qa = self._window_quantile(wa, cm, sig_m)
            qc = self._window_quantile(wc, cm, sig_m)
            if abs(qa - qc) > p.delta_merge:
                continue
            # hysteresis rehearsal (DR4): the pooled window must not re-trigger a split
            qpool = self._window_quantile(wa + wc, cm, sig_m)
            if abs(qa - qpool) > p.delta_split - p.hyst or abs(qc - qpool) > p.delta_split - p.hyst:
                continue
            if not self._gov_ok("merge", 1):
                self._gov_block("merge")
                return False
            lam_w = a.rounds / Tm
            cand = lam_w * qa + (1 - lam_w) * qc
            admitted = bool(self._rp(a) and self._rp(c) and 0.0 <= cand <= self.theta_cap)
            if admitted:
                th = cand
            elif p.cold_mode == "window":
                th = qpool
            else:
                th = p.theta_cold
            r_beta = float(np.clip(lam_w * self._beta_ratio_of(a) + (1 - lam_w) * self._beta_ratio_of(c), 0.0, 1.0))
            mb = self._new_ball(cm, sig_m, th, parent=a.bid, cold=not admitted, beta_ratio=r_beta)
            mb.last_event = 0
            self._seed(mb, wa + wc)
            self.ball_map[a.bid] = mb.bid
            self.ball_map[c.bid] = mb.bid
            a.alive = c.alive = False
            a.death_t = c.death_t = self.t
            a.death_kind = c.death_kind = "merge"
            self._release(a)
            self._release(c)
            self.events.append((self.t, "merge", {"a": a.bid, "c": c.bid, "into": mb.bid,
                                                  "admitted": admitted}))
            self._gov_spend("merge", 1)
            self._struct()
            return True
        return False

    # ---------------- D2 checkpoints
    def _maybe_checkpoint(self, b: Ball):
        p = self.p
        if b.rounds > 0 and b.rounds % p.T_cp == 0 and len(b.buf) >= p.W:
            q = self._window_quantile(list(b.buf)[-p.W:], b.center, b.sigma)
            cp = Checkpoint(b.center.copy(), b.sigma, q + p.zeta, b.rounds, j_global=b.cp_counter)
            cp.wealth_grid = [1.0] * len(p.lam_grid)
            b.cps.append(cp)
            b.cp_counter += 1
            b.theta_ref = q
            if len(b.cps) > p.J_max:               # retire the oldest betting checkpoint
                self._retire(b, 1)
            b.evalue = self._mixture_evalue(b)

    @staticmethod
    def _retire(b: Ball, n: int):
        """Retire the n oldest betting checkpoints of `b`: their stopped wealth enters the
        mixture e-value through the accumulators, in ordinal order."""
        c6 = 6.0 / math.pi**2
        for cp in b.cps[:n]:
            pj = c6 / (cp.j_global + 1) ** 2
            b.ret_s += pj * cp.wealth
            b.ret_used += pj
            cp.active = False
        del b.cps[:n]

    def _release(self, b: Ball):
        """Free the working state of a ball that has left the structure. Its record (centre,
        scale, ledger counts, e-value) is kept for reporting and for the drift map."""
        self._retire(b, len(b.cps))
        b.buf = b.buf_t = b.buf_sat = None
        b.far_buf = None
        b.sat_win = None

    def _update_cps(self, b: Ball, x):
        """Update every betting checkpoint of `b` with the point just assigned; return the
        oldest one whose wealth is at or above its threshold, if any."""
        p = self.p
        ap = p.alpha + p.zeta_p
        crossed = None
        touched = False
        n_old = 0
        for cp in b.cps:                                    # ordered by age, oldest first
            if b.rounds - cp.born_rounds > p.H_cp:
                n_old += 1
            else:
                break
        if n_old:
            self._retire(b, n_old)
        for cp in b.cps:
            e = 1.0 if min(np.linalg.norm(x - cp.center) / cp.sigma, p.B) > cp.r else 0.0
            cp.wealth_grid = [w * (1.0 + lam * (e - ap))
                              for w, lam in zip(cp.wealth_grid, p.lam_grid)]
            cp.wealth = sum(cp.wealth_grid) / len(cp.wealth_grid)
            touched = True
            if cp.wealth > b.peak_wealth:
                b.peak_wealth = cp.wealth
            w_ij = (6 / math.pi**2) ** 2 / ((b.birth_index + 1) ** 2 * (cp.j_global + 1) ** 2)
            if crossed is None and cp.wealth >= 1.0 / (p.delta_kill * w_ij):
                crossed = cp
        if touched:
            b.evalue = self._mixture_evalue(b)
        return crossed

    # ---------------- one streaming step
    def _union_flags(self, dist):
        """Membership of a point in the level-alpha and level-beta unions of the cached balls."""
        in_c = bool(np.any(dist <= self._S * np.maximum(self._TH, 0.0)))
        in_a = bool(np.any(dist <= self._S * np.maximum(self._THB, 0.0)))
        return in_c, in_a

    @staticmethod
    def _action(in_c, in_a):
        return "accept" if in_a else ("defer" if in_c else "abstain")

    def query(self, x) -> str:
        """Three-way action for a point without updating any state."""
        self._refresh()
        if not self._ids:
            return "abstain"
        dist = np.linalg.norm(self._C - np.asarray(x, float), axis=1)
        return self._action(*self._union_flags(dist))

    def update(self, x):
        p = self.p
        x = np.asarray(x, float)
        self.t += 1
        self.tokens = min(float(p.gov_capacity), self.tokens + p.gov_rate)
        self._refresh()
        if not self._ids:                                       # no ball alive: unconditional birth
            nb = self._birth(x)
            return {"t": self.t, "bid": nb.bid, "err": 1, "err_beta": 1, "theta": nb.theta,
                    "birth": True, "miss": True if p.track_union else None,
                    "action": "abstain" if p.track_union else None}
        dist = np.linalg.norm(self._C - x, axis=1)
        raw = dist / self._S
        b = self._route(x, raw)
        if p.track_union:
            in_c, in_a = self._union_flags(dist)
            miss, action = (not in_c), self._action(in_c, in_a)
        else:
            miss, action = None, None
        i = self._idx[b.bid]
        s_raw = float(raw[i])
        if s_raw >= p.B and bool(np.all(raw >= p.B)):
            born = self._consider_birth(x)                      # DR8
            if born is not None:
                return {"t": self.t, "bid": born.bid, "err": 1, "err_beta": 1, "theta": born.theta,
                        "birth": True, "miss": miss, "action": action}
        s = min(s_raw, p.B)
        theta_pre = b.theta
        if p.shrink_young and not math.isnan(b.parent_ref):
            w = b.rounds / (b.rounds + p.shrink_prior)
            r_eff = w * b.theta + (1 - w) * b.parent_ref
        else:
            r_eff = b.theta
        err = 1 if s > r_eff else 0
        err_beta = 1 if s > b.theta_beta else 0
        b.err_sum += err
        b.err_beta_sum += err_beta
        b.theta += p.eta * (err - p.alpha)
        b.theta_beta += p.eta * (err_beta - p.beta)
        self._TH[i] = b.theta
        self._THB[i] = b.theta_beta
        b.rounds += 1
        b.last_assigned = self.t
        sat_raw = s_raw >= p.B
        b.buf.append(x)
        b.buf_t.append(self.t)
        b.buf_sat.append(sat_raw)
        if sat_raw:
            b.far_buf.append((self.t, x))
        b.sat_win.append(1 if b.theta >= p.B - p.eta else 0)
        crossed = self._update_cps(b, x) if p.death_mode == "calib" else None
        self._maybe_checkpoint(b)                  # a new checkpoint bets from the next assignment on
        info = {"t": self.t, "bid": b.bid, "err": err, "err_beta": err_beta, "theta": b.theta,
                "theta_pre": theta_pre, "s": s, "sat_raw": bool(sat_raw), "birth": False,
                "miss": miss, "action": action}
        if b.theta >= p.kappa_infl * p.B and b.sigma * max(p.d1_growth, 1.0) <= p.sigma_max:   # D1 (DR6)
            if self._gov_ok("D1", 1):
                self._kill(b, "D1", successor=True)
                self._gov_spend("D1", 1)
                info["death"] = "D1"
            else:
                self._gov_block("D1")
        elif crossed is not None:                               # D2 (DR6)
            last = len(self._ids) == 1
            if last and not self._gov_ok("D2", 1):
                self._gov_block("D2")
            else:
                crossed.killed = True
                self._kill(b, "D2", successor=last)
                if last:
                    self._gov_spend("D2", 1)
                info["death"] = "D2"
        elif p.death_mode == "decay" and b.rounds % p.check_every == 0:
            for other in self.balls.values():
                if other.alive and other.bid != b.bid and self.t - other.last_assigned > p.decay_stale:
                    self._kill(other, "decay", successor=False)
                    break
        if b.rounds % p.check_every == 0 and "death" not in info and b.alive:
            forced = len(b.sat_win) == b.sat_win.maxlen and np.mean(b.sat_win) > p.delta_sat  # DR7
            if self._try_split(b, forced=forced):
                info["split"] = True
            elif b.rounds % (4 * p.check_every) == 0:
                self._try_merge(b)
        return info

    def _birth(self, x):
        """Unconditional birth, used only when no ball is alive."""
        med = np.median([bb.sigma for bb in self.balls.values() if bb.alive] or [1.0])
        nb = self._new_ball(x, med, min(self.p.theta_cold, self.theta_cap))
        self.roots.append(_Node(nb.bid))
        self.events.append((self.t, "birth", {"bid": nb.bid}))
        self._struct()
        return nb

    def _consider_birth(self, x):
        """DR8: a birth needs `birth_evidence` all-saturating points within
        `birth_radius_factor` median scales of x inside the trailing window, and a token."""
        p = self.p
        self.outlier_buf.append((self.t, x))
        while self.outlier_buf and self.outlier_buf[0][0] < self.t - p.birth_window:
            self.outlier_buf.popleft()
        med = np.median(self._S) if len(self._S) else 1.0
        r = p.birth_radius_factor * med
        near = [(tt, y) for (tt, y) in self.outlier_buf if np.linalg.norm(y - x) <= r]
        if len(near) < p.birth_evidence:
            return None
        if not self._gov_ok("birth", 1):
            self._gov_block("birth")
            return None
        pts = np.asarray([y for _, y in near])
        centroid = pts.mean(axis=0)
        sig = float(np.clip(np.median(np.linalg.norm(pts - centroid, axis=1)), p.sigma_min, p.sigma_max))
        keep = [(tt, y) for (tt, y) in self.outlier_buf if np.linalg.norm(y - x) > r]
        self.outlier_buf = deque(keep)
        nb = self._new_ball(centroid, max(sig, 0.25 * med), min(p.theta_cold, self.theta_cap))
        self.roots.append(_Node(nb.bid))
        self.events.append((self.t, "birth", {"bid": nb.bid, "evidence": len(near)}))
        self._gov_spend("birth", 1)
        self._struct()
        return nb

    def _successor(self, b: Ball, kind: str):
        """In-place successor of a dead ball, re-estimated from its recent points."""
        p = self.p
        recent = list(b.buf)[-p.W:]
        recent_t = list(b.buf_t)[-p.W:]
        t_old = recent_t[0] if recent_t else self.t + 1
        older_far = [y for (tt, y) in b.far_buf if tt < t_old]
        pts = recent + older_far
        r_beta = self._beta_ratio_of(b)
        grow = p.d1_growth if kind == "D1" else 0.0
        if len(pts) >= p.W_min:
            pts = np.asarray(pts)
            c = pts.mean(axis=0)
            dist = np.linalg.norm(pts - c, axis=1)
            sig = float(np.clip(max(np.median(dist), grow * b.sigma), p.sigma_min, p.sigma_max))
            q = float(np.quantile(np.minimum(dist / sig, p.B), 1 - p.alpha))
            nb = self._new_ball(c, sig, q, parent=b.bid, beta_ratio=r_beta)
            self._seed(nb, pts[-2 * p.W:])
        else:
            sig = min(max(2.0, grow) * b.sigma, p.sigma_max)
            nb = self._new_ball(b.center, sig, b.theta * b.sigma / sig, parent=b.bid, beta_ratio=r_beta)
        nb.last_event = 0
        self.ball_map[b.bid] = nb.bid               # the successor inherits the routing region
        return nb

    def _kill(self, b: Ball, kind, successor=False):
        b.alive, b.death_t, b.death_kind = False, self.t, kind
        info = {"bid": b.bid, "theta": b.theta}
        if kind == "D2":
            info["successor"] = bool(successor)
        self.events.append((self.t, kind, info))
        if successor:
            nb = self._successor(b, kind)
            self.events.append((self.t, "rescale", {"old": b.bid, "new": nb.bid}))
        else:
            self.roots = [r for r in self.roots if self._tree_alive(r)]
        self._release(b)
        self._struct()

    def _tree_alive(self, root) -> bool:
        """Whether a routing tree still has a leaf owned by an alive ball."""
        stack = [root]
        while stack:
            n = stack.pop()
            if n.bid is None:
                stack.extend([n.left, n.right])
            elif self.balls[self._find(n.bid)].alive:
                return True
        return False

    # ---------------- drift evidence
    @staticmethod
    def _mixture_evalue(b):
        """Ball-level e-value E_i = sum_j pi_j W^(i,j) with pi_j = (6/pi^2)(j+1)^-2;
        ordinals without a checkpoint contribute their weight times one."""
        used, s = b.ret_used, b.ret_s
        c6 = 6.0 / math.pi**2
        for cp in b.cps:
            pj = c6 / (cp.j_global + 1) ** 2
            s += pj * cp.wealth
            used += pj
        return s + (1.0 - used)

    def drift_evalues(self, certified=True, peak=False, min_death_t=None, include_dead=True):
        """Per-ball drift evidence.

        certified=True: mixture e-values of the balls in the e-BH family (birth index
        below m_bar) that own at least one checkpoint; dead balls keep their last value.
        certified=False: descriptive wealth statistics (largest betting wealth, or the
        lifetime peak when `peak`), without a certificate.
        """
        out = {}
        if certified:
            for b in self._family:
                if b.cp_counter and (b.alive or include_dead):
                    out[b.bid] = self._mixture_evalue(b)
            return out
        for b in self.balls.values():
            if b.alive and b.cp_counter:
                live = max((cp.wealth for cp in b.cps), default=0.0)
                out[b.bid] = max(live, b.peak_wealth) if peak else live
            elif peak and not b.alive and min_death_t is not None and b.death_t >= min_death_t:
                out[b.bid] = b.peak_wealth
        return out

    def ebh_alarms(self, delta_map=None, certified=True):
        """e-BH over the deterministic family of birth indices {0, ..., m_bar - 1} with the
        fixed denominator m_bar: reject the k largest e-values for the largest k with
        E_(k) >= m_bar / (delta_map * k)."""
        dm = self.p.delta_map if delta_map is None else delta_map
        ev = sorted(self.drift_evalues(certified=certified).items(), key=lambda kv: -kv[1])
        mbar = self.p.ebh_mbar
        kmax = 0
        for k, (_, e) in enumerate(ev[:mbar], 1):
            if e >= mbar / (dm * k):
                kmax = k
        return [bid for bid, _ in ev[:kmax]]

    def ebh_report(self, delta_map=None):
        rej = set(self.ebh_alarms(delta_map))
        ev = sorted(self.drift_evalues(certified=True).items(), key=lambda kv: -kv[1])
        return [{"bid": bid, "evalue": float(e), "alive": self.balls[bid].alive,
                 "birth_index": self.balls[bid].birth_index,
                 "center": self.balls[bid].center.copy(), "rejected": bid in rej} for bid, e in ev]

    # ---------------- reporting
    def slice_stats(self):
        kinds = {}
        for _, k, _ in self.events:
            kinds[k] = kinds.get(k, 0) + 1
        g = self.gate_log
        return {
            "slices": len(self.balls), "events": kinds,
            "n_inherit": sum(1 for r in g if r["admitted"]),
            "n_cold": sum(1 for r in g if not r["admitted"]),
            "gate": {"n": len(g), "geo": sum(r["geo"] for r in g), "pa": sum(r["pa"] for r in g),
                     "ns": sum(r["ns"] for r in g), "rp": sum(r["rp"] for r in g),
                     "all": sum(1 for r in g if r["geo"] and r["pa"] and r["ns"] and r["rp"])},
            "gov_mode": self.p.gov_mode, "gov_blocked": dict(self.gov_blocked),
            "gov_spent": dict(self.gov_spent), "tokens": float(self.tokens)}

    def ledger_report(self):
        out = []
        for b in self.balls.values():
            n = max(b.rounds, 1)
            out.append({"bid": b.bid, "rounds": b.rounds, "miscov": b.err_sum / n,
                        "miscov_beta": b.err_beta_sum / n, "alive": b.alive,
                        "death_kind": b.death_kind, "cold_start": b.cold_start,
                        "birth_t": b.birth_t, "death_t": b.death_t, "theta_init": b.theta_init,
                        "theta": b.theta, "parent": b.parent})
        return out

    def memory_floats(self):
        """Number of floats held: windows and checkpoints of the alive balls, the birth
        buffer, and one record (centre and counters) per ball created so far."""
        n = len(self.outlier_buf) * self.dim + len(self.balls) * (self.dim + 16)
        for i in self._ids if not self._dirty else [b.bid for b in self.balls.values() if b.alive]:
            b = self.balls[i]
            n += (len(b.buf) + len(b.far_buf)) * self.dim + 2 * len(b.buf)
            n += len(b.cps) * (self.dim + 4 + len(self.p.lam_grid))
        return int(n)

    def set_volume(self):
        """log10 of the summed volume of the alive balls (an upper bound on the union)."""
        d = self.dim
        logs = [d * math.log10(max(b.theta, 1e-9) * b.sigma) for b in self.balls.values() if b.alive]
        if not logs:
            return float("-inf")
        mx = max(logs)
        return mx + math.log10(sum(10 ** (l - mx) for l in logs))

    def n_alive(self):
        if not self._dirty:
            return len(self._ids)
        return sum(1 for b in self.balls.values() if b.alive)
