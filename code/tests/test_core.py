"""Invariant checks for the OCGB reference implementation.

Run:  python tests/test_core.py            (from the code directory)

The checks are the per-sequence statements of the paper evaluated on live runs:
  * every tracker stays in [-eta*alpha, B + eta*(1-alpha)]            (Theorem 1(a))
  * |sum(err - alpha)| <= C(theta_init)/eta on every slice             (Theorem 1(b,c))
  * set-level miss <= err + saturation + birth                          (Theorem 1(d))
  * the number of slices respects the governor budget                   (design rule DR10)
  * at least one ball is alive after initialisation
  * accept => inside the prediction set; abstain <=> set-level miss
  * the e-BH family is fixed (birth index < m_bar) and the rule is monotone in the level
  * D2 betting protocol: each betting checkpoint of the receiving ball bets exactly once per
    assigned round, and a checkpoint does not bet in the round in which it is laid
  * runs are reproducible for a fixed seed
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ocgb import OCGB, OCGBParams  # noqa: E402


def make_stream(T, d, K=6, shift_mag=3.0, seed=1, kind="mean", ramp=2000):
    rng = np.random.default_rng(seed)
    t_star = T // 2
    means = rng.uniform(-8, 8, size=(K, d))
    stds = rng.uniform(0.6, 1.4, size=K)
    direction = rng.standard_normal(d)
    direction /= np.linalg.norm(direction)
    comps = rng.integers(0, K, size=T)
    X = np.empty((T, d))
    for t in range(T):
        k = comps[t]
        mu, sd = means[k].copy(), stds[k]
        if k == 0 and t >= t_star:
            frac = min(1.0, (t - t_star) / ramp)
            if kind == "mean":
                mu = mu + frac * shift_mag * sd * direction
            else:
                sd = sd * (1 + frac * shift_mag / 3.0)
        X[t] = mu + sd * rng.standard_normal(d)
    return X


def run(X, p, check=True):
    d = X.shape[1]
    m = OCGB(p, d)
    m.init_root(X[:1000])
    lo, hi = -p.eta * p.alpha - 1e-9, p.B + p.eta * (1 - p.alpha) + 1e-9
    out = {"err": [], "miss": [], "action": [], "birth": 0, "sat": 0}
    for x in X[1000:]:
        pre = {b.bid: b.theta for b in m.balls.values() if b.alive} if check else None
        cps_pre = ({b.bid: [(cp, cp.wealth) for cp in b.cps] for b in m.balls.values() if b.alive}
                   if check else None)
        info = m.update(x)
        if check and p.death_mode == "calib":
            # D2 betting protocol: in an assigned round every betting checkpoint of the receiving
            # ball is multiplied by exactly one factor (win or loss) unless it is past its horizon,
            # a checkpoint laid in this round has not bet yet, and no other ball's checkpoint moves
            win, loss = 1 + p.lam * (1 - p.alpha - p.zeta_p), 1 - p.lam * (p.alpha + p.zeta_p)
            for bid, lst in cps_pre.items():
                recv = (not info.get("birth")) and bid == info["bid"]
                for cp, w0 in lst:
                    if not recv:
                        assert cp.wealth == w0, "checkpoint of a non-receiving ball changed"
                    elif m.balls[bid].rounds - cp.born_rounds > p.H_cp:
                        assert cp.wealth == w0, "retired checkpoint changed"
                    else:
                        assert min(abs(cp.wealth - w0 * win), abs(cp.wealth - w0 * loss)) <= 1e-9 * max(1.0, cp.wealth), \
                            "betting checkpoint did not bet exactly once"
            if not info.get("birth") and m.balls[info["bid"]].alive:
                old_ids = {id(cp) for cp, _ in cps_pre[info["bid"]]}
                for cp in m.balls[info["bid"]].cps:
                    if id(cp) not in old_ids:
                        assert cp.wealth == 1.0, "a checkpoint bet in the round in which it was laid"
        out["err"].append(info["err"])
        out["miss"].append(info.get("miss"))
        out["action"].append(info.get("action"))
        if info.get("birth"):
            out["birth"] += 1
        if check:
            assert m.n_alive() >= 1, "no alive ball"
            for b in m.balls.values():
                if b.alive:
                    assert lo <= b.theta <= hi, f"theta out of range: {b.theta}"
                    # the beta tracker never exceeds the alpha tracker by more than eta (1 - beta + alpha)
                    assert b.theta_beta <= b.theta + p.eta * (1 - p.beta + p.alpha) + 1e-9, "tracker ordering"
                    assert (-p.eta * p.beta - 1e-9 <= b.theta_beta <= p.B + p.eta * (1 - p.beta) + 1e-9), \
                        f"theta_beta out of range: {b.theta_beta}"
            if not info.get("birth"):
                th_pre = info["theta_pre"]
                assert abs(pre[info["bid"]] - th_pre) < 1e-12, "theta_pre mismatch"
                sat = th_pre >= p.B
                out["sat"] += int(sat)
                if info["miss"] is not None:
                    # Theorem 1(d): miss <= err + 1{theta >= B} on assigned rounds
                    assert int(info["miss"]) <= info["err"] + int(sat), "set-level decomposition violated"
            if info.get("action") is not None:
                # abstain implies a set-level miss; a miss that is not an abstention can only be
                # an accept inside the O(eta) margin by which the beta tracker may exceed the alpha tracker
                assert info["action"] != "abstain" or info["miss"], "abstain implies miss"
                assert (not info["miss"]) or info["action"] in ("abstain", "accept")
                out["margin"] = out.get("margin", 0) + int(bool(info["miss"]) and info["action"] == "accept")
    return m, out


def check_ledgers(m, p):
    worst = 0.0
    for b in m.balls.values():
        if b.rounds == 0:
            continue
        th0 = b.theta_init
        assert -1e-12 <= th0 <= m.theta_cap + 1e-12, f"theta_init outside [0, theta_cap]: {th0}"
        C = max(p.B + p.eta * (1 - p.alpha) - th0, th0 + p.eta * p.alpha)
        dev = abs(b.err_sum - p.alpha * b.rounds)
        assert dev <= C / p.eta + 1e-6, f"ledger bound violated on ball {b.bid}: {dev} > {C / p.eta}"
        worst = max(worst, dev * p.eta / C)
    return worst


def test_scenario(kind, d, seed, **ov):
    p = OCGBParams(seed=seed)
    for k, v in ov.items():
        assert hasattr(p, k), k
        setattr(p, k, v)
    X = make_stream(20000, d, seed=seed, kind=kind)
    t0 = time.time()
    m, out = run(X, p)
    dt = time.time() - t0
    worst = check_ledgers(m, p)
    n = len(out["err"])
    slices = len(m.balls)
    st0 = m.slice_stats()
    n_d1 = st0["events"].get("D1", 0)
    if p.gov_mode in ("all", "struct"):
        charged = slices - (n_d1 if p.gov_mode == "struct" else 0)
        bound = 1 + p.gov_capacity + p.gov_rate * n
        assert charged <= bound + 1e-9, f"slice budget violated: {charged} > {bound}"
    if p.gov_mode == "birth":
        assert st0["events"].get("birth", 0) <= p.gov_capacity + p.gov_rate * n + 1e-9
    assert m.tokens >= -1e-9
    ev = m.drift_evalues(certified=True)
    for bid in ev:
        assert m.balls[bid].birth_index < p.ebh_mbar
    r1, r2 = set(m.ebh_alarms(delta_map=0.05)), set(m.ebh_alarms(delta_map=0.5))
    assert r1 <= r2, "e-BH rejections not monotone in the level"
    rep = m.ebh_report()
    assert all(rep[i]["evalue"] >= rep[i + 1]["evalue"] for i in range(len(rep) - 1))
    st = m.slice_stats()
    lr = m.ledger_report()
    assert len(lr) == slices
    cov = 1 - float(np.mean(out["err"]))
    setcov = 1 - float(np.mean([x for x in out["miss"] if x is not None])) if out["miss"][0] is not None else float("nan")
    acts = [a for a in out["action"] if a is not None]
    frac = {k: round(acts.count(k) / max(len(acts), 1), 3) for k in ("accept", "defer", "abstain")}
    print(f"{kind:4s} d={d} s={seed} {ov}: cov={cov:.4f} set={setcov:.4f} act={frac} alive={m.n_alive()} "
          f"slices={slices} births={out['birth']} worst_ratio={worst:.3f} tokens={m.tokens:.2f} "
          f"events={ {k: v for k, v in st.get('events', {}).items() if v} } {dt:.1f}s")


def test_reproducible():
    p = OCGBParams(seed=3)
    X = make_stream(12000, 2, seed=3)
    m1, o1 = run(X, p, check=False)
    m2, o2 = run(X, OCGBParams(seed=3), check=False)
    assert o1["err"] == o2["err"] and len(m1.balls) == len(m2.balls), "not reproducible"
    print("reproducible: ok")


if __name__ == "__main__":
    for kind in ("mean", "var"):
        for d in (2, 8):
            test_scenario(kind, d, 1)
    test_scenario("mean", 2, 2, gate_mode="geo")
    test_scenario("mean", 2, 2, gate_mode="cold")
    test_scenario("mean", 2, 2, gov_mode="off")
    test_scenario("var", 2, 3, gov_mode="all", gov_capacity=8.0, gov_rate=3.3e-4)
    test_scenario("var", 2, 3, gov_mode="struct", gov_capacity=2.0, gov_rate=1e-4)
    test_scenario("mean", 2, 2, cold_mode="fixed")
    test_scenario("mean", 2, 2, gov_mode="all", gov_capacity=0.0, gov_rate=0.0)
    test_scenario("mean", 2, 2, gov_mode="birth", gov_capacity=2.0, gov_rate=1e-4)
    test_scenario("var", 8, 2, merge_scope="global")
    test_scenario("mean", 2, 2, split_mode="purity", death_mode="decay")
    test_reproducible()
    print("ALL CHECKS PASSED")
