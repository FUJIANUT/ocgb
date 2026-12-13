"""One synthetic localized-drift run of OCGB and the baselines.

Stream: a K-component Gaussian mixture in R^d; from round t* one component drifts (mean
shift or variance inflation). The control run uses the same seed with the shift switched
off, so that it shares the mixture and every pre-onset sample with the drift run.

Reported per system: ledger coverage, set-level coverage and saturation frequency (overall,
before/after onset, on the drifting component, on the other components), three-way action
fractions, actions on near-out-of-distribution probes, union volume. For OCGB also the
slice budget, the structural events and, per signal channel, the time and location of
every signal relative to the onset. Change detectors run on the frozen-structure score.

Usage: python exp_synth.py --kind mean --d 2 --seed 1 --out results/synth
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time

import numpy as np
from scipy.stats import chi2

from exp_common import (BASELINES, DETECTOR_INFO, action_fractions, apply_overrides, auc,
                        component_params_at, cov, event_locations, make_baselines,
                        make_detectors, make_stream, near_path, ocgb_balls, stream_truth,
                        to_jsonable, union_volume)
from ocgb import OCGB, OCGBParams

ACT = {"accept": 0, "defer": 1, "abstain": 2}
SIGNAL_KINDS = ("birth", "split", "merge", "D1", "D2")
RAMP = 2000


def _ood_probe(prng, means_t, stds_t, d, q_lo, r_in):
    """A point just outside the bulk of one component and outside the bulk of all others."""
    K = len(stds_t)
    for _ in range(50):
        k = int(prng.integers(K))
        r = math.sqrt(chi2.ppf(prng.uniform(q_lo, 0.99999), d))
        u = prng.standard_normal(d)
        u /= np.linalg.norm(u)
        z = means_t[k] + stds_t[k] * r * u
        if np.all(np.linalg.norm(z - means_t, axis=1) / stds_t > r_in):
            return z, k
    return None, None


def run_synth(kind: str, d: int, seed: int, drift: bool = True, T: int = 60000,
              variant: str = "default", overrides: dict | None = None,
              systems: tuple[str, ...] = ("ocgb",) + BASELINES, detectors: bool = True,
              probes: bool = True, curves: bool = False, out: str | None = None,
              force: bool = False) -> dict:
    tag = f"synth_{kind}_d{d}_{'drift' if drift else 'ctrl'}_{variant}_s{seed}"
    path = os.path.join(out, tag + ".json") if out else None
    if path and os.path.exists(path) and not force:
        with open(path) as f:
            return json.load(f)

    systems = tuple(systems)
    X, comps, means, stds, t_star = make_stream(T, d, seed=seed, kind=kind,
                                                shift_mag=3.0 if drift else 0.0)
    truth = stream_truth(seed, d, kind, means, stds)
    old_mu, new_mu, r_truth = truth["old_mu"], truth["new_mu"], truth["r_truth"]
    p = apply_overrides(OCGBParams(seed=seed), overrides)
    warm_n = 1000
    n = T - warm_n
    model = OCGB(p, d)
    model.init_root(X[:warm_n])
    bl, C, sig = make_baselines(X[:warm_n], p, seed, which=[s for s in systems if s != "ocgb"])
    det = make_detectors(len(C), seed) if detectors else None

    err = {s: np.zeros(n, np.int8) for s in systems}
    miss = {s: np.zeros(n, np.int8) for s in systems}
    act = {s: np.zeros(n, np.int8) for s in systems}
    sat = {s: np.zeros(n, np.int8) for s in systems}
    tsec = {s: 0.0 for s in systems}
    vol_t, vols, nalive = [], {s: [] for s in systems}, []
    prng = np.random.default_rng([seed, 9173])
    q_lo, r_in = 0.995, math.sqrt(chi2.ppf(0.995, d))
    probe_act = {s: [] for s in systems}
    probe_post, probe_near = [], []
    sig_ocgb = {k: [] for k in SIGNAL_KINDS + ("ebh",)}
    sig_det = {"adwin": [], "kswin": [], "adwin_cell": []}
    n_events, prev_rej = 0, set()
    snap = {"auc_certified": None, "auc_forensic": None, "n_affected": None, "n_clean": None,
            "max_evalue": None}
    snap_t = min(t_star + 6000, T - 1)
    cur = {"t": [], "ledger": {s: [] for s in systems}, "ledger_comp0": {s: [] for s in systems}}
    comp0_idx = []

    def near(c):
        return int(near_path(np.asarray(c, float), old_mu, new_mu, r_truth))

    for i, t in enumerate(range(warm_n, T)):
        x = X[t]
        if "ocgb" in systems:
            t0 = time.perf_counter()
            info = model.update(x)
            tsec["ocgb"] += time.perf_counter() - t0
            err["ocgb"][i] = info["err"]
            miss["ocgb"][i] = bool(info["miss"])
            act["ocgb"][i] = ACT[info["action"]]
            sat["ocgb"][i] = (not info["birth"]) and info["theta_pre"] >= p.B
            if len(model.events) > n_events:
                for ev in model.events[n_events:]:
                    if ev[1] in SIGNAL_KINDS:
                        for c in event_locations(model, ev):
                            sig_ocgb[ev[1]].append([t - t_star, near(c)])
                n_events = len(model.events)
            if i % 25 == 0:
                rej = set(model.ebh_alarms())
                for bid in sorted(rej - prev_rej):
                    sig_ocgb["ebh"].append([t - t_star, near(model.balls[bid].center)])
                prev_rej = rej
            if t == snap_t:
                cert = model.drift_evalues(certified=True)
                fore = model.drift_evalues(certified=False, peak=True,
                                           min_death_t=t_star - warm_n + 1)   # model rounds
                for name, ev in (("auc_certified", cert), ("auc_forensic", fore)):
                    aff = {bid: near(model.balls[bid].center) for bid in ev}
                    pos = [v for bid, v in ev.items() if aff[bid]]
                    neg = [v for bid, v in ev.items() if not aff[bid]]
                    a = auc(pos, neg)
                    snap[name] = None if math.isnan(a) else round(float(a), 4)
                    if name == "auc_certified":
                        snap["n_affected"], snap["n_clean"] = len(pos), len(neg)
                        snap["max_evalue"] = max(ev.values(), default=None)
        for name, m in bl.items():
            t0 = time.perf_counter()
            r = m.step(x)
            tsec[name] += time.perf_counter() - t0
            err[name][i], miss[name][i] = r["err"], r["miss"]
            act[name][i], sat[name][i] = ACT[r["action"]], r["sat"]
        if det is not None:
            dist = np.linalg.norm(x - C, axis=1) / sig
            k = int(dist.argmin())
            fired = det.update(min(float(dist[k]), p.B) / p.B, k)
            if fired["adwin"]:
                sig_det["adwin"].append(t - t_star)
            if fired["kswin"]:
                sig_det["kswin"].append(t - t_star)
            if fired["adwin_cell"]:
                sig_det["adwin_cell"].append([t - t_star, near(C[k])])
        if comps[t] == 0:
            comp0_idx.append(i)
        if i % 200 == 0:
            vr = np.random.default_rng(t)
            vol_t.append(t)
            for s in systems:
                cen, rad = ocgb_balls(model) if s == "ocgb" else bl[s].balls()
                vols[s].append(union_volume(cen, rad, vr))
            nalive.append(model.n_alive())
            if curves:
                cur["t"].append(t)
                lo = max(0, i + 1 - 2000)
                last0 = comp0_idx[-400:] if len(comp0_idx) >= 400 else None
                for s in systems:
                    cur["ledger"][s].append(round(1 - float(err[s][lo:i + 1].mean()), 4))
                    cur["ledger_comp0"][s].append(
                        None if last0 is None else round(1 - float(err[s][last0].mean()), 4))
        if probes and i % 20 == 0:
            means_t, stds_t = component_params_at(t, t_star, RAMP, kind, means, stds,
                                                  truth["direction"], drift=drift)
            z, k = _ood_probe(prng, means_t, stds_t, d, q_lo, r_in)
            if z is not None:
                probe_post.append(t >= t_star)
                probe_near.append(k == 0)
                for s in systems:
                    probe_act[s].append(ACT[model.query(z) if s == "ocgb" else bl[s].query(z)])

    tt = np.arange(warm_n, T)
    post = tt >= t_star
    c0 = comps[warm_n:] == 0
    dr = c0 & (tt >= t_star + RAMP)                 # drifting component after the ramp
    clean = post & ~c0
    vt = np.asarray(vol_t)

    def vmean(vals, mask):
        v = [x for x, keep in zip(vals, mask) if keep and x is not None]
        return round(float(np.mean(v)), 4) if v else None

    coverage, actions, volume = {}, {}, {}
    for s in systems:
        coverage[s] = {
            "ledger": cov(err[s]), "set": cov(miss[s]),
            "ledger_pre": cov(err[s][~post]), "ledger_post": cov(err[s][post]),
            "set_pre": cov(miss[s][~post]), "set_post": cov(miss[s][post]),
            "ledger_drift": cov(err[s][dr]), "set_drift": cov(miss[s][dr]),
            "ledger_clean": cov(err[s][clean]), "set_clean": cov(miss[s][clean]),
            "sat": round(float(sat[s].mean()), 5), "sat_post": round(float(sat[s][post].mean()), 5)}
        actions[s] = {"all": action_fractions(act[s]), "pre": action_fractions(act[s][~post]),
                      "post": action_fractions(act[s][post]), "drift": action_fractions(act[s][dr]),
                      "clean": action_fractions(act[s][clean])}
        volume[s] = {"all": vmean(vols[s], np.ones(len(vt), bool)), "pre": vmean(vols[s], vt < t_star),
                     "post": vmean(vols[s], vt >= t_star)}
    probe_out = None
    if probes:
        pp, pn = np.asarray(probe_post, bool), np.asarray(probe_near, bool)
        probe_out = {"n": int(len(pp)), "n_post": int(pp.sum())}
        for s in systems:
            a = np.asarray(probe_act[s])
            probe_out[s] = {"all": action_fractions(a), "pre": action_fractions(a[~pp]),
                            "post": action_fractions(a[pp]),
                            "post_drift": action_fractions(a[pp & pn]),
                            "post_clean": action_fractions(a[pp & ~pn])}
    ocgb_out = None
    if "ocgb" in systems:
        st = model.slice_stats()
        Gam = p.B + p.eta
        big = [b.err_sum / b.rounds for b in model.balls.values() if b.rounds > 500]
        ratio = [abs(b.err_sum - p.alpha * b.rounds) * p.eta / Gam
                 for b in model.balls.values() if b.rounds >= 1]
        na = np.asarray(nalive)
        ocgb_out = {
            "n_alive_final": model.n_alive(),
            "n_alive_mean_post": round(float(na[vt >= t_star].mean()), 3),
            "slices": len(model.balls), "events": st["events"], "slice_stats": st,
            "worst_ball_miscov": round(max(big), 5) if big else None,
            "max_ledger_ratio": round(max(ratio), 5) if ratio else None,
            "budget_bound": len(model.balls) * Gam / (p.eta * n),
            "stitched_deviation": float(sum(b.err_sum - p.alpha * b.rounds
                                            for b in model.balls.values()) / n),
            "memory_floats": model.memory_floats(), "tokens_left": float(model.tokens)}
    summary = {
        "exp": "synth", "kind": kind, "d": d, "seed": seed, "drift": drift, "variant": variant,
        "overrides": overrides or {}, "T": T, "warm_n": warm_n, "t_star": t_star, "n_eval": n,
        "params": dataclasses.asdict(p),
        "time_s": {s: round(tsec[s], 3) for s in systems},
        "throughput": {s: (n / tsec[s] if tsec[s] > 0 else None) for s in systems},
        "coverage": coverage, "actions": actions, "probes": probe_out, "volume": volume,
        "ocgb": ocgb_out,
        "detect": {"ocgb": sig_ocgb if "ocgb" in systems else None,
                   "adwin": sig_det["adwin"] if det is not None else None,
                   "kswin": sig_det["kswin"] if det is not None else None,
                   "adwin_cell": sig_det["adwin_cell"] if det is not None else None,
                   **snap, "detector_info": DETECTOR_INFO},
        "curves": ({**cur, "vol_t": vol_t, "volume": vols, "n_alive": nalive} if curves else None),
    }
    summary = to_jsonable(summary)
    if path:
        os.makedirs(out, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(summary, f)
        os.replace(tmp, path)
    if "ocgb" in systems:
        c = coverage["ocgb"]
        print(f"{tag}: ledger={c['ledger']} set={c['set']} drift={c['ledger_drift']} "
              f"vol_post={volume['ocgb']['post']} alive={ocgb_out['n_alive_final']} "
              f"slices={ocgb_out['slices']} time={sum(tsec.values()):.1f}s", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="mean", choices=["mean", "var"])
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nodrift", action="store_true")
    ap.add_argument("--T", type=int, default=60000)
    ap.add_argument("--variant", default="default")
    ap.add_argument("--override", default=None, help="JSON dict of OCGBParams overrides")
    ap.add_argument("--ocgb-only", action="store_true")
    ap.add_argument("--no-detectors", action="store_true")
    ap.add_argument("--no-probes", action="store_true")
    ap.add_argument("--curves", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run_synth(a.kind, a.d, a.seed, drift=not a.nodrift, T=a.T, variant=a.variant,
              overrides=json.loads(a.override) if a.override else None,
              systems=("ocgb",) if a.ocgb_only else ("ocgb",) + BASELINES,
              detectors=not a.no_detectors and not a.ocgb_only, probes=not a.no_probes,
              curves=a.curves, out=a.out, force=a.force)
