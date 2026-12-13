"""Scalability of OCGB in the number of alive balls, the dimension and the stream length.

`bench_balls` times OCGB with m alive balls. The stream has m well-separated unit-variance
Gaussian clusters in R^d (centres on an integer lattice with spacing
SPACING * max(1, sqrt(d/8))). The state starts with m initial balls, one per cluster, each
initialised by `OCGB.init_root` from WARM_N points of its cluster. The slice budget is set to
K_0 = 0 without refill, so that no birth, split or merge is executed and the number of alive
balls stays at m; the split and merge reviews still run at their usual periods and are
refused by the budget, and rescaling and certified death remain possible. After
SETTLE_PER_BALL * m untimed rounds, every call of `OCGB.update` is timed with `time.perf_counter_ns`; the
cluster of every point is drawn uniformly at random, and the number of alive balls entering
each timed round is recorded.

`bench_length` runs a stationary single-cluster stream of T rounds (one ball, default
parameters) and reports the per-round time and the held state in consecutive blocks, to
show that neither grows with the number of rounds processed.

Outputs: {out}/scale_m{m}_d{d}_s{seed}.json, {out}/scale_len_d{d}_s{seed}.json
Usage:   python exp_scale.py --m 64 --d 8 --seed 1 --out results/overhead
         python exp_scale.py --length 1000000 --d 8 --seed 1 --out results/overhead
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import time

import numpy as np

from exp_common import apply_overrides, to_jsonable
from ocgb import OCGB, OCGBParams

SPACING = 16.0        # lattice spacing of the cluster centres (cluster standard deviation 1)
SETTLE_PER_BALL = 1500   # untimed rounds per ball before the timed phase (all checkpoints active)
WARM_N = 1000


def _centres(m: int, d: int, rng) -> np.ndarray:
    """m distinct points of the lattice SPACING * {0, ..., n-1}^d with the smallest side n."""
    n = 2
    while n ** d < m:
        n += 1
    if n ** d <= 4 * m:
        idx = rng.choice(n ** d, size=m, replace=False)
        grid = np.stack(np.unravel_index(idx, (n,) * d), axis=1)
    else:
        seen, rows = set(), []
        while len(rows) < m:
            v = tuple(int(x) for x in rng.integers(0, n, size=d))
            if v not in seen:
                seen.add(v)
                rows.append(v)
        grid = np.asarray(rows)
    return SPACING * max(1.0, math.sqrt(d / 8.0)) * grid.astype(float)


def _time_rounds(model: OCGB, X: np.ndarray):
    n = len(X)
    dt = np.zeros(n, dtype=np.int64)
    m_in = np.zeros(n, dtype=np.int64)
    update, clock = model.update, time.perf_counter_ns
    gc.collect()
    for i in range(n):
        m_in[i] = model.n_alive()
        t0 = clock()
        update(X[i])
        dt[i] = clock() - t0
    return dt, m_in


def _summary(dt_ns: np.ndarray) -> dict:
    us = dt_ns / 1e3
    return {"us_mean": float(us.mean()), "us_median": float(np.median(us)),
            "us_p90": float(np.percentile(us, 90)), "us_p99": float(np.percentile(us, 99)),
            "throughput_per_s": float(len(us) / (dt_ns.sum() / 1e9))}


def _platform() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__,
            "machine": platform.machine(), "cpu_count": os.cpu_count()}


def bench_balls(m: int, d: int = 8, seed: int = 1, n_timed: int | None = None,
                out: str | None = None, force: bool = False) -> dict:
    path = os.path.join(out, f"scale_m{m}_d{d}_s{seed}.json") if out else None
    if path and os.path.exists(path) and not force:
        with open(path) as f:
            return json.load(f)
    rng = np.random.default_rng([seed, m, d])
    C = _centres(m, d, rng)
    n_timed = n_timed or max(20000, 150 * m)
    overrides = {"gov_capacity": 0.0, "gov_rate": 0.0}
    p = apply_overrides(OCGBParams(seed=seed), overrides)
    model = OCGB(p, d)
    for k in range(m):
        model.init_root(C[k] + rng.standard_normal((WARM_N, d)))
    settle = SETTLE_PER_BALL * m
    for start in range(0, settle, 20000):                    # untimed, generated in chunks
        lab = rng.integers(0, m, size=min(20000, settle - start))
        for x in C[lab] + rng.standard_normal((len(lab), d)):
            model.update(x)
    lab = rng.integers(0, m, size=n_timed)
    mixed = C[lab] + rng.standard_normal((n_timed, d))
    n_events0 = len(model.events)
    dt, m_in = _time_rounds(model, mixed)
    st = model.slice_stats()
    res = {"exp": "scale_balls", "m": m, "d": d, "seed": seed, "n_timed": int(n_timed),
           "alive_mean": float(m_in.mean()),
           "alive_min": int(m_in.min()), "alive_max": int(m_in.max()),
           "events_in_timed_phase": len(model.events) - n_events0,
           "events": st["events"], "slices": st["slices"],
           "memory_mb": model.memory_floats() * 8 / 1e6, **_summary(dt),
           "overrides": overrides, "platform": _platform()}
    res = to_jsonable(res)
    if path:
        os.makedirs(out, exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(path + ".tmp", path)
    print(f"scale m={m} d={d} s={seed}: alive={res['alive_mean']:.1f} "
          f"median={res['us_median']:.1f}us mean={res['us_mean']:.1f}us "
          f"mem={res['memory_mb']:.2f}MB", flush=True)
    return res


def bench_length(T: int = 1000000, d: int = 8, seed: int = 1, blocks: int = 10,
                 out: str | None = None, force: bool = False) -> dict:
    path = os.path.join(out, f"scale_len_d{d}_s{seed}.json") if out else None
    if path and os.path.exists(path) and not force:
        with open(path) as f:
            return json.load(f)
    rng = np.random.default_rng([seed, 77, d])
    model = OCGB(OCGBParams(seed=seed), d)
    model.init_root(rng.standard_normal((WARM_N, d)))
    size = T // blocks
    rows = []
    for k in range(blocks):
        X = rng.standard_normal((size, d))
        dt, m_in = _time_rounds(model, X)
        rows.append({"rounds_end": (k + 1) * size, "alive_mean": float(m_in.mean()),
                     "memory_mb": model.memory_floats() * 8 / 1e6, **_summary(dt)})
        print(f"length d={d} block {k + 1}/{blocks}: median={rows[-1]['us_median']:.1f}us "
              f"mem={rows[-1]['memory_mb']:.3f}MB alive={rows[-1]['alive_mean']:.2f}", flush=True)
    st = model.slice_stats()
    res = to_jsonable({"exp": "scale_length", "T": T, "d": d, "seed": seed, "blocks": rows,
                       "events": st["events"], "slices": st["slices"], "platform": _platform()})
    if path:
        os.makedirs(out, exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(path + ".tmp", path)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=None)
    ap.add_argument("--length", type=int, default=None)
    ap.add_argument("--d", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.m is not None:
        bench_balls(a.m, a.d, a.seed, out=a.out, force=a.force)
    if a.length is not None:
        bench_length(a.length, a.d, a.seed, out=a.out, force=a.force)
