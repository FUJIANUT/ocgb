"""Runtime, throughput, memory footprint and scalability of OCGB.

`bench_stream_array` measures one stream X. The first `warm_n` points initialise the root
ball (`OCGB.init_root`) and the k-means cells of the reference baselines; every later point
is one round. Each call `OCGB.update(x)` is timed individually with
`time.perf_counter_ns()`. Outside the timed interval the routine records the number of
alive balls entering the round (`OCGB.n_alive()` before the update) and whether the round
appended an entry to `model.events` (a structural event), and it samples
`OCGB.memory_floats()` every 1000 rounds. The baselines "global" and "perball" are timed
per call of `step(x)` on the same rounds as a cost reference. The systems run one after the
other; Python's garbage collector stays enabled and a full collection runs before each
timed loop. The first 200 timed rounds of every system are excluded from the per-round
statistics (times and alive-ball counts); event counts, slices and memory cover the whole
run.

`bench_sweep` applies the routine to stationary Gaussian-mixture streams of T points
(warm-up included) and varies either the number of mixture components (axis "K", d = 8) or
the dimension (axis "d", K = 6). The default slice-budget governor limits how fast the
number of alive balls can grow; the override {"gov_mode": "off"} removes that limit.

Output: {out}/overhead_{axis}{value}_s{seed}.json

Usage:
    python exp_overhead.py --axis K --value 6 --seed 1 --out results
    python exp_overhead.py --axis d --value 64 --override '{"gov_mode": "off"}' --out results/gov_off
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import platform
import re
import sys
import time
import warnings

import numpy as np

from exp_common import make_baselines, make_stream, to_jsonable
from ocgb import OCGB, OCGBParams

AXES = ("K", "d")
WARM_N = 1000          # warm-up points (root ball, baseline k-means)
SKIP = 200             # leading timed rounds excluded from the per-round statistics
MEM_EVERY = 1000       # sampling period of OCGB.memory_floats(), in rounds
MIN_GROUP = 200        # minimal number of rounds of a by_m group
BASELINES = ("global", "perball")
SWEEP_D = 8            # dimension of the K sweep
SWEEP_K = 6            # number of mixture components of the d sweep


# ---------------------------------------------------------------- parameters
def _coerce(default, value, name):
    """Convert `value` (typically parsed from JSON) to the type of the field default."""
    is_bool = isinstance(value, (bool, np.bool_))
    is_num = isinstance(value, (int, float, np.integer, np.floating)) and not is_bool
    if isinstance(default, bool):
        if is_bool:
            return bool(value)
    elif isinstance(default, int):
        if is_num and float(value).is_integer():
            return int(value)
    elif isinstance(default, float):
        if is_num:
            return float(value)
    elif isinstance(default, tuple):
        if isinstance(value, (list, tuple)):
            return tuple(value)
    elif isinstance(default, str):
        if isinstance(value, str):
            return value
    else:
        return value
    raise TypeError(f"invalid value {value!r} for '{name}' (default {default!r})")


def _make_params(seed, overrides=None) -> OCGBParams:
    """OCGBParams(seed=seed) with `overrides` applied by setattr; unknown fields raise."""
    p = OCGBParams(seed=int(seed))
    if overrides is None:
        return p
    if not isinstance(overrides, dict):
        raise TypeError(f"overrides must be a dict, got {type(overrides).__name__}")
    known = {f.name for f in dataclasses.fields(OCGBParams)}
    unknown = sorted(str(k) for k in overrides if k not in known)
    if unknown:
        raise ValueError(f"unknown OCGBParams field(s): {', '.join(unknown)}")
    for k, v in overrides.items():
        setattr(p, k, _coerce(getattr(p, k), v, k))
    return p


def _parse_override(text):
    """JSON object given on the command line (None when absent)."""
    if text is None or not text.strip():
        return None
    try:
        val = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--override is not valid JSON: {exc}") from None
    if not isinstance(val, dict):
        raise ValueError("--override must be a JSON object")
    return val


# ---------------------------------------------------------------- JSON files
def _finalize(obj):
    """Strict-JSON form of `obj`; identical to what a later load of the written file returns."""
    return json.loads(json.dumps(to_jsonable(obj), allow_nan=False))


def _path(out, fname):
    return None if out is None else os.path.join(out, fname)


def _save(path, obj):
    """Write `obj` atomically to `path`; nothing is written when `path` is None."""
    if path is None:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, allow_nan=False)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _describe_diff(have, want):
    if isinstance(have, dict) and isinstance(want, dict):
        keys = sorted({str(k) for k in have} | {str(k) for k in want})
        return ", ".join(f"{k}: {have.get(k)!r} vs {want.get(k)!r}"
                         for k in keys if have.get(k) != want.get(k))
    return f"{have!r} vs {want!r}"


def _load(path, expect=None):
    """Load a stored result; warn for every field in `expect` whose stored value differs."""
    with open(path, encoding="utf-8") as fh:
        res = json.load(fh)
    for key, want in (expect or {}).items():
        have = res.get(key)
        if have != want:
            warnings.warn(f"{path}: stored '{key}' differs from the request (stored vs requested: "
                          f"{_describe_diff(have, want)}); returning the stored result, "
                          f"force=True recomputes it", stacklevel=3)
    return res


# ---------------------------------------------------------------- measurement
def _platform_info():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": os.cpu_count()}


def _time_ocgb(model, X_eval):
    """Per-round `update` times (ns), alive balls entering each round, structural-event
    flags, and the final and largest sampled memory_floats()."""
    n = X_eval.shape[0]
    dt = np.zeros(n, dtype=np.int64)
    m_in = np.zeros(n, dtype=np.int64)
    struct = np.zeros(n, dtype=bool)
    mem_max = model.memory_floats()
    update = model.update
    clock = time.perf_counter_ns
    gc.collect()
    for i in range(n):
        x = X_eval[i]
        m_in[i] = model.n_alive()
        n_events = len(model.events)
        t0 = clock()
        update(x)
        t1 = clock()
        dt[i] = t1 - t0
        struct[i] = len(model.events) != n_events
        if (i + 1) % MEM_EVERY == 0:
            mem_max = max(mem_max, model.memory_floats())
    mem_final = model.memory_floats()
    return dt, m_in, struct, mem_final, max(mem_max, mem_final)


def _time_steps(step, X_eval):
    """Per-round times (ns) of `step(x)`."""
    n = X_eval.shape[0]
    dt = np.zeros(n, dtype=np.int64)
    clock = time.perf_counter_ns
    gc.collect()
    for i in range(n):
        x = X_eval[i]
        t0 = clock()
        step(x)
        t1 = clock()
        dt[i] = t1 - t0
    return dt


def _timing_summary(dt_ns):
    if dt_ns.size == 0:
        return {"us_per_round_mean": None, "us_per_round_median": None,
                "us_per_round_p99": None, "throughput_per_s": None}
    us = dt_ns.astype(np.float64) / 1e3
    total_s = float(dt_ns.sum()) / 1e9
    return {"us_per_round_mean": float(us.mean()),
            "us_per_round_median": float(np.median(us)),
            "us_per_round_p99": float(np.percentile(us, 99)),
            "throughput_per_s": float(dt_ns.size / total_s) if total_s > 0 else None}


def _mean_or_none(a):
    return float(a.mean()) if a.size else None


def _by_m(m, us):
    """[[m, n_rounds, mean_us, median_us], ...] for every m with at least MIN_GROUP rounds."""
    if m.size == 0:
        return []
    order = np.argsort(m, kind="stable")
    m_sorted, us_sorted = m[order], us[order]
    values, starts, counts = np.unique(m_sorted, return_index=True, return_counts=True)
    rows = []
    for v, s, c in zip(values, starts, counts):
        if c >= MIN_GROUP:
            seg = us_sorted[s:s + c]
            rows.append([int(v), int(c), float(seg.mean()), float(np.median(seg))])
    return rows


# ---------------------------------------------------------------- public API
def bench_stream_array(X, warm_n, p, seed, label, out: str | None = None,
                       force: bool = False) -> dict:
    """Time OCGB and the reference baselines on the stream X.

    X       array (n, d); the first `warm_n` rows are the warm-up, every later row is a round.
    p       OCGBParams; a dict of OCGBParams overrides or None gives OCGBParams(seed=seed)
            with those overrides.
    seed    seed passed to `make_baselines`.
    label   free-form label stored in the report.
    out     directory of {out}/overhead_{label}_s{seed}.json (characters outside
            [A-Za-z0-9._-] in the label become "_"); None writes nothing.
    """
    if p is None or isinstance(p, dict):
        p = _make_params(seed, p)
    safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", str(label))
    path = _path(out, f"overhead_{safe_label}_s{seed}.json")
    if path is not None and os.path.exists(path) and not force:
        return _load(path, {"params": _finalize(dataclasses.asdict(p))})

    X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (rounds x features), got shape {X.shape}")
    T, d = X.shape
    warm_n = int(warm_n)
    if not 1 <= warm_n < T:
        raise ValueError(f"warm_n = {warm_n} must satisfy 1 <= warm_n < len(X) = {T}")
    X_warm, X_eval = X[:warm_n], X[warm_n:]
    skip = SKIP if X_eval.shape[0] > SKIP else 0

    model = OCGB(p, d)
    model.init_root(X_warm)
    dt, m_in, struct, mem_final, mem_max = _time_ocgb(model, X_eval)
    dt, m_in, struct = dt[skip:], m_in[skip:], struct[skip:]
    us = dt / 1e3
    stats = model.slice_stats()
    ocgb_rep = _timing_summary(dt)
    ocgb_rep.update({
        "n_alive_mean": float(m_in.mean()),
        "n_alive_max": int(m_in.max()),
        "n_alive_final": int(model.n_alive()),
        "slices": int(stats["slices"]),
        "events": dict(stats["events"]),
        "memory_floats_final": int(mem_final),
        "memory_mb_final": mem_final * 8 / 1e6,
        "memory_floats_max": int(mem_max),
        "by_m": _by_m(m_in, us),
        "structural_round_us_mean": _mean_or_none(us[struct]),
        "regular_round_us_mean": _mean_or_none(us[~struct]),
        "n_structural_rounds": int(struct.sum()),
    })
    del model

    bls, _, _ = make_baselines(X_warm, p, seed, which=BASELINES)
    base_rep = {}
    for name in BASELINES:
        base_rep[name] = _timing_summary(_time_steps(bls[name].step, X_eval)[skip:])

    res = {"exp": "overhead", "label": str(label), "axis": None, "value": None, "seed": seed,
           "T": int(T), "d": int(d), "K": None, "n_eval": int(dt.size), "warm_n": warm_n,
           "n_skip": skip, "params": dataclasses.asdict(p), "overrides": None,
           "ocgb": ocgb_rep, "baselines": base_rep, "platform": _platform_info()}
    res = _finalize(res)
    _save(path, res)
    return res


def bench_sweep(axis: str, value: int, seed: int = 1, T: int = 120000,
                overrides: dict | None = None, out: str | None = None,
                force: bool = False) -> dict:
    """Overhead on a stationary mixture stream of T points (warm-up included).

    axis "K": K = value components in d = 8; axis "d": K = 6 components in d = value.
    Output: {out}/overhead_{axis}{value}_s{seed}.json
    """
    if axis not in AXES:
        raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
    value, seed, T = int(value), int(seed), int(T)
    if value < 1:
        raise ValueError(f"value must be at least 1, got {value}")
    p = _make_params(seed, overrides)
    path = _path(out, f"overhead_{axis}{value}_s{seed}.json")
    if path is not None and os.path.exists(path) and not force:
        expect = {"T": T}
        if overrides is not None:
            expect["overrides"] = _finalize(overrides)
        return _load(path, expect)
    d, K = (SWEEP_D, value) if axis == "K" else (value, SWEEP_K)
    X = make_stream(T, d, K=K, shift_mag=0.0, seed=seed)[0]
    res = bench_stream_array(X, WARM_N, p, seed, f"{axis}{value}")
    res.update(axis=axis, value=value, K=K, overrides=overrides or {})
    res = _finalize(res)
    _save(path, res)
    return res


# ---------------------------------------------------------------- CLI
def _fmt(v, spec=".1f"):
    return "-" if v is None else format(v, spec)


def _print_summary(res, path):
    o = res["ocgb"]
    print(f"overhead {res['label']}: T={res['T']} d={res['d']} K={res['K']} "
          f"seed={res['seed']} n_eval={res['n_eval']}")
    print(f"  {'ocgb':<8} {_fmt(o['us_per_round_mean'])} us/round (median "
          f"{_fmt(o['us_per_round_median'])}, p99 {_fmt(o['us_per_round_p99'])}), "
          f"{_fmt(o['throughput_per_s'], '.0f')} rounds/s; alive mean "
          f"{_fmt(o['n_alive_mean'], '.2f')}, max {o['n_alive_max']}, final "
          f"{o['n_alive_final']}; memory {_fmt(o['memory_mb_final'], '.3f')} MB")
    for name, b in res["baselines"].items():
        print(f"  {name:<8} {_fmt(b['us_per_round_mean'])} us/round (median "
              f"{_fmt(b.get('us_per_round_median'))}), "
              f"{_fmt(b['throughput_per_s'], '.0f')} rounds/s")
    if path is not None:
        print(f"  -> {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Per-round runtime, throughput and memory of OCGB on stationary mixture streams.")
    ap.add_argument("--axis", choices=AXES, required=True,
                    help="K: number of mixture components (d = 8); d: dimension (K = 6)")
    ap.add_argument("--value", type=int, required=True, help="value of the swept quantity")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--T", type=int, default=120000, help="stream length, warm-up included")
    ap.add_argument("--override", default=None,
                    help="JSON object of OCGBParams fields, e.g. '{\"gov_mode\": \"off\"}'")
    ap.add_argument("--out", default="results", help="output directory")
    ap.add_argument("--force", action="store_true", help="recompute when the output file exists")
    args = ap.parse_args(argv)
    overrides = None
    try:
        overrides = _parse_override(args.override)
        _make_params(args.seed, overrides)
    except (ValueError, TypeError) as exc:
        ap.error(str(exc))
    res = bench_sweep(args.axis, args.value, seed=args.seed, T=args.T, overrides=overrides,
                      out=args.out, force=args.force)
    _print_summary(res, _path(args.out, f"overhead_{args.axis}{args.value}_s{args.seed}.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
