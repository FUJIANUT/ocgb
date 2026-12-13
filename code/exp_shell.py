"""Constructions that separate what a calibrated per-ball ledger certifies from what it
does not certify.

periodic  One slice whose scores follow a deterministic cycle of length 10: nine core
          rounds with score 0.5, then one shell round with score 2.0 (B = 3), under the ACI
          recursion theta <- theta + eta * (err - alpha), err = 1{s > theta}. With the
          default arguments theta stays in [0.982, 1.0], between the two scores, so the
          ledger error frequency equals alpha while every shell round is missed and every
          core round is covered. The report includes the bound C(theta0) / (eta * n) with
          C = max{B + eta * (1 - alpha) - theta0, theta0 + eta * alpha}.
annulus   An i.i.d. stream: with probability 1 - ring_frac a core point N(0, core_sd^2 I_d),
          otherwise a ring point at radius ring_radius * (1 + ring_sd * N(0, 1)) in a
          uniform direction. Baselines "global" and "perball" on K = 8 k-means cells.
cluster   An i.i.d. stream: a majority N(0, I_d) with probability 1 - minority_frac and a
          minority N(separation * e_1, I_d). Baselines on a single k-means cell
          ("global_K1", "perball_K1") and on K = 8 cells ("global", "perball").

For annulus and cluster the stream has T points; the first 1000 are the warm-up (OCGB root
ball, baseline k-means cells) and each later point is one round processed by OCGB (default
parameters plus overrides) and by every baseline. Per system the report gives the ledger
coverage 1 - mean(err), the set-level coverage 1 - mean(miss), both restricted to each of
the two point groups, and the fractions of the actions [accept, defer, abstain] in each
group; for OCGB also the number of alive balls, the number of slices, the event counts and
the largest per-ball |miscoverage - alpha| over balls with more than 500 rounds.

Output: {out}/shell_{name}_s{seed}.json

Usage:
    python exp_shell.py --name periodic --out results
    python exp_shell.py --name annulus --seed 0 --out results
    python exp_shell.py --name cluster --seed 0 --override '{"gov_mode": "off"}' --out results/gov_off
"""
from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import os
import sys
import warnings

import numpy as np

from exp_common import make_baselines, to_jsonable
from ocgb import OCGB, OCGBParams

NAMES = ("periodic", "annulus", "cluster")
WARM_N = 1000                       # warm-up points of the annulus and cluster streams
ACTIONS = ("accept", "defer", "abstain")
_ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}
BASELINES = ("global", "perball")
K_BASELINE = 8                      # default number of k-means cells of the baselines
MIN_BALL_ROUNDS = 500               # balls entering the worst per-ball ledger gap
PERIODIC_B = 3.0                    # score truncation of the periodic construction
CORE_SCORE = 0.5                    # periodic: score of a core round
SHELL_SCORE = 2.0                   # periodic: score of a shell round
N_CORE = 9                          # periodic: core rounds per cycle, followed by one shell round
_STREAM_TAG = {"annulus": 1, "cluster": 2}   # stream generator: default_rng([seed, tag])


# ---------------------------------------------------------------- parameters
def _coerce(default, value, name):
    """Convert `value` (typically parsed from JSON) to the type of the default value."""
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


def _periodic_kwargs(overrides):
    """Overrides of the periodic construction: keyword arguments of run_periodic."""
    if overrides is None:
        return {}
    if not isinstance(overrides, dict):
        raise TypeError(f"overrides must be a dict, got {type(overrides).__name__}")
    defaults = {k: v.default for k, v in inspect.signature(run_periodic).parameters.items()}
    unknown = sorted(str(k) for k in overrides if k not in defaults)
    if unknown:
        raise ValueError(f"unknown periodic argument(s): {', '.join(unknown)} "
                         f"(allowed: {', '.join(defaults)})")
    return {k: _coerce(defaults[k], v, k) for k, v in overrides.items()}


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


# ---------------------------------------------------------------- periodic construction
def run_periodic(alpha=0.10, eta=0.02, theta0=1.0, n_periods=2000) -> dict:
    """ACI recursion of a single slice on the deterministic core/shell score cycle."""
    alpha, eta, theta0, n_periods = float(alpha), float(eta), float(theta0), int(n_periods)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if eta <= 0.0:
        raise ValueError(f"eta must be positive, got {eta}")
    if n_periods < 1:
        raise ValueError(f"n_periods must be at least 1, got {n_periods}")
    B = PERIODIC_B
    cycle = [min(CORE_SCORE, B)] * N_CORE + [min(SHELL_SCORE, B)]
    theta = theta0
    theta_min = theta_max = theta
    err_core = err_shell = 0
    for _ in range(n_periods):
        for j, s in enumerate(cycle):
            err = 1 if s > theta else 0
            if j < N_CORE:
                err_core += err
            else:
                err_shell += err
            theta += eta * (err - alpha)
            theta_min = min(theta_min, theta)
            theta_max = max(theta_max, theta)
    n_core, n_shell = N_CORE * n_periods, n_periods
    n = n_core + n_shell
    miscov = (err_core + err_shell) / n
    C = max(B + eta * (1.0 - alpha) - theta0, theta0 + eta * alpha)
    bound = C / (eta * n)
    gap = abs(miscov - alpha)
    return {
        "exp": "shell", "name": "periodic",
        "alpha": alpha, "eta": eta, "theta0": theta0, "B": B, "n_periods": n_periods,
        "cycle_length": N_CORE + 1, "core_score": CORE_SCORE, "shell_score": SHELL_SCORE,
        "n_rounds": n, "n_core": n_core, "n_shell": n_shell,
        "ledger_miscoverage": miscov,
        "core_miscoverage": err_core / n_core,
        "shell_miscoverage": err_shell / n_shell,
        "theta_min": theta_min, "theta_max": theta_max, "theta_final": theta,
        # (theta_{n+1} - theta_1) / (eta * n), which equals ledger_miscoverage - alpha
        "telescoping_term": (theta - theta0) / (eta * n),
        "bound_C": C, "bound": bound, "abs_gap": gap, "within_bound": bool(gap <= bound),
    }


# ---------------------------------------------------------------- streams
def _stream_rng(seed, name):
    return np.random.default_rng([int(seed), _STREAM_TAG[name]])


def _check_stream(T, d, frac, frac_name):
    if T <= WARM_N:
        raise ValueError(f"T must exceed the warm-up length {WARM_N}, got {T}")
    if d < 1:
        raise ValueError(f"d must be at least 1, got {d}")
    if not 0.0 <= frac <= 1.0:
        raise ValueError(f"{frac_name} must lie in [0, 1], got {frac}")


def _annulus_stream(seed, T, d, core_sd, ring_radius, ring_sd, ring_frac):
    rng = _stream_rng(seed, "annulus")
    is_ring = rng.random(T) < ring_frac
    core = core_sd * rng.standard_normal((T, d))
    u = rng.standard_normal((T, d))
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), np.finfo(float).tiny)
    radius = ring_radius * (1.0 + ring_sd * rng.standard_normal(T))
    X = np.where(is_ring[:, None], radius[:, None] * u, core)
    return X, is_ring


def _cluster_stream(seed, T, d, minority_frac, separation):
    rng = _stream_rng(seed, "cluster")
    is_minority = rng.random(T) < minority_frac
    X = rng.standard_normal((T, d))
    X[is_minority, 0] += separation
    return X, is_minority


# ---------------------------------------------------------------- evaluation
def _run(step, X_eval):
    """Stream X_eval through `step`; per-round err, miss and action-index arrays (miss and
    actions are None when the system does not report them)."""
    n = X_eval.shape[0]
    err = np.zeros(n, dtype=np.int8)
    miss = np.zeros(n, dtype=np.int8)
    act = np.zeros(n, dtype=np.int8)
    has_miss = has_act = True
    for i in range(n):
        r = step(X_eval[i])
        err[i] = 1 if r["err"] else 0
        m = r.get("miss")
        if m is None:
            has_miss = False
        elif m:
            miss[i] = 1
        a = r.get("action")
        if a is None:
            has_act = False
        else:
            try:
                act[i] = _ACTION_INDEX[a]
            except KeyError:
                raise ValueError(f"unknown action {a!r}") from None
    return err, (miss if has_miss else None), (act if has_act else None)


def _coverage(flags, mask=None):
    """1 - mean of a 0/1 array, optionally restricted to `mask`; None when undefined."""
    if flags is None:
        return None
    sel = flags if mask is None else flags[mask]
    return float(1.0 - sel.mean()) if sel.size else None


def _action_fractions(act, mask):
    if act is None:
        return None
    sel = act[mask]
    if sel.size == 0:
        return None
    counts = np.bincount(sel.astype(np.intp), minlength=len(ACTIONS))
    return [float(c) / sel.size for c in counts]


def _system_report(err, miss, act, masks):
    rep = {"ledger_coverage": _coverage(err), "set_coverage": _coverage(miss)}
    for g, m in masks.items():
        rep[f"ledger_coverage_{g}"] = _coverage(err, m)
    for g, m in masks.items():
        rep[f"set_coverage_{g}"] = _coverage(miss, m)
    for g, m in masks.items():
        rep[f"actions_{g}"] = _action_fractions(act, m)
    return rep


def _ocgb_extras(model, alpha):
    stats = model.slice_stats()
    big = [r for r in model.ledger_report() if r["rounds"] > MIN_BALL_ROUNDS]
    gaps = [abs(r["miscov"] - alpha) for r in big]
    return {
        "n_alive": int(model.n_alive()),
        "slices": int(stats["slices"]),
        "events": dict(stats["events"]),
        "worst_ball_gap": max(gaps) if gaps else None,
        f"n_balls_over_{MIN_BALL_ROUNDS}": len(big),
        f"balls_over_{MIN_BALL_ROUNDS}": [
            {"bid": r["bid"], "rounds": r["rounds"], "miscov": r["miscov"], "alive": r["alive"],
             "center": model.balls[r["bid"]].center, "sigma": model.balls[r["bid"]].sigma}
            for r in big],
    }


def _evaluate(name, X, flag, groups, seed, overrides, baseline_ks, stream):
    """OCGB and the baselines on X. `flag` marks the points of groups[0]; `baseline_ks`
    lists (name suffix, number of k-means cells) pairs."""
    p = _make_params(seed, overrides)
    T, d = X.shape
    X_warm, X_eval = X[:WARM_N], X[WARM_N:]
    f_eval = np.asarray(flag[WARM_N:], dtype=bool)
    masks = {groups[0]: f_eval, groups[1]: ~f_eval}

    model = OCGB(p, d)
    model.init_root(X_warm)
    ocgb_rep = _system_report(*_run(model.update, X_eval), masks)
    ocgb_rep.update(_ocgb_extras(model, p.alpha))
    systems = {"ocgb": ocgb_rep}

    cells = {}
    for suffix, K in baseline_ks:
        bls, centers, scales = make_baselines(X_warm, p, seed, K=K, which=BASELINES)
        for b in BASELINES:
            systems[b + suffix] = _system_report(*_run(bls[b].step, X_eval), masks)
        cells[f"K{K}"] = {"centers": centers, "scales": scales}

    return _finalize({
        "exp": "shell", "name": name, "seed": seed, "T": T, "d": d, "warm_n": WARM_N,
        "n_eval": int(X_eval.shape[0]), "stream": stream, "groups": list(groups),
        "n_group": {g: int(m.sum()) for g, m in masks.items()},
        "action_order": list(ACTIONS), "alpha": p.alpha, "beta": p.beta,
        "params": dataclasses.asdict(p), "overrides": overrides or {},
        "systems": systems, "baseline_cells": cells,
    })


# ---------------------------------------------------------------- i.i.d. constructions
def run_annulus(seed, T=60000, d=2, core_sd=0.3, ring_radius=2.0, ring_sd=0.05, ring_frac=0.10,
                overrides=None) -> dict:
    """Core-plus-ring stream: OCGB versus the "global" and "perball" baselines (K = 8)."""
    seed, T, d = int(seed), int(T), int(d)
    core_sd, ring_radius = float(core_sd), float(ring_radius)
    ring_sd, ring_frac = float(ring_sd), float(ring_frac)
    _check_stream(T, d, ring_frac, "ring_frac")
    X, is_ring = _annulus_stream(seed, T, d, core_sd, ring_radius, ring_sd, ring_frac)
    stream = {"core_sd": core_sd, "ring_radius": ring_radius, "ring_sd": ring_sd,
              "ring_frac": ring_frac}
    return _evaluate("annulus", X, is_ring, ("ring", "core"), seed, overrides,
                     (("", K_BASELINE),), stream)


def run_cluster(seed, T=60000, d=2, minority_frac=0.10, separation=8.0, overrides=None) -> dict:
    """Majority-plus-minority stream: OCGB versus the baselines on K = 1 and K = 8 cells."""
    seed, T, d = int(seed), int(T), int(d)
    minority_frac, separation = float(minority_frac), float(separation)
    _check_stream(T, d, minority_frac, "minority_frac")
    X, is_minority = _cluster_stream(seed, T, d, minority_frac, separation)
    stream = {"minority_frac": minority_frac, "separation": separation}
    return _evaluate("cluster", X, is_minority, ("minority", "majority"), seed, overrides,
                     (("_K1", 1), ("", K_BASELINE)), stream)


# ---------------------------------------------------------------- dispatcher
def run_shell(name: str, seed: int = 0, overrides: dict | None = None,
              out: str | None = None, force: bool = False) -> dict:
    """Run the construction `name` and write/load {out}/shell_{name}_s{seed}.json.

    For "annulus" and "cluster" the overrides are OCGBParams fields; for "periodic" they are
    keyword arguments of run_periodic (alpha, eta, theta0, n_periods) and the seed only
    enters the file name.
    """
    if name not in NAMES:
        raise ValueError(f"name must be one of {NAMES}, got {name!r}")
    seed = int(seed)
    kwargs = {}
    if name == "periodic":
        kwargs = _periodic_kwargs(overrides)
    else:
        _make_params(seed, overrides)          # validates the overrides before any work
    path = None if out is None else os.path.join(out, f"shell_{name}_s{seed}.json")
    if path is not None and os.path.exists(path) and not force:
        return _load(path, None if overrides is None else {"overrides": _finalize(overrides)})
    if name == "periodic":
        res = run_periodic(**kwargs)
    elif name == "annulus":
        res = run_annulus(seed, overrides=overrides)
    else:
        res = run_cluster(seed, overrides=overrides)
    res = dict(res)
    res["seed"] = seed
    res["overrides"] = overrides or {}
    res = _finalize(res)
    _save(path, res)
    return res


# ---------------------------------------------------------------- CLI
def _fmt(v, spec=".4f"):
    return "-" if v is None else format(v, spec)


def _print_summary(res, path):
    if res["name"] == "periodic":
        print(f"shell periodic: ledger miscoverage {_fmt(res['ledger_miscoverage'])} "
              f"(alpha {_fmt(res['alpha'])}), core {_fmt(res['core_miscoverage'])}, "
              f"shell {_fmt(res['shell_miscoverage'])}; theta in [{_fmt(res['theta_min'])}, "
              f"{_fmt(res['theta_max'])}]; |gap| {_fmt(res['abs_gap'], '.3e')} <= bound "
              f"{_fmt(res['bound'], '.3e')}: {res['within_bound']}")
    else:
        g1, g0 = res["groups"]
        cols = [("ledger", "ledger_coverage"), ("set", "set_coverage"),
                (f"ledger_{g1}", f"ledger_coverage_{g1}"),
                (f"ledger_{g0}", f"ledger_coverage_{g0}"),
                (f"set_{g1}", f"set_coverage_{g1}"), (f"set_{g0}", f"set_coverage_{g0}")]
        w = max(len(h) for h, _ in cols) + 2
        counts = ", ".join(f"n_{g}={n}" for g, n in res["n_group"].items())
        print(f"shell {res['name']} seed={res['seed']}: n_eval={res['n_eval']}, {counts}")
        print(f"{'system':<12}" + "".join(f"{h:>{w}}" for h, _ in cols)
              + f"  [accept/defer/abstain] on {g1}")
        for name, s in res["systems"].items():
            acts = s.get(f"actions_{g1}")
            acts_txt = "-" if acts is None else "/".join(_fmt(a, ".3f") for a in acts)
            print(f"{name:<12}" + "".join(f"{_fmt(s.get(k)):>{w}}" for _, k in cols)
                  + f"  {acts_txt}")
        o = res["systems"]["ocgb"]
        print(f"ocgb: alive {o['n_alive']}, slices {o['slices']}, events {o['events']}, "
              f"worst per-ball |miscov - alpha| {_fmt(o['worst_ball_gap'])}")
    if path is not None:
        print(f"-> {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="What a calibrated per-ball ledger does and does not certify: "
                    "periodic, annulus and cluster constructions.")
    ap.add_argument("--name", choices=NAMES, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--override", default=None,
                    help="JSON object: OCGBParams fields (annulus, cluster) or run_periodic "
                         "arguments (periodic)")
    ap.add_argument("--out", default="results", help="output directory")
    ap.add_argument("--force", action="store_true", help="recompute when the output file exists")
    args = ap.parse_args(argv)
    overrides = None
    try:
        overrides = _parse_override(args.override)
        if args.name == "periodic":
            _periodic_kwargs(overrides)
        else:
            _make_params(args.seed, overrides)
    except (ValueError, TypeError) as exc:
        ap.error(str(exc))
    res = run_shell(args.name, seed=args.seed, overrides=overrides, out=args.out,
                    force=args.force)
    _print_summary(res, os.path.join(args.out, f"shell_{args.name}_s{args.seed}.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
