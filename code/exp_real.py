"""Real-stream experiment: OCGB and frozen-structure baselines on real data streams.

Streams (see `load_stream`):
  elec2                     Elec2 electricity market, 5 numeric features
  insects                   INSECTS abrupt (balanced), 33 sensor features
  airlines                  Airlines, departure time and flight length (first 60000 rows)
  yearbook16/32/64          Yearbook portraits in year order, PCA to 16/32/64 dimensions
  cifar10c_gaussian_noise   image features of the clean CIFAR-10 test set followed by
  cifar10c_fog              CIFAR-10-C severities 1..5 of one corruption

Preprocessing is fitted on the warm-up prefix only: PCA when the stream defines a PCA
dimension, then per-feature standardization. OCGB is initialised on the warm-up prefix and
the baselines of `exp_common.make_baselines` (global, per-cell and static ACI, NexCP and
DtACI on a frozen k-means structure) are built from the same prefix. Every later row is
processed once by every system, in stream order.

Recorded for every evaluated round and system: the ledger error, the set-level miss, the
three-way action (accept / defer / abstain) and whether the tracker of the assigned ball or
cell was saturated before the update. Recorded periodically: Monte-Carlo volumes of the
level-alpha unions, the number of alive OCGB balls, feature-shuffled probes (queried by
every system and never fed to any of them), OCGB structural events and newly rejected e-BH
hypotheses.

The summary is written as strict JSON to `{out}/real_{stream}_{variant}_s{seed}.json`.

Usage:
  python exp_real.py --stream elec2 --seed 1
  python exp_real.py --stream yearbook64 --variant gov_off --override '{"gov_mode": "off"}'
  python exp_real.py --stream cifar10c_fog --ocgb-only --no-probes --max-T 12000 --out smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, fields

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from exp_common import make_baselines, ocgb_balls, to_jsonable, union_volume
from ocgb import OCGB, OCGBParams

SYSTEMS = ("ocgb", "global", "perball", "static", "nexcp", "dtaci")
STREAMS = ("elec2", "insects", "airlines", "yearbook16", "yearbook32", "yearbook64",
           "cifar10c_gaussian_noise", "cifar10c_fog")
ACTIONS = ("accept", "defer", "abstain")
ACTION_CODE = {a: i for i, a in enumerate(ACTIONS)}
SIGNAL_KINDS = ("birth", "split", "merge", "D1", "D2")       # model events kept as signals
EVENT_KINDS = ("birth", "split", "merge", "D1", "D2", "rescale")

SNAP_EVERY = 500      # rounds between volume / n_alive snapshots (also the curve points)
VOL_SAMPLES = 2000    # Monte-Carlo samples per union-volume estimate
PROBE_EVERY = 20      # rounds between probes
PROBE_WINDOW = 1000   # probe coordinates are copied from the last PROBE_WINDOW rows
PROBE_TAG = 4241      # second entropy word of the probe generator
EBH_EVERY = 25        # rounds between e-BH checks
CURVE_WINDOW = 2000   # rolling window of the coverage curves
N_BLOCKS = 10         # consecutive blocks of the block-wise summaries
MIN_SEGMENT = 30      # segments with fewer evaluated rounds are omitted
STD_FLOOR = 1e-6      # warm-up std below which a feature is centred but not scaled
DIGITS = 5            # rounding of coverages, rates and action fractions

_VARIANT_RE = re.compile(r"[A-Za-z0-9_.,=+-]+")


# ---------------------------------------------------------------- data
def default_data_root() -> str:
    """$OCGB_DATA if set, else `<directory of this file>/../data`."""
    env = os.environ.get("OCGB_DATA")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, os.pardir, "data"))


def _as_float(frame: pd.DataFrame) -> np.ndarray:
    return frame.to_numpy(dtype=np.float64, na_value=np.nan)


def _drop_nonfinite(X: np.ndarray) -> tuple[np.ndarray, int]:
    keep = np.isfinite(X).all(axis=1)
    return X[keep], int(keep.size - np.count_nonzero(keep))


def _require_finite(X: np.ndarray, name: str) -> None:
    if not np.isfinite(X).all():
        raise ValueError(f"stream {name!r} contains non-finite values")


def load_stream(name: str, data_root: str | None = None) -> dict:
    """Raw stream `name` read from `data_root` (default: `default_data_root()`).

    Files: electricity.csv, insects_abrupt_balanced.csv, airlines.parquet,
    yearbook_gray_f64.npz, cifar10c_feats/feat_clean.npy, cifar10c_feats/feat_<corruption>.npy.

    Returns dict(X, segment, segment_names, warm_n, pca_dim, desc): X is the raw (T, d0)
    float64 array in stream order, `segment` an int label per row (None for the tabular
    streams), `segment_names` maps labels to names, `warm_n` is the warm-up length and
    `pca_dim` the PCA dimension (None: no PCA). Rows of the tabular streams that contain
    non-finite values are dropped; the other streams must be finite.
    """
    root = default_data_root() if data_root is None else data_root
    segment, seg_names, pca_dim = None, None, None
    if name in ("elec2", "insects", "airlines"):
        if name == "elec2":
            cols = ["nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
            X = _as_float(pd.read_csv(os.path.join(root, "electricity.csv"), usecols=cols)[cols])
            desc = "Elec2 electricity market: " + ", ".join(cols)
        elif name == "insects":
            df = pd.read_csv(os.path.join(root, "insects_abrupt_balanced.csv"), header=None)
            if df.shape[1] < 34:
                raise ValueError(f"insects_abrupt_balanced.csv has {df.shape[1]} columns; "
                                 "expected 33 features followed by a class label")
            X = _as_float(df.iloc[:, :33])
            desc = "INSECTS abrupt (balanced): 33 sensor features"
        else:
            cols = ["Time", "Length"]
            df = pd.read_parquet(os.path.join(root, "airlines.parquet"), columns=cols)[cols]
            X = _as_float(df.iloc[:60000])
            desc = "Airlines: departure Time and flight Length, first 60000 rows"
        X, n_drop = _drop_nonfinite(X)
        desc += f"; {n_drop} rows with non-finite values dropped"
        warm_n = min(2000, len(X) // 10)
    elif name in ("yearbook16", "yearbook32", "yearbook64"):
        pca_dim = int(name[len("yearbook"):])
        with np.load(os.path.join(root, "yearbook_gray_f64.npz")) as z:
            X_all = np.asarray(z["X"], dtype=np.float64)
            year = np.asarray(z["year"]).astype(np.int64)
        if X_all.ndim != 2 or len(X_all) != len(year):
            raise ValueError("yearbook_gray_f64.npz: X must be (N, D) with one year per row")
        rng = np.random.default_rng(0)
        order = []
        for y in np.unique(year):                       # years in increasing order
            rows = np.flatnonzero(year == y)            # stored within-year order
            order.append(rows[rng.permutation(len(rows))])
        order = np.concatenate(order)
        X, segment = X_all[order], year[order]
        _require_finite(X, name)
        seg_names = {int(y): str(int(y)) for y in np.unique(year)}
        warm_n = min(2500, len(X) // 8)
        desc = (f"Yearbook: {X.shape[1]} grayscale pixels per portrait, years "
                f"{int(year.min())}-{int(year.max())} in increasing order, shuffled within "
                f"each year; PCA to {pca_dim} dimensions")
    elif name in ("cifar10c_gaussian_noise", "cifar10c_fog"):
        corruption = name[len("cifar10c_"):]
        fdir = os.path.join(root, "cifar10c_feats")
        clean = np.load(os.path.join(fdir, "feat_clean.npy")).astype(np.float64)
        corrupt = np.load(os.path.join(fdir, f"feat_{corruption}.npy")).astype(np.float64)
        if (clean.ndim != 2 or corrupt.ndim != 2 or clean.shape[1] != corrupt.shape[1]
                or len(corrupt) == 0 or len(corrupt) % 5):
            raise ValueError(f"{name}: expected clean (N, D) and corrupted (5M, D) feature arrays")
        n_sev = len(corrupt) // 5
        X = np.concatenate([clean, corrupt], axis=0)
        _require_finite(X, name)
        segment = np.concatenate([np.zeros(len(clean), np.int64),
                                  np.repeat(np.arange(1, 6, dtype=np.int64), n_sev)])
        seg_names = {0: "clean", **{k: f"sev{k}" for k in range(1, 6)}}
        warm_n = 2000
        desc = (f"CIFAR-10 -> CIFAR-10-C {corruption}: {X.shape[1]}-d image features, "
                f"{len(clean)} clean rows then severities 1..5 ({n_sev} rows each)")
    else:
        raise ValueError(f"unknown stream {name!r}; expected one of {', '.join(STREAMS)}")
    return {"X": X, "segment": segment, "segment_names": seg_names, "warm_n": int(warm_n),
            "pca_dim": pca_dim, "desc": desc}


def preprocess(X: np.ndarray, warm_n: int, pca_dim: int | None,
               seed: int) -> tuple[np.ndarray, dict]:
    """PCA (when `pca_dim`) then standardization, both fitted on the first `warm_n` rows.

    Features whose warm-up standard deviation is below STD_FLOOR are centred and left
    unscaled. Returns the transformed stream and a description of the transformation.
    """
    info = {"d_raw": int(X.shape[1]), "pca_dim": pca_dim, "pca_explained_var": None}
    if pca_dim:
        pca = PCA(n_components=int(pca_dim), random_state=seed)
        pca.fit(X[:warm_n])
        X = pca.transform(X)
        info["pca_explained_var"] = float(np.sum(pca.explained_variance_ratio_))
    mu = X[:warm_n].mean(axis=0)
    sd = X[:warm_n].std(axis=0)
    flat = sd < STD_FLOOR
    X = (X - mu) / np.where(flat, 1.0, sd)
    info["n_unscaled"] = int(np.count_nonzero(flat))
    return np.ascontiguousarray(X, dtype=np.float64), info


# ---------------------------------------------------------------- configuration
def make_params(seed: int, overrides: dict | None = None) -> OCGBParams:
    """OCGBParams(seed=seed) with `overrides` applied by setattr; unknown fields raise."""
    p = OCGBParams(seed=seed)
    known = {f.name for f in fields(OCGBParams)}
    for key, val in (overrides or {}).items():
        if key not in known:
            raise ValueError(f"unknown OCGBParams field {key!r}")
        if isinstance(getattr(p, key), tuple) and isinstance(val, list):
            val = tuple(val)                            # JSON arrays for tuple-valued fields
        setattr(p, key, val)
    return p


def _check_systems(systems) -> tuple[str, ...]:
    systems = (systems,) if isinstance(systems, str) else tuple(systems)
    if not systems or len(set(systems)) != len(systems) or any(s not in SYSTEMS for s in systems):
        raise ValueError(f"systems must be distinct entries of {SYSTEMS}; got {systems}")
    return systems


# ---------------------------------------------------------------- summaries
def _coverage(e: np.ndarray):
    """1 - mean of a 0/1 array; None if it is empty or holds an unavailable (-1) entry."""
    if e.size == 0 or bool((e < 0).any()):
        return None
    return round(1.0 - float(e.mean()), DIGITS)


def _rate(a: np.ndarray):
    return round(float(a.mean()), DIGITS) if a.size else None


def _fractions(codes: np.ndarray):
    """[accept, defer, abstain] fractions of an action-code array; None if empty or unavailable."""
    if codes.size == 0 or bool((codes < 0).any()):
        return None
    counts = np.bincount(codes.astype(np.int64), minlength=len(ACTIONS))
    return [round(float(c) / codes.size, DIGITS) for c in counts]


def _mean_finite(values, digits: int = 4):
    v = [float(x) for x in values if x is not None and math.isfinite(x)]
    return round(float(np.mean(v)), digits) if v else None


def _coverage_summary(err: np.ndarray, miss: np.ndarray, sat: np.ndarray) -> dict:
    blocks = [_coverage(b) for b in np.array_split(err, N_BLOCKS)]
    known = [b for b in blocks if b is not None]
    return {"ledger": _coverage(err), "set": _coverage(miss), "sat": _rate(sat),
            "blocks": blocks,
            "set_blocks": [_coverage(b) for b in np.array_split(miss, N_BLOCKS)],
            "block_min": min(known) if known else None,
            "block_max": max(known) if known else None}


def _segment_summary(seg_eval: np.ndarray, names: dict | None, systems, err: dict, miss: dict,
                     act: dict) -> dict:
    """Per-segment coverages and action rates, in increasing label order."""
    labels, counts = np.unique(seg_eval, return_counts=True)
    keep = [(int(lab), int(c)) for lab, c in zip(labels, counts) if c >= MIN_SEGMENT]
    masks = [seg_eval == lab for lab, _ in keep]
    out = {"names": [(names or {}).get(lab, str(lab)) for lab, _ in keep],
           "n": [c for _, c in keep]}
    for s in systems:
        fr = [_fractions(act[s][m]) for m in masks]
        out[s] = {"ledger": [_coverage(err[s][m]) for m in masks],
                  "set": [_coverage(miss[s][m]) for m in masks],
                  "abstain": [None if f is None else f[2] for f in fr],
                  "accept": [None if f is None else f[0] for f in fr]}
    return out


def _probe_summary(n: int, counts: dict, systems) -> dict:
    """Probe count and, per system, the [accept, defer, abstain] fractions of the probes."""
    out = {"n": n}
    for s in systems:
        out[s] = [round(c / n, DIGITS) for c in counts[s]] if n else None
    return out


def _ocgb_summary(model: OCGB, p: OCGBParams, n_eval: int, alive_sum: int,
                  alive_max: int) -> dict:
    events = dict.fromkeys(EVENT_KINDS, 0)
    for _, kind, _ in model.events:
        events[kind] = events.get(kind, 0) + 1
    balls = list(model.balls.values())
    long_lived = [b.err_sum / b.rounds for b in balls if b.rounds > 500]
    # per-ball ledger deviation |err_sum - alpha * rounds| scaled by eta / (B + eta)
    ratios = [abs(b.err_sum - p.alpha * b.rounds) * p.eta / (p.B + p.eta)
              for b in balls if b.rounds >= 1]
    return {
        "n_alive_final": int(model.n_alive()),
        "n_alive_mean": round(alive_sum / n_eval, 3),
        "n_alive_max": int(alive_max),
        "slices": len(model.balls),
        "events": events,
        "slice_stats": model.slice_stats(),
        "worst_ball_miscov": round(max(long_lived), DIGITS) if long_lived else None,
        "max_ledger_ratio": round(max(ratios), 6) if ratios else None,
        "budget_bound": round(len(model.balls) * (p.B + p.eta) / (p.eta * n_eval), 6),
        "births_per_10k": round(1e4 * events["birth"] / n_eval, 4),
        "memory_floats": int(model.memory_floats()),
        "tokens_left": float(model.tokens),
    }


def _max_evalue(model: OCGB):
    """Largest certified mixture e-value (None when no ball of the e-BH family has a checkpoint)."""
    ev = model.drift_evalues(certified=True)
    return float(max(ev.values())) if ev else None


def _curves(systems, err: dict, vols: dict, snap_t: list, snap_alive, warm_n: int) -> dict:
    """Rolling ledger coverage over the last CURVE_WINDOW rounds at every snapshot."""
    ledger = {}
    for s in systems:
        csum = np.concatenate(([0], np.cumsum(err[s], dtype=np.int64)))
        vals = []
        for t in snap_t:
            hi = t - warm_n + 1                         # rounds processed up to stream index t
            lo = max(0, hi - CURVE_WINDOW)
            vals.append(round(1.0 - float(csum[hi] - csum[lo]) / (hi - lo), DIGITS))
        ledger[s] = vals
    return {"t": list(snap_t), "window": CURVE_WINDOW, "ledger": ledger,
            "volume": {s: [None if v is None else round(float(v), 4) for v in vols[s]]
                       for s in systems},
            "n_alive": snap_alive}


# ---------------------------------------------------------------- output
def _write_json(path: str, obj) -> None:
    """Write strict JSON (no NaN or infinity) through a temporary file and an atomic rename."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def _cache_mismatch(res: dict, overrides: dict, systems: tuple, probes: bool, curves: bool,
                    max_T: int | None) -> list[str]:
    """Differences between a stored result and the requested configuration."""
    msgs = []
    want = json.dumps(to_jsonable(overrides), sort_keys=True)
    if json.dumps(res.get("overrides"), sort_keys=True) != want:
        msgs.append(f"stored overrides {res.get('overrides')} differ from the requested {overrides}")
    if res.get("max_T") != max_T:
        msgs.append(f"stored max_T={res.get('max_T')} differs from the requested max_T={max_T}")
    stored = list(res.get("coverage") or {})
    if stored != list(systems):
        msgs.append(f"stored systems {stored} differ from the requested {list(systems)}")
    if probes and res.get("probes") is None:
        msgs.append("stored result has no probes")
    if curves and res.get("curves") is None:
        msgs.append("stored result has no curves")
    return msgs


def digest(res: dict, path: str | None = None, cached: bool = False) -> str:
    """Compact one-line digest of a result."""
    def fmt(v, spec=".4f"):
        return "na" if v is None else format(v, spec)

    cov = res.get("coverage") or {}
    parts = [f"{'[cached] ' if cached else ''}real {res.get('stream')}/{res.get('variant')} "
             f"s{res.get('seed')} T={res.get('T')} d={res.get('d')}",
             "ledger " + " ".join(f"{s}={fmt(c.get('ledger'))}" for s, c in cov.items()),
             "set " + " ".join(f"{s}={fmt(c.get('set'))}" for s, c in cov.items())]
    oc = res.get("ocgb")
    if oc:
        ev = oc.get("events") or {}
        parts.append(f"ocgb alive={oc.get('n_alive_final')} slices={oc.get('slices')} "
                     + " ".join(f"{k}={ev.get(k, 0)}" for k in SIGNAL_KINDS)
                     + f" maxE={fmt(res.get('max_evalue'), '.3g')}")
    secs = [v for v in (res.get("time_s") or {}).values() if v is not None]
    parts.append(f"update {sum(secs):.1f}s")
    line = " | ".join(parts)
    return f"{line} -> {path}" if path else line


# ---------------------------------------------------------------- experiment
def run_real(stream: str, seed: int = 1, variant: str = "default", overrides: dict | None = None,
             systems: tuple[str, ...] = SYSTEMS, probes: bool = True, curves: bool = False,
             max_T: int | None = None, data_root: str | None = None, out: str | None = None,
             force: bool = False) -> dict:
    """Run `systems` on `stream` and return the JSON-ready summary.

    `overrides` sets OCGBParams fields (unknown names raise); `variant` labels the
    configuration in the output name. With `out`, the summary is written to
    `{out}/real_{stream}_{variant}_s{seed}.json`, and an existing file is loaded and
    returned instead unless `force`. `max_T` caps the number of stream rows processed
    (warm-up included); the warm-up length and the preprocessing are those of the full
    stream, so the per-round records of a capped run equal the first rounds of a full run.
    The volume snapshots of one round share a single generator, used by the systems in the
    order of `systems`.
    """
    if stream not in STREAMS:
        raise ValueError(f"unknown stream {stream!r}; expected one of {', '.join(STREAMS)}")
    if not isinstance(variant, str) or not _VARIANT_RE.fullmatch(variant):
        raise ValueError(f"variant {variant!r} must match {_VARIANT_RE.pattern}")
    systems = _check_systems(systems)
    overrides = dict(overrides or {})
    p = make_params(seed, overrides)

    path = None
    if out is not None:
        path = os.path.join(out, f"real_{stream}_{variant}_s{seed}.json")
        if os.path.exists(path) and not force:
            with open(path) as f:
                res = json.load(f)
            for msg in _cache_mismatch(res, overrides, systems, probes, curves, max_T):
                print(f"warning: {path}: {msg}", file=sys.stderr)
            print(digest(res, path, cached=True))
            return res

    # ---- data
    data = load_stream(stream, data_root)
    warm_n = data["warm_n"]
    X_raw = data.pop("X")
    X, prep = preprocess(X_raw, warm_n, data["pca_dim"], seed)
    del X_raw
    T_full = int(X.shape[0])
    T = T_full if max_T is None else min(T_full, int(max_T))
    if T <= warm_n:
        raise ValueError(f"{stream}: {T} rows leave no evaluation round after a warm-up of {warm_n}")
    X = X[:T]
    d = int(X.shape[1])
    n_eval = T - warm_n
    seg = None if data["segment"] is None else np.asarray(data["segment"])[:T]

    # ---- systems
    model = None
    if "ocgb" in systems:
        model = OCGB(p, d)
        model.init_root(X[:warm_n])
    base = tuple(s for s in systems if s != "ocgb")
    bls = {}
    if base:
        built, _, _ = make_baselines(X[:warm_n], p, seed, which=base)
        bls = {s: built[s] for s in base}

    # ---- per-round records (-1 marks an unavailable entry)
    err = {s: np.zeros(n_eval, np.int8) for s in systems}
    miss = {s: np.full(n_eval, -1, np.int8) for s in systems}
    act = {s: np.full(n_eval, -1, np.int8) for s in systems}
    sat = {s: np.zeros(n_eval, np.int8) for s in systems}
    secs = dict.fromkeys(systems, 0.0)
    vols = {s: [] for s in systems}
    snap_t, snap_alive = [], []
    probe_rng = np.random.default_rng([seed, PROBE_TAG])
    probe_counts = {s: [0] * len(ACTIONS) for s in systems}
    n_probes = 0
    cols = np.arange(d)
    signals, prev_rej = [], set()
    n_seen = len(model.events) if model is not None else 0
    alive_sum = alive_max = n_alive = 0
    B = p.B
    clock = time.perf_counter

    # Each round: every system processes row t (timed), then OCGB signals are collected,
    # then the periodic volume snapshot and probe are taken on the post-update state.
    for i in range(n_eval):
        t = warm_n + i
        x = X[t]
        for s in systems:
            if s == "ocgb":
                t0 = clock()
                info = model.update(x)
                secs[s] += clock() - t0
                err[s][i] = info["err"]
                if info.get("miss") is not None:
                    miss[s][i] = bool(info["miss"])
                if info.get("action") is not None:
                    act[s][i] = ACTION_CODE[info["action"]]
                theta_pre = None if info["birth"] else info.get("theta_pre")
                sat[s][i] = theta_pre is not None and theta_pre >= B
            else:
                t0 = clock()
                r = bls[s].step(x)
                secs[s] += clock() - t0
                err[s][i] = r["err"]
                miss[s][i] = bool(r["miss"])
                act[s][i] = ACTION_CODE[r["action"]]
                sat[s][i] = bool(r["sat"])

        if model is not None:
            if len(model.events) > n_seen:
                for ev_t, kind, _ in model.events[n_seen:]:
                    if kind in SIGNAL_KINDS:
                        signals.append([warm_n + int(ev_t) - 1, kind])   # model round -> row
                n_seen = len(model.events)
            n_alive = model.n_alive()
            alive_sum += n_alive
            alive_max = max(alive_max, n_alive)
            if i % EBH_EVERY == 0:
                rej = set(model.ebh_alarms())
                signals.extend([t, "ebh"] for _ in rej - prev_rej)
                prev_rej = rej

        if i % SNAP_EVERY == 0:
            vr = np.random.default_rng(t)
            for s in systems:
                centers, radii = (ocgb_balls(model, level="alpha") if s == "ocgb"
                                  else bls[s].balls(level="alpha"))
                vols[s].append(union_volume(centers, radii, vr, n=VOL_SAMPLES))
            snap_t.append(t)
            if model is not None:
                snap_alive.append(n_alive)

        if probes and i % PROBE_EVERY == 0:
            rows = probe_rng.integers(max(0, t - PROBE_WINDOW + 1), t + 1, size=d)
            z = X[rows, cols]                           # coordinate j copied from row rows[j]
            n_probes += 1
            for s in systems:
                a = model.query(z) if s == "ocgb" else bls[s].query(z)
                probe_counts[s][ACTION_CODE[a]] += 1

    # ---- summary
    res = {
        "exp": "real", "stream": stream, "desc": data["desc"], "seed": seed,
        "variant": variant, "overrides": overrides, "T": T, "T_full": T_full, "max_T": max_T,
        "d": d, "warm_n": warm_n, "n_eval": n_eval, "preprocess": prep, "params": asdict(p),
        "time_s": {s: round(secs[s], 4) for s in systems},
        "throughput": {s: round(n_eval / secs[s], 2) if secs[s] > 0 else None for s in systems},
        "coverage": {s: _coverage_summary(err[s], miss[s], sat[s]) for s in systems},
        "segments": (None if seg is None else
                     _segment_summary(seg[warm_n:], data["segment_names"], systems,
                                      err, miss, act)),
        "actions": {s: {"all": _fractions(act[s]),
                        "blocks": [_fractions(b) for b in np.array_split(act[s], N_BLOCKS)]}
                    for s in systems},
        "probes": _probe_summary(n_probes, probe_counts, systems) if probes else None,
        "volume": {s: _mean_finite(vols[s]) for s in systems},
        "ocgb": None if model is None else _ocgb_summary(model, p, n_eval, alive_sum, alive_max),
        "signals": None if model is None else signals,
        "max_evalue": None if model is None else _max_evalue(model),
        "curves": (_curves(systems, err, vols, snap_t,
                           None if model is None else snap_alive, warm_n)
                   if curves else None),
    }
    res = to_jsonable(res)
    if path is not None:
        _write_json(path, res)
    print(digest(res, path))
    return res


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="OCGB and frozen-structure baselines on a real stream.")
    ap.add_argument("--stream", required=True, choices=STREAMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--variant", default="default",
                    help="label of the configuration (part of the output file name)")
    ap.add_argument("--override", default=None, metavar="JSON",
                    help="JSON object of OCGBParams fields, e.g. '{\"gov_mode\": \"off\"}'")
    ap.add_argument("--ocgb-only", action="store_true", help="run OCGB without the baselines")
    ap.add_argument("--no-probes", action="store_true", help="skip the feature-shuffled probes")
    ap.add_argument("--curves", action="store_true",
                    help="store rolling-coverage, volume and n_alive curves")
    ap.add_argument("--max-T", dest="max_T", type=int, default=None,
                    help="process at most this many stream rows (warm-up included)")
    ap.add_argument("--data", default=None,
                    help="data directory (default: $OCGB_DATA, else <this file>/../data)")
    ap.add_argument("--out", default="results_real", help="output directory")
    ap.add_argument("--force", action="store_true", help="recompute even if the output exists")
    a = ap.parse_args(argv)
    overrides = None
    if a.override:
        try:
            overrides = json.loads(a.override)
        except json.JSONDecodeError as e:
            ap.error(f"--override is not valid JSON: {e}")
        if not isinstance(overrides, dict):
            ap.error("--override must be a JSON object")
    return run_real(a.stream, seed=a.seed, variant=a.variant, overrides=overrides,
                    systems=("ocgb",) if a.ocgb_only else SYSTEMS, probes=not a.no_probes,
                    curves=a.curves, max_T=a.max_T, data_root=a.data, out=a.out,
                    force=a.force)


if __name__ == "__main__":
    main()
