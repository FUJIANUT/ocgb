"""GenTD26 case study: OCGB and frozen-structure baselines on a production telemetry stream.

Data (read from `data_root`)
  gentd26_stream.parquet  153,376 pod-state samples from 143 pods (~1-min sampling, 22.8 h):
                          timestamp `ts`, pod id `ip` and the state vector
                          (f_duty, f_gpumem, f_mem).
  gentd26_events.parquet  36,046 pipeline-update events (`ts`, `ip`) on 132 pods.
Samples are processed in (ts, ip) order. The first WARMUP samples initialise every system;
the remaining samples form the evaluated stream (one round per sample). The features are
standardized with the mean and standard deviation of the first WARMUP samples
(gentd26_prep.load_stream, the same map as in the data preparation and the timing run),
so no statistic of the evaluated stream enters the features.

Configuration
  OCGBParams(seed=seed) with caller-supplied overrides; stored under "config" and "params".

Episodes, anchors and regimes
  bucket   = 5-min interval (BUCKET s); its load is the number of distinct updated pods.
  episode  = maximal run of buckets with load >= EP_THR (gap-merge <= EP_GAP buckets).
  major    = episode with >= MAJOR_MIN_PODS distinct updated pods.
  anchors  = onsets of the major episodes, plus the offsets of the two major episodes with
             the most events and the quiet-night onset (the first bucket, at least 12 h
             after the first sample, that starts 6 consecutive buckets with
             load < NULL_POD_THR).
  regimes  = storm (load >= EP_THR), mid (NULL_POD_THR <= load < EP_THR) and
             quiet (load < NULL_POD_THR), taken from the bucket of each sample.

Signals emitted by OCGB
  birth, split, D2 (certified death) and ebh: a ball entering the rejection set of
  `model.ebh_alarms()`, polled every EBH_EVERY rounds, at most one signal per ball per hour.
  Signal sets: struct = {birth, split}, cert = {D2, ebh}, all = the four kinds.

Evaluation
  (a) Coverage, for OCGB and for the frozen-structure baselines of exp_common run on the
      same stream: ledger coverage (error of the assigned ball or cell) and set-level
      coverage (membership of the union), overall and by regime, against 1 - alpha;
      rolling ledger coverage (window ROLL_WIN, every COV_EVERY rounds); fractions of the
      three-way actions [accept, defer, abstain]; saturation frequency; mean log10 union
      volume (every VOL_EVERY rounds).
  (b) Anchor response, per signal set: hit and delay of the first signal within RESP_WIN_S
      (primary) and 2*RESP_WIN_S (secondary) after each anchor, and the ratio of the
      post-anchor signal count to the mean 30-min count over the preceding 2 h. Routing
      response: total-variation distance between OCGB's ball-assignment histograms in the
      RESP_WIN_S after the anchor and the RESP_WIN_S before it, or the shorter history
      after the warm-up when the anchor lies closer to the warm-up; its percentile is taken
      among the reference points of a 15-min grid (from RESP_WIN_S after the warm-up to
      RESP_WIN_S before the end), evaluated with the same two window lengths.
      Signal rate of the tiling: the evaluated trace is cut into consecutive
      non-overlapping 30-min windows [w, w + RESP_WIN_S) starting at the end of the
      warm-up; the rate is the fraction of these windows with at least one signal.
  (c) Low-activity windows: the windows of that tiling in which every 5-min bucket the
      window overlaps has load < NULL_POD_THR and which do not meet
      [onset - RESP_WIN_S, end + RESP_WIN_S] of any episode. They still contain update
      events (counted per window); their signal rate is descriptive, not an error rate.
  (d) Localization around the focus anchor (the major-episode onset with the most pods
      among those at least 1 h after warm-up): routing of the updated pods' samples before
      and after the anchor, the balls involved, and theta / e-value traces sampled every
      FINE_EVERY rounds within FOCUS_HALF_S of the anchor.
  Event/state coupling: correlation between hourly event counts and hourly mean f_duty,
  and the per-event 10-min post-minus-pre state difference.

Outputs
  {out}/gentd26_{variant}_s{seed}.json          summary
  {out}/gentd26_{variant}_s{seed}_traces.json   curves for figures
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from collections import defaultdict
from dataclasses import asdict, fields

import numpy as np
import pandas as pd

from exp_common import make_baselines, ocgb_balls, to_jsonable, union_volume
from gentd26_prep import EVENTS_FILE, FEATS, STREAM_FILE, WARMUP, load_stream
from ocgb import OCGB, OCGBParams

HERE = os.path.dirname(os.path.abspath(__file__))

SYSTEMS = ("ocgb", "global", "perball", "static", "nexcp", "dtaci")   # fixed processing order
ACTIONS = ("accept", "defer", "abstain")
ACT_CODE = {a: j for j, a in enumerate(ACTIONS)}
SIGNAL_SETS = {"struct": ("birth", "split"),
               "cert": ("D2", "ebh"),
               "all": ("birth", "split", "D2", "ebh")}

STANDARDIZE = "warmup"  # features standardized by the first WARMUP samples (gentd26_prep)
BUCKET = 300           # 5-min event-aggregation buckets
EP_THR = 50            # distinct updated pods per bucket for an episode bucket
EP_GAP = 2             # gap-merge (buckets)
MAJOR_MIN_PODS = 60    # distinct updated pods of a major episode
RESP_WIN_S = 1800      # response window after an anchor (s)
NULL_POD_THR = 15      # quiet-regime load; every bucket of a low-activity window stays below it
QUIET_FROM_S = 12 * 3600   # the quiet-onset search starts this long after the first sample
QUIET_RUN = 6          # consecutive calm buckets that open the quiet night
TV_GRID_S = 900        # spacing of the reference routing-TV windows (s)
ROLL_WIN = 2000        # rolling-coverage window (rounds)
COV_EVERY = 200        # rolling-coverage / n_alive / theta sampling period (rounds)
E_EVERY = 500          # e-value trajectory sampling period (rounds)
EBH_EVERY = 20         # e-BH polling period (rounds)
EBH_DEDUP_S = 3600     # per-ball dedup of ebh signals (s)
FINE_EVERY = 25        # fine theta/e sampling period inside the focus window (rounds)
FOCUS_HALF_S = 2400    # focus window = anchor +/- 40 min
N_FOCUS_PODS = 20      # per-sample assignment traces kept for this many pods
VOL_EVERY = 1000       # union-volume sampling period (rounds)
VOL_N = 2000           # Monte-Carlo points per union-volume estimate
COV_TOL = 0.02         # tolerance of the coverage checks


# ----------------------------------------------------------------- configuration and I/O
def make_params(seed: int, overrides: dict | None = None) -> OCGBParams:
    """OCGBParams(seed=seed) with `overrides` applied by setattr; unknown fields raise."""
    p = OCGBParams(seed=seed)
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - {f.name for f in fields(OCGBParams)})
    if unknown:
        raise ValueError(f"unknown OCGBParams field(s): {unknown}")
    if "seed" in overrides:
        raise ValueError("set the seed through the `seed` argument, not through overrides")
    for name, value in overrides.items():
        if isinstance(getattr(p, name), tuple) and isinstance(value, list):
            value = tuple(value)                     # JSON arrays for tuple-valued fields
        setattr(p, name, value)
    return p


def resolve_dirs(data_root: str | None = None, out: str | None = None) -> tuple[str, str]:
    """Data directory ($OCGB_DATA, else ../data) and output directory ($OCGB_RESULTS,
    else ../results), relative to this file unless given explicitly."""
    data_root = data_root or os.environ.get("OCGB_DATA") or os.path.join(HERE, "..", "data")
    out = out or os.environ.get("OCGB_RESULTS") or os.path.join(HERE, "..", "results")
    return os.path.normpath(data_root), os.path.normpath(out)


def output_paths(out: str, variant: str, seed: int) -> tuple[str, str]:
    stem = os.path.join(out, f"gentd26_{variant}_s{seed}")
    return f"{stem}.json", f"{stem}_traces.json"


def _plain(obj):
    """Strict-JSON copy of `obj` (string keys, plain Python types)."""
    return json.loads(json.dumps(to_jsonable(obj), allow_nan=False))


def _dump(obj, path, indent=None):
    """Write strict JSON through a temporary file and an atomic rename."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent, allow_nan=False)
    os.replace(tmp, path)


# ----------------------------------------------------------------- episodes and shifts
def fmt(ts):
    return pd.to_datetime(int(ts), unit="s").strftime("%H:%M")


def find_episodes(E, t0, t1):
    """Per-bucket load (distinct updated pods) and the episodes built from it."""
    nb = (t1 - t0) // BUCKET + 1
    Eb = E.assign(b=(E["ts"] - t0) // BUCKET)
    pods = np.zeros(nb, int)
    for b, r in Eb.groupby("b").agg(np_=("ip", "nunique")).iterrows():
        if 0 <= b < nb:
            pods[int(b)] = r["np_"]
    runs = []
    for b in np.where(pods >= EP_THR)[0]:
        if runs and b - runs[-1][1] <= EP_GAP + 1:
            runs[-1][1] = int(b)
        else:
            runs.append([int(b), int(b)])
    eps = []
    for b0, b1 in runs:
        sub = Eb[(Eb["b"] >= b0) & (Eb["b"] <= b1)]
        eps.append({
            "onset_ts": int(t0 + b0 * BUCKET), "end_ts": int(t0 + (b1 + 1) * BUCKET),
            "onset": fmt(t0 + b0 * BUCKET), "end": fmt(t0 + (b1 + 1) * BUCKET),
            "dur_min": (b1 - b0 + 1) * BUCKET // 60,
            "n_events": int(len(sub)), "n_pods": int(sub["ip"].nunique()),
        })
    return eps, pods


def state_shift(S_sorted, ts_arr, anchor_ts, half=RESP_WIN_S):
    """Difference of the mean state in (anchor, anchor + half] and [anchor - half, anchor)."""
    pre = S_sorted[(ts_arr >= anchor_ts - half) & (ts_arr < anchor_ts)][FEATS]
    post = S_sorted[(ts_arr > anchor_ts) & (ts_arr <= anchor_ts + half)][FEATS]
    if len(pre) < 50 or len(post) < 50:
        return None
    d = (post.mean() - pre.mean()).values
    return {"d_duty": round(float(d[0]), 3), "d_gpumem": round(float(d[1]), 3),
            "d_mem": round(float(d[2]), 3), "l2": round(float(np.linalg.norm(d)), 3)}


# ----------------------------------------------------------------- per-system metrics
def _mean(a, sel=None):
    a = a if sel is None else a[sel]
    return float(a.mean()) if len(a) else None


def _round(v, nd):
    return None if v is None else round(float(v), nd)


def _coverage(miss, sel=None, nd=6):
    """1 - mean of a 0/1 miss indicator, optionally restricted to the mask `sel`."""
    m = _mean(miss, sel)
    return None if m is None else round(1.0 - m, nd)


def action_fractions(act, sel=None):
    """Fractions of the action codes, in ACTIONS order."""
    a = act if sel is None else act[sel]
    if not len(a):
        return None
    return [round(float(c) / len(a), 6) for c in np.bincount(a, minlength=len(ACTIONS))]


def rolling_coverage(err, ts_stream):
    """Ledger coverage over the ROLL_WIN rounds preceding round k, for every k that is a
    multiple of COV_EVERY and at least ROLL_WIN; entries are (ts of round k, coverage)."""
    cs = np.concatenate(([0], np.cumsum(err, dtype=np.int64)))
    return [(int(ts_stream[k]), round(1.0 - float(cs[k] - cs[k - ROLL_WIN]) / ROLL_WIN, 4))
            for k in range(0, len(err), COV_EVERY) if k >= ROLL_WIN]


def rolling_summary(curve, target):
    roll = np.array([c for _, c in curve], float)
    if not len(roll):
        return {"min": None, "max": None, "frac_within_002": None}
    return {"min": round(float(roll.min()), 4), "max": round(float(roll.max()), 4),
            "frac_within_002": round(float(np.mean(np.abs(roll - target) < COV_TOL)), 4)}


def system_block(rec, curve, vols, secs, regimes, target):
    """Coverage, action, saturation, volume and timing summary of one system."""
    n = len(rec["err"])
    vv = [v for _, v in vols if v is not None]
    return {
        "ledger_coverage": _coverage(rec["err"]),
        "set_coverage": _coverage(rec["miss"]),
        "sat_freq": _round(_mean(rec["sat"]), 6),
        "ledger_coverage_by_regime": {g: _coverage(rec["err"], m) for g, m in regimes.items()},
        "set_coverage_by_regime": {g: _coverage(rec["miss"], m) for g, m in regimes.items()},
        "actions": action_fractions(rec["act"]),
        "actions_by_regime": {g: action_fractions(rec["act"], m) for g, m in regimes.items()},
        "rolling_ledger": rolling_summary(curve, target),
        "log10_union_volume_mean": round(float(np.mean(vv)), 4) if vv else None,
        "n_volume_samples": len(vv),
        "step_s": round(secs, 3),
        "throughput_per_s": round(n / secs, 1) if secs > 0 else None,
    }


# ----------------------------------------------------------------- experiment
def run_gentd26(seed: int = 1, variant: str = "default", overrides: dict | None = None,
                data_root: str | None = None, out: str | None = None, force: bool = False,
                systems: tuple[str, ...] = SYSTEMS) -> dict:
    """Run the GenTD26 case study for one seed and configuration and return the summary.

    OCGB always runs (the anchor, low-activity-window, localization and structure analyses are
    defined on it); `systems` selects the baselines that run alongside it on the same
    stream. If the summary file exists and `force` is False, the stored summary is
    returned. The returned summary has strict-JSON types (string keys).
    """
    unknown = sorted(set(systems) - set(SYSTEMS))
    if unknown:
        raise ValueError(f"unknown system(s) {unknown}; available: {list(SYSTEMS)}")
    names = ["ocgb"] + [s for s in SYSTEMS[1:] if s in systems]
    p = make_params(seed, overrides)
    if not p.track_union:
        raise ValueError("track_union=False disables the set-level miss and the action "
                         "recorded by this experiment")
    data_root, out = resolve_dirs(data_root, out)
    f_sum, f_tr = output_paths(out, variant, seed)
    config = _plain({"seed": seed, "variant": variant, "overrides": dict(overrides or {}),
                     "systems": names, "standardize": STANDARDIZE})
    if os.path.exists(f_sum) and not force:
        with open(f_sum) as f:
            cached = json.load(f)
        if cached.get("config") != config:
            warnings.warn(f"{f_sum} was written with a different configuration; returning "
                          "it unchanged (force=True recomputes)", stacklevel=2)
        return cached

    # ---------------- data -----------------------------------------------------------
    S, scaling = load_stream(data_root, WARMUP)    # (ts, ip) order, warm-up standardization
    E = pd.read_parquet(os.path.join(data_root, EVENTS_FILE))
    t0, t1 = int(S["ts"].min()), int(S["ts"].max())
    ts_arr = S["ts"].values.astype(np.int64)
    ip_arr = S["ip"].values
    X = S[FEATS].values.astype(float)
    warm_end_ts = int(ts_arr[WARMUP - 1])
    ts_stream = ts_arr[WARMUP:]
    n_eval = len(X) - WARMUP

    # ---------------- episodes and anchors -------------------------------------------
    episodes, pods_per_bucket = find_episodes(E, t0, t1)
    major = [e for e in episodes if e["n_pods"] >= MAJOR_MIN_PODS]
    anchors = [{"name": f"ep{i}_onset", "ts": e["onset_ts"],
                **{key: e[key] for key in ("onset", "dur_min", "n_pods", "n_events")}}
               for i, e in enumerate(major)]
    # regime-exit anchors: offsets of the two major episodes with the most events
    for e in sorted(major, key=lambda e: -e["n_events"])[:2]:
        anchors.append({"name": f"offset_{e['end']}", "ts": e["end_ts"],
                        "onset": e["end"], "n_pods": e["n_pods"]})
    # quiet-night onset: first bucket >= QUIET_FROM_S after t0 opening QUIET_RUN calm buckets
    qn = None
    for b in range(QUIET_FROM_S // BUCKET, len(pods_per_bucket) - QUIET_RUN):
        if (pods_per_bucket[b:b + QUIET_RUN] < NULL_POD_THR).all():
            qn = int(t0 + b * BUCKET)
            break
    if qn is not None:
        anchors.append({"name": "quiet_onset", "ts": qn, "onset": fmt(qn)})
    anchors.sort(key=lambda a: a["ts"])
    for a in anchors:
        a["shift"] = state_shift(S, ts_arr, a["ts"])

    # focus anchor of the localization block: largest major-episode onset >= 1 h after warm-up
    focus = max((a for a in anchors if a["name"].endswith("_onset")
                 and a["ts"] >= warm_end_ts + 3600 and "dur_min" in a),
                key=lambda a: a["n_pods"])
    f_lo, f_hi = focus["ts"] - FOCUS_HALF_S, focus["ts"] + FOCUS_HALF_S
    ev_in_focus = E[(E["ts"] >= focus["ts"]) & (E["ts"] <= focus["ts"] + RESP_WIN_S)]
    focus_pods_all = set(ev_in_focus["ip"])
    focus_pods_traced = set(ev_in_focus.groupby("ip").size()
                            .sort_values(ascending=False).head(N_FOCUS_PODS).index)

    # ---------------- systems ----------------------------------------------------------
    model = OCGB(p, dim=len(FEATS))
    model.init_root(X[:WARMUP])
    baselines, n_cells = {}, None
    if len(names) > 1:
        made, cells, _ = make_baselines(X[:WARMUP], p, seed, which=tuple(names[1:]))
        baselines = {nm: made[nm] for nm in names[1:]}
        n_cells = int(len(cells))

    # per-round records of every system: ledger error, set-level miss, action code,
    # saturation flag
    rec = {nm: {key: np.zeros(n_eval, dtype=np.int8) for key in ("err", "miss", "act", "sat")}
           for nm in names}
    step_s = dict.fromkeys(names, 0.0)        # seconds spent inside update() / step()
    vol_curve = {nm: [] for nm in names}       # (ts, log10 union volume)
    bids = np.zeros(n_eval, dtype=np.int32)    # OCGB ball assignment per round
    alive_curve, theta_trace, e_trace = [], [], []
    fine_theta, fine_e = [], []
    signals = []                               # (ts, kind, bid), kind in SIGNAL_SETS["all"]
    d1_events = []
    ebh_prev, ebh_last = set(), {}             # last rejection set; bid -> ts of its last entry
    assign_pre, assign_post = defaultdict(int), defaultdict(int)
    focus_assignments = []
    clock = time.perf_counter
    r_ocgb = rec["ocgb"]

    # ---------------- stream -----------------------------------------------------------
    t_loop = clock()
    for i in range(WARMUP, len(X)):
        ts = int(ts_arr[i])
        k = i - WARMUP
        x = X[i]
        t_a = clock()
        info = model.update(x)
        step_s["ocgb"] += clock() - t_a
        born = bool(info.get("birth"))
        r_ocgb["err"][k] = info["err"]
        r_ocgb["miss"][k] = info["miss"]
        r_ocgb["act"][k] = ACT_CODE[info["action"]]
        r_ocgb["sat"][k] = (not born) and info["theta_pre"] >= p.B   # birth rounds: not saturated
        bids[k] = info["bid"]
        for nm, bl in baselines.items():
            t_a = clock()
            o = bl.step(x)
            step_s[nm] += clock() - t_a
            r = rec[nm]
            r["err"][k] = o["err"]
            r["miss"][k] = o["miss"]
            r["act"][k] = ACT_CODE[o["action"]]
            r["sat"][k] = o["sat"]

        # ---- OCGB signals ----
        if born:
            signals.append((ts, "birth", info["bid"]))
        if info.get("split"):
            signals.append((ts, "split", info["bid"]))
        death = info.get("death")
        if death == "D2":
            signals.append((ts, "D2", info["bid"]))
        elif death == "D1":
            d1_events.append((ts, info["bid"]))
        if k % EBH_EVERY == 0:
            rej = set(model.ebh_alarms())
            for bid in sorted(rej - ebh_prev):
                if ts - ebh_last.get(bid, -10**12) >= EBH_DEDUP_S:   # per-ball 1-h dedup
                    signals.append((ts, "ebh", bid))
                ebh_last[bid] = ts
            ebh_prev = rej

        # ---- periodic samples ----
        if k % COV_EVERY == 0:
            alive_curve.append((ts, model.n_alive()))
            theta_trace.append((ts, {b.bid: round(b.theta, 4)
                                     for b in model.balls.values() if b.alive}))
        if k % E_EVERY == 0:
            e_trace.append((ts, {bid: round(e, 4) for bid, e in
                                 model.drift_evalues(certified=True).items()}))
        if k % VOL_EVERY == 0:
            vr = np.random.default_rng(i)      # one generator, consumed by the systems in order
            cen, rad = ocgb_balls(model, level="alpha")
            vol_curve["ocgb"].append((ts, union_volume(cen, rad, vr, n=VOL_N)))
            for nm, bl in baselines.items():
                cen, rad = bl.balls(level="alpha")
                vol_curve[nm].append((ts, union_volume(cen, rad, vr, n=VOL_N)))

        # ---- focus-window instrumentation (d) ----
        if f_lo <= ts <= f_hi:
            if k % FINE_EVERY == 0:
                fine_theta.append((ts, {b.bid: round(b.theta, 4)
                                        for b in model.balls.values() if b.alive}))
                fine_e.append((ts, {bid: round(e, 4) for bid, e in
                                    model.drift_evalues(certified=True).items()}))
            if ip_arr[i] in focus_pods_all:
                side = assign_pre if ts < focus["ts"] else assign_post
                side[info["bid"]] += 1
                if ip_arr[i] in focus_pods_traced:
                    focus_assignments.append(
                        {"ts": ts, "ip": str(ip_arr[i]), "bid": info["bid"],
                         "err": info["err"], "s": round(info.get("s", p.B), 3)})
    loop_s = clock() - t_loop

    # ---------------- (a) coverage -----------------------------------------------------
    target = 1.0 - p.alpha
    bucket_of = ((ts_stream - t0) // BUCKET).astype(int)
    pods_of = pods_per_bucket[np.clip(bucket_of, 0, len(pods_per_bucket) - 1)]
    regimes = {f"storm(>={EP_THR} pods/5min)": pods_of >= EP_THR,
               "mid": (pods_of >= NULL_POD_THR) & (pods_of < EP_THR),
               f"quiet(<{NULL_POD_THR})": pods_of < NULL_POD_THR}
    curves = {nm: rolling_coverage(rec[nm]["err"], ts_stream) for nm in names}
    systems_out = {nm: system_block(rec[nm], curves[nm], vol_curve[nm], step_s[nm],
                                    regimes, target) for nm in names}
    errs = rec["ocgb"]["err"]
    cov = 1.0 - float(errs.mean())
    roll_o = rolling_summary(curves["ocgb"], target)

    # ---------------- (b) anchor response ----------------------------------------------
    sig_ts_by = {nm: np.array(sorted(ts for ts, kind, _ in signals if kind in kinds),
                              dtype=np.int64)
                 for nm, kinds in SIGNAL_SETS.items()}

    def count_in(nm, lo, hi):
        st = sig_ts_by[nm]
        return int(np.searchsorted(st, hi) - np.searchsorted(st, lo))

    # routing response: TV distance between OCGB's ball-assignment histograms in the `pre`
    # seconds before and the `post` seconds after a time point (evaluated rounds only)
    def tv_at(ts_a, pre_s=RESP_WIN_S, post_s=RESP_WIN_S, top=0):
        pre = bids[(ts_stream >= ts_a - pre_s) & (ts_stream < ts_a)]
        post = bids[(ts_stream > ts_a) & (ts_stream <= ts_a + post_s)]
        if len(pre) < 200 or len(post) < 200:
            return None, None
        ids = np.union1d(pre, post)
        h_pre = np.array([np.mean(pre == b) for b in ids])
        h_post = np.array([np.mean(post == b) for b in ids])
        tv = 0.5 * float(np.abs(h_pre - h_post).sum())
        movers = None
        if top:
            o = np.argsort(-np.abs(h_post - h_pre))[:top]
            movers = [{"bid": int(ids[j]), "share_pre": round(float(h_pre[j]), 3),
                       "share_post": round(float(h_post[j]), 3)} for j in o]
        return tv, movers

    # reference points: a 15-min grid from RESP_WIN_S after the warm-up to RESP_WIN_S before
    # the end. An anchor with less than RESP_WIN_S of routing history after the warm-up is
    # compared with the grid evaluated with that same shorter history.
    tv_grid = np.arange(warm_end_ts + RESP_WIN_S, t1 - RESP_WIN_S, TV_GRID_S)
    tv_refs = {}

    def tv_reference(pre_s):
        if pre_s not in tv_refs:
            tv_refs[pre_s] = np.array(sorted(tv for tv in (tv_at(w, pre_s)[0] for w in tv_grid)
                                             if tv is not None))
        return tv_refs[pre_s]

    tv_base_arr = tv_reference(RESP_WIN_S)

    for a in anchors:
        for nm, kinds in SIGNAL_SETS.items():
            hit = [(ts, kind, bid) for ts, kind, bid in signals
                   if kind in kinds and a["ts"] <= ts <= a["ts"] + RESP_WIN_S]
            a[f"hit_{nm}"] = bool(hit)
            a[f"delay_s_{nm}"] = int(hit[0][0] - a["ts"]) if hit else None
            a[f"first_signal_{nm}"] = {"kind": hit[0][1], "bid": hit[0][2]} if hit else None
            a[f"n_signals_30min_{nm}"] = len(hit)
            a[f"hit60_{nm}"] = count_in(nm, a["ts"], a["ts"] + 2 * RESP_WIN_S) > 0
            pre_rate = count_in(nm, a["ts"] - 4 * RESP_WIN_S, a["ts"]) / 4.0
            a[f"rate_ratio_{nm}"] = (round(len(hit) / pre_rate, 2) if pre_rate > 0
                                     else (float("inf") if hit else None))
        pre_s = int(min(RESP_WIN_S, a["ts"] - warm_end_ts))   # routing history after warm-up
        tv, movers = tv_at(a["ts"], pre_s, top=5) if pre_s > 0 else (None, None)
        ref = tv_reference(pre_s) if tv is not None else np.array([])
        a["tv_pre_s"] = pre_s
        a["tv_routing"] = round(tv, 4) if tv is not None else None
        a["tv_percentile"] = (round(float(np.searchsorted(ref, tv) / len(ref)), 3)
                              if tv is not None and len(ref) else None)
        a["tv_n_reference"] = int(len(ref))
        a["tv_top_movers"] = movers
    onset_anchors = [a for a in anchors if a["name"].endswith("_onset")
                     or a["name"] == "quiet_onset"]
    hitsets = {nm: [a for a in onset_anchors if a[f"hit_{nm}"]] for nm in SIGNAL_SETS}
    # tiling of the evaluated trace: consecutive non-overlapping 30-min windows
    # [w, w + RESP_WIN_S) from the end of the warm-up; fraction with >= 1 signal
    wins = np.arange(warm_end_ts, t1 - RESP_WIN_S, RESP_WIN_S)
    base_hit = {nm: float(np.mean([count_in(nm, w, w + RESP_WIN_S) > 0 for w in wins]))
                for nm in SIGNAL_SETS}

    # ---------------- (c) low-activity windows (stored under "null_windows") ---------
    # windows of the tiling in which every bucket overlapped by [w, w + RESP_WIN_S) has
    # load < NULL_POD_THR and which do not meet [onset - RESP_WIN_S, end + RESP_WIN_S] of
    # any episode; the signal rate on them is descriptive (they still contain updates)
    margins = [(e["onset_ts"] - RESP_WIN_S, e["end_ts"] + RESP_WIN_S) for e in episodes]
    ev_ts = np.sort(E["ts"].values.astype(np.int64))
    null_windows, fa_windows = [], {nm: [] for nm in SIGNAL_SETS}
    for w in wins:
        b0 = int((w - t0) // BUCKET)
        b1 = int((w + RESP_WIN_S - 1 - t0) // BUCKET)       # last bucket the window overlaps
        if b1 >= len(pods_per_bucket) or (pods_per_bucket[b0:b1 + 1] >= NULL_POD_THR).any():
            continue
        if any(lo <= w + RESP_WIN_S and w <= hi for lo, hi in margins):
            continue
        in_w = E[(E["ts"] >= w) & (E["ts"] < w + RESP_WIN_S)]
        row = {"start": fmt(w), "start_ts": int(w),
               "max_bucket_load": int(pods_per_bucket[b0:b1 + 1].max()),
               "n_events": int(np.searchsorted(ev_ts, w + RESP_WIN_S) - np.searchsorted(ev_ts, w)),
               "n_event_pods": int(in_w["ip"].nunique())}
        for nm in SIGNAL_SETS:
            row[f"n_signals_{nm}"] = count_in(nm, w, w + RESP_WIN_S)
            if row[f"n_signals_{nm}"]:
                fa_windows[nm].append(fmt(w))
        null_windows.append(row)

    # ---------------- (d) localization block -------------------------------------------
    involved = sorted(set(assign_pre) | set(assign_post))
    ball_meta = {}
    for bid in involved:
        b = model.balls[bid]
        ball_meta[bid] = {
            "center": [round(float(v), 3) for v in b.center], "sigma": round(b.sigma, 4),
            "theta_final": round(b.theta, 3), "rounds": b.rounds,
            "miscov": round(b.err_sum / max(b.rounds, 1), 4), "alive": b.alive,
            "birth_ts": int(ts_arr[WARMUP + b.birth_t - 1]) if b.birth_t > 0 else warm_end_ts,
            "death_kind": b.death_kind, "cold": b.cold_start, "parent": b.parent,
        }
    loc = {
        "focus_anchor": dict(focus),
        "n_updated_pods": len(focus_pods_all),
        "assign_pre": {str(bid): n for bid, n in sorted(assign_pre.items())},
        "assign_post": {str(bid): n for bid, n in sorted(assign_post.items())},
        "involved_balls": ball_meta,
        "signals_in_focus_window": [
            {"ts": ts, "hhmm": fmt(ts), "kind": kind, "bid": bid}
            for ts, kind, bid in signals if f_lo <= ts <= f_hi],
    }

    # ---------------- event/state coupling check ---------------------------------------
    Sh = S.assign(h=(ts_arr - t0) // 3600)
    Eh = E.assign(h=(E["ts"] - t0) // 3600)
    hev = Eh.groupby("h").size().reindex(range(23), fill_value=0).values.astype(float)
    hduty = Sh.groupby("h")["f_duty"].mean().reindex(range(23)).values
    coupling_r = float(np.corrcoef(hev, hduty)[0, 1])
    Se = {ip: g[["ts"] + FEATS].values for ip, g in S.groupby("ip")}
    micro = []
    for tse, ip in E.sample(min(2000, len(E)), random_state=0)[["ts", "ip"]].values:
        arr = Se.get(ip)
        if arr is None:
            continue
        tt = arr[:, 0]
        pre = arr[(tt >= tse - 600) & (tt < tse), 1:]
        post = arr[(tt > tse) & (tt <= tse + 600), 1:]
        if len(pre) >= 3 and len(post) >= 3:
            micro.append(post.mean(0) - pre.mean(0))
    micro = np.asarray(micro, float).reshape(-1, len(FEATS))

    # ---------------- ledgers and structure --------------------------------------------
    ledgers = {b.bid: {"rounds": b.rounds, "miscov": round(b.err_sum / max(b.rounds, 1), 4),
                       "alive": b.alive, "death": b.death_kind, "cold": b.cold_start,
                       "sigma": round(b.sigma, 4)}
               for b in model.balls.values() if b.rounds > 0}
    big = {bid: v for bid, v in ledgers.items() if v["rounds"] > 500}
    sig_alive = [b.sigma for b in model.balls.values() if b.alive]
    n_slices = len(model.balls)
    ledger_ratios = [abs(b.err_sum - p.alpha * b.rounds) * p.eta / (p.B + p.eta)
                     for b in model.balls.values() if b.rounds >= 1]
    structure = {
        "n_balls_total": len(ledgers), "n_alive_final": model.n_alive(),
        "events": {kind: sum(1 for ev in model.events if ev[1] == kind)
                   for kind in ("split", "merge", "birth", "D1", "D2")},
        "n_cold_start": sum(v["cold"] for v in ledgers.values()),
        "sigma_alive_min": round(min(sig_alive), 4) if sig_alive else None,
        "sigma_alive_max": round(max(sig_alive), 4) if sig_alive else None,
        "n_signals_total": len(signals),
        "n_signals_by_kind": {kind: sum(1 for _, sk, _ in signals if sk == kind)
                              for kind in SIGNAL_SETS["all"]},
        "slice_stats": model.slice_stats(),
        "n_slices": n_slices,
        "budget_bound": n_slices * (p.B + p.eta) / (p.eta * n_eval),
        "max_ledger_ratio": max(ledger_ratios) if ledger_ratios else None,
        "max_certified_evalue": max(model.drift_evalues(certified=True).values(), default=None),
        "memory_floats": model.memory_floats(),
    }
    t_upd = step_s["ocgb"]

    summary = {
        "config": config,
        "data": {"n_samples": len(X), "n_pods": int(S["ip"].nunique()),
                 "span_h": round((t1 - t0) / 3600, 2), "warmup": WARMUP, "n_eval": n_eval,
                 "warmup_end": fmt(warm_end_ts), "n_events": len(E),
                 "n_event_pods": int(E["ip"].nunique()), "standardization": scaling},
        "params": asdict(p),
        "timing": {"ocgb_update_s": round(t_upd, 3),
                   "ocgb_throughput_per_s": round(n_eval / t_upd, 1) if t_upd > 0 else None,
                   "loop_s": round(loop_s, 1)},
        "episode_def": {"bucket_s": BUCKET, "pod_thr": EP_THR, "gap_buckets": EP_GAP,
                        "major_min_pods": MAJOR_MIN_PODS, "null_pod_thr": NULL_POD_THR,
                        "resp_win_s": RESP_WIN_S},
        "episodes": episodes,
        "signal_sets": {nm: list(kinds) for nm, kinds in SIGNAL_SETS.items()},
        "action_order": list(ACTIONS),
        "baseline_cells": n_cells,
        "coverage": {
            "target": target,
            "overall": round(cov, 4), "abs_dev": round(abs(cov - target), 4),
            "pass_002": bool(abs(cov - target) < COV_TOL),
            "rolling_min": roll_o["min"], "rolling_max": roll_o["max"],
            "rolling_frac_within_002": roll_o["frac_within_002"],
            "by_regime": {g: _coverage(errs, m, nd=4) for g, m in regimes.items()},
            "worst_ball_miscov_gt500": (round(max(v["miscov"] for v in big.values()), 4)
                                        if big else None),
        },
        "systems": systems_out,
        "structure": structure,
        "anchor_eval": {
            "anchors": anchors,
            "n_onset_anchors": len(onset_anchors),
            "onset_hit_rate": {nm: round(len(hitsets[nm]) / max(len(onset_anchors), 1), 3)
                               for nm in SIGNAL_SETS},
            "onset_hit_rate_60min": {nm: round(sum(a[f"hit60_{nm}"] for a in onset_anchors)
                                               / max(len(onset_anchors), 1), 3)
                                     for nm in SIGNAL_SETS},
            "tv_baseline": ({"n": len(tv_base_arr),
                             "median": round(float(np.median(tv_base_arr)), 4),
                             "p90": round(float(np.percentile(tv_base_arr, 90)), 4)}
                            if len(tv_base_arr) else None),
            "tv_reference": {"grid_s": TV_GRID_S, "n_grid": int(len(tv_grid)),
                             "by_pre_s": {str(k): {"n": int(len(v)),
                                                   "median": (round(float(np.median(v)), 4)
                                                              if len(v) else None)}
                                          for k, v in sorted(tv_refs.items())}},
            "n_tiling_windows": int(len(wins)),
            "mean_delay_s": {nm: (round(float(np.mean([a[f"delay_s_{nm}"] for a in hitsets[nm]])), 1)
                                  if hitsets[nm] else None) for nm in SIGNAL_SETS},
            "baseline_30min_window_signal_rate": {nm: round(base_hit[nm], 3)
                                                  for nm in SIGNAL_SETS},
        },
        "null_windows": {"definition": "low-activity windows of the post-warm-up tiling",
                         "n": len(null_windows),
                         "n_false_alarm": {nm: len(fa_windows[nm]) for nm in SIGNAL_SETS},
                         "fa_rate": {nm: round(len(fa_windows[nm]) / max(len(null_windows), 1), 3)
                                     for nm in SIGNAL_SETS},
                         "fa_times": fa_windows,
                         "windows": null_windows},
        "event_state_coupling": {
            "hourly_events_vs_duty_corr": round(coupling_r, 3),
            "per_event_micro_shift_mean": [round(float(v), 3) for v in micro.mean(0)],
            "per_event_micro_shift_std": [round(float(v), 3) for v in micro.std(0)],
            "n_events_sampled": int(len(micro)),
            "note": "Pearson correlation of hourly event counts with hourly mean f_duty; "
                    "mean/std over sampled events of the post-minus-pre 10-min state "
                    "means, in FEATS order",
        },
        "localization_sample": loc,
    }
    traces = {
        "meta": {"t0": t0, "t1": t1, "warmup_end_ts": warm_end_ts,
                 "cov_every": COV_EVERY, "roll_win": ROLL_WIN, "e_every": E_EVERY,
                 "fine_every": FINE_EVERY, "vol_every": VOL_EVERY, "vol_n": VOL_N,
                 "focus_window": [f_lo, f_hi], "feats": FEATS, "systems": names,
                 "seed": seed, "variant": variant},
        "episodes": episodes, "anchors": anchors,
        "pods_per_bucket": pods_per_bucket.tolist(),
        "rolling_coverage": curves["ocgb"],
        "rolling_coverage_systems": curves,
        "union_volume_systems": vol_curve,
        "n_alive": alive_curve,
        "theta_trace": theta_trace, "e_trace": e_trace,
        "fine_theta": fine_theta, "fine_e": fine_e,
        "signals": [{"ts": ts, "kind": kind, "bid": bid} for ts, kind, bid in signals],
        "d1_events": [{"ts": ts, "bid": bid} for ts, bid in d1_events],
        "model_events": [{"t": t, "kind": kind, "info": dict(inf)}
                         for t, kind, inf in model.events],
        "focus_assignments": focus_assignments,
        "ledgers": ledgers,
    }

    os.makedirs(out, exist_ok=True)
    _dump(to_jsonable(traces), f_tr)       # traces first: an existing summary implies both files
    summary = _plain(summary)
    _dump(summary, f_sum, indent=1)
    return summary


# ----------------------------------------------------------------- command line
def _fmt(v, spec):
    return "-" if v is None else format(v, spec)


def _report(summary: dict) -> None:
    cfg, cov = summary["config"], summary["coverage"]
    print(f"GenTD26  variant={cfg['variant']}  seed={cfg['seed']}  "
          f"rounds={summary['data']['n_eval']}  target={_fmt(cov['target'], '.3f')}")
    print(f"{'system':<8}{'ledger':>8}{'set':>8}{'sat':>9}{'accept':>8}{'defer':>8}"
          f"{'abstain':>8}{'roll_in':>8}{'log10V':>9}{'pts/s':>10}")
    for nm, b in summary["systems"].items():
        acts = b["actions"] or [None] * len(ACTIONS)
        row = (f"{nm:<8}{_fmt(b['ledger_coverage'], '.4f'):>8}"
               f"{_fmt(b['set_coverage'], '.4f'):>8}{_fmt(b['sat_freq'], '.5f'):>9}")
        row += "".join(f"{_fmt(v, '.3f'):>8}" for v in acts)
        row += (f"{_fmt(b['rolling_ledger']['frac_within_002'], '.3f'):>8}"
                f"{_fmt(b['log10_union_volume_mean'], '.3f'):>9}"
                f"{_fmt(b['throughput_per_s'], '.0f'):>10}")
        print(row)
    ae, nw = summary["anchor_eval"], summary["null_windows"]
    st, tm = summary["structure"], summary["timing"]
    print("onset hit rate, 30 min:", ae["onset_hit_rate"])
    print("onset hit rate, 60 min:", ae["onset_hit_rate_60min"])
    print("30-min window signal rate:", ae["baseline_30min_window_signal_rate"])
    print(f"low-activity windows (n={nw['n']}) signal rate:", nw["fa_rate"])
    print(f"OCGB slices={st['n_slices']} alive={st['n_alive_final']} "
          f"budget_bound={_fmt(st['budget_bound'], '.4f')} "
          f"max_ledger_ratio={_fmt(st['max_ledger_ratio'], '.3f')} "
          f"memory_floats={st['memory_floats']} "
          f"update={_fmt(tm['ocgb_update_s'], '.1f')} s "
          f"({_fmt(tm['ocgb_throughput_per_s'], '.0f')} pts/s)")


def _cli(argv=None):
    ap = argparse.ArgumentParser(
        description="GenTD26 case study: OCGB and frozen-structure baselines.")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--variant", default="default", help="label used in the output file names")
    ap.add_argument("--override", default=None, metavar="JSON",
                    help="OCGBParams overrides as a JSON object, e.g. '{\"sigma_min\": 0.05}'")
    ap.add_argument("--data", default=None,
                    help="data directory (default: $OCGB_DATA, else ../data next to this file)")
    ap.add_argument("--out", default=None,
                    help="output directory (default: $OCGB_RESULTS, else ../results next to "
                         "this file)")
    ap.add_argument("--force", action="store_true", help="recompute even if the summary exists")
    ap.add_argument("--ocgb-only", action="store_true", help="run OCGB without the baselines")
    args = ap.parse_args(argv)
    overrides = None
    if args.override:
        try:
            overrides = json.loads(args.override)
        except json.JSONDecodeError as exc:
            ap.error(f"--override is not valid JSON: {exc}")
        if not isinstance(overrides, dict):
            ap.error("--override must be a JSON object")
    systems = ("ocgb",) if args.ocgb_only else SYSTEMS
    summary = run_gentd26(seed=args.seed, variant=args.variant, overrides=overrides,
                          data_root=args.data, out=args.out, force=args.force, systems=systems)
    _report(summary)
    _, out = resolve_dirs(args.data, args.out)
    print("files:", *output_paths(out, args.variant, args.seed))


if __name__ == "__main__":
    _cli()

