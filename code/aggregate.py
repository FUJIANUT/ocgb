"""Aggregate the per-run JSON files into the statistics reported in the paper.

Reads   <results>/{synth,real,gentd26,overhead,shell}/*.json
Writes  <results>/summary.json   every aggregated number (mean, 95% CI half-width, n; tests)

Conventions: "mean ± h" is the seed mean with the half-width of the two-sided 95% t
interval; paired comparisons use the two-sided Wilcoxon signed-rank test on seed-wise
differences with Holm adjustment within each family of comparisons.

Usage: python aggregate.py --results ../results
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from exp_common import holm, mean_ci, paired_wilcoxon

SYSTEMS = ["ocgb", "global", "perball", "static", "nexcp", "dtaci"]
SCEN = [("mean", 2), ("mean", 8), ("var", 2), ("var", 8)]
SCEN_KEY = {s: f"{s[0]}_d{s[1]}" for s in SCEN}
CHANNELS = ["birth", "split", "D2", "ebh"]
DETECTORS = ["adwin", "kswin", "adwin_cell"]
HORIZONS = (2000, 8000)
REGIMES = ["storm(>=50 pods/5min)", "mid", "quiet(<15)"]


def ci(values, nd=4):
    m, h, n = mean_ci(values)
    return {"mean": None if n == 0 else round(m, nd), "ci": None if n == 0 else round(h, nd), "n": n}


def load(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        try:
            with open(f) as fh:
                out.append(json.load(fh))
        except Exception as e:                      # an unfinished file is skipped
            print("skip", f, e)
    return out


# ------------------------------------------------------------------ synthetic
def synth_tables(R):
    runs = load(os.path.join(R, "synth", "synth_*.json"))
    by = defaultdict(dict)                           # (kind, d, drift, variant) -> seed -> run
    for r in runs:
        by[(r["kind"], r["d"], r["drift"], r["variant"])][r["seed"]] = r
    out = {"n_runs": len(runs)}
    if not runs:
        return out

    def col(key, path, sysname=None):
        vals = {}
        for seed, r in by.get(key, {}).items():
            o = r
            try:
                for p in path:
                    o = o[p if p != "<sys>" else sysname]
                vals[seed] = o
            except (KeyError, TypeError):
                pass
        return vals

    # ---- main panel: default variant, drift and control
    main, tests = {}, {}
    cov_metrics = ["ledger", "set", "ledger_post", "ledger_drift", "set_drift", "ledger_clean", "sat"]
    for drift in (True, False):
        tag = "drift" if drift else "ctrl"
        main[tag] = {}
        for sc in SCEN:
            key = (sc[0], sc[1], drift, "default")
            if key not in by:
                continue
            row = {"n_seeds": len(by[key])}
            for s in SYSTEMS:
                e = {m: ci(list(col(key, ["coverage", "<sys>", m], s).values())) for m in cov_metrics}
                e["vol_post"] = ci(list(col(key, ["volume", "<sys>", "post"], s).values()))
                e["vol_all"] = ci(list(col(key, ["volume", "<sys>", "all"], s).values()))
                e["throughput"] = ci(list(col(key, ["throughput", "<sys>"], s).values()), 1)
                for reg in ("all", "drift", "clean"):
                    a = np.array(list(col(key, ["actions", "<sys>", reg], s).values()), float)
                    e[f"act_{reg}"] = [ci(a[:, j]) for j in range(3)] if a.size else None
                for reg in ("post", "post_drift", "post_clean", "pre"):
                    a = np.array(list(col(key, ["probes", "<sys>", reg], s).values()), float)
                    e[f"probe_{reg}"] = [ci(a[:, j]) for j in range(3)] if a.size else None
                row[s] = e
            o = {}
            for m in ("n_alive_final", "n_alive_mean_post", "slices", "worst_ball_miscov",
                      "max_ledger_ratio", "budget_bound", "stitched_deviation", "memory_floats"):
                o[m] = ci(list(col(key, ["ocgb", m]).values()))
            ev = defaultdict(list)
            gate = defaultdict(list)
            for r in by[key].values():
                st = r["ocgb"]["slice_stats"]
                for k in ("split", "merge", "birth", "D1", "D2"):
                    ev[k].append(st["events"].get(k, 0))
                g = st["gate"]
                for k in ("geo", "pa", "ns", "rp", "all"):
                    gate[k].append(g[k] / g["n"] if g["n"] else np.nan)
                gate["n"].append(g["n"])
                gate["inherit_frac"].append(st["n_inherit"] / g["n"] if g["n"] else np.nan)
                gate["blocked"].append(sum(st["gov_blocked"].values()))
            o["events"] = {k: ci(v, 2) for k, v in ev.items()}
            o["gate"] = {k: ci(v, 3) for k, v in gate.items()}
            row["ocgb_struct"] = o
            main[tag][SCEN_KEY[sc]] = row
    out["main"] = main

    # ---- paired tests OCGB vs baselines (drift runs), Holm within each metric
    for metric, path in (("ledger_drift", ["coverage", "<sys>", "ledger_drift"]),
                         ("set_drift", ["coverage", "<sys>", "set_drift"]),
                         ("vol_post", ["volume", "<sys>", "post"]),
                         ("ledger", ["coverage", "<sys>", "ledger"])):
        fam = []
        for sc in SCEN:
            key = (sc[0], sc[1], True, "default")
            if key not in by:
                continue
            a = col(key, path, "ocgb")
            for s in SYSTEMS[1:]:
                b = col(key, path, s)
                seeds = sorted(set(a) & set(b))
                t = paired_wilcoxon([a[k] for k in seeds], [b[k] for k in seeds])
                fam.append((SCEN_KEY[sc], s, t))
        adj = holm([t["p"] for _, _, t in fam])
        tests[metric] = {f"{sk}|{s}": {**t, "p_holm": p} for (sk, s, t), p in zip(fam, adj)}
    out["tests"] = tests

    # ---- detection per channel
    det = {}
    for sc in SCEN:
        d = {}
        for drift in (True, False):
            key = (sc[0], sc[1], drift, "default")
            if key not in by:
                continue
            tag = "drift" if drift else "ctrl"
            rs = list(by[key].values())
            for ch in CHANNELS + DETECTORS:
                e = {}
                for H in HORIZONS:
                    hit, delay, npost, nnear, cnt = [], [], 0, 0, []
                    for r in rs:
                        ev = (r["detect"]["ocgb"][ch] if ch in CHANNELS else r["detect"][ch]) or []
                        ev = [x if isinstance(x, list) else [x, None] for x in ev]
                        w = [x for x in ev if 0 <= x[0] <= H]
                        hit.append(1.0 if w else 0.0)
                        cnt.append(len(w))
                        if w:
                            delay.append(min(x[0] for x in w))
                        npost += len(w)
                        nnear += sum(1 for x in w if x[1] == 1)
                    e[f"H{H}"] = {"rate": round(float(np.mean(hit)), 3), "n": len(hit),
                                  "median_delay": float(np.median(delay)) if delay else None,
                                  "mean_count": round(float(np.mean(cnt)), 2),
                                  "precision": round(nnear / npost, 3) if npost and ch not in ("adwin", "kswin") else None}
                # rate of signals before the onset (per 10,000 rounds), a stationary reference
                pre = []
                for r in rs:
                    ev = (r["detect"]["ocgb"][ch] if ch in CHANNELS else r["detect"][ch]) or []
                    ev = [x if isinstance(x, list) else [x, None] for x in ev]
                    span = r["t_star"] - r["warm_n"] - 5000
                    pre.append(1e4 * sum(1 for x in ev if -span <= x[0] < 0) / span)
                e["pre_rate_per_10k"] = round(float(np.mean(pre)), 3)
                d.setdefault(ch, {})[tag] = e
            d.setdefault("auc", {})[tag] = {
                k: ci([r["detect"][k] for r in rs if r["detect"][k] is not None], 3)
                for k in ("auc_certified", "auc_forensic")}
            mx = [r["detect"]["max_evalue"] for r in rs if r["detect"]["max_evalue"] is not None]
            d.setdefault("max_evalue", {})[tag] = {
                "median": float(np.median(mx)) if mx else None,
                "frac_ge_1280": float(np.mean([m >= 1280 for m in mx])) if mx else None}
        det[SCEN_KEY[sc]] = d
    out["detect"] = det

    # ---- variants (OCGB only) against the default, paired by seed
    variants = sorted({k[3] for k in by if k[3] != "default" and k[2]})
    var = {}
    vm = [("ledger", ["coverage", "ocgb", "ledger"]), ("set", ["coverage", "ocgb", "set"]),
          ("ledger_drift", ["coverage", "ocgb", "ledger_drift"]),
          ("set_drift", ["coverage", "ocgb", "set_drift"]), ("sat", ["coverage", "ocgb", "sat"]),
          ("vol_post", ["volume", "ocgb", "post"]), ("slices", ["ocgb", "slices"]),
          ("n_alive", ["ocgb", "n_alive_mean_post"]), ("worst_ball", ["ocgb", "worst_ball_miscov"]),
          ("stitched", ["ocgb", "stitched_deviation"]),
          ("probe_abstain_post", ["probes", "ocgb", "post"])]
    for v in ["default"] + variants:
        var[v] = {}
        for sc in SCEN:
            key = (sc[0], sc[1], True, v)
            base = (sc[0], sc[1], True, "default")
            if key not in by:
                continue
            row = {"n_seeds": len(by[key])}
            for name, path in vm:
                a = col(key, path)
                if name == "probe_abstain_post":
                    a = {k: x[2] for k, x in a.items() if x and x[2] is not None}
                row[name] = ci(list(a.values()))
                if v != "default":
                    b = col(base, path)
                    if name == "probe_abstain_post":
                        b = {k: x[2] for k, x in b.items() if x and x[2] is not None}
                    seeds = sorted(set(a) & set(b))
                    if seeds:
                        row[name]["vs_default"] = paired_wilcoxon([a[k] for k in seeds],
                                                                  [b[k] for k in seeds])
            g = defaultdict(list)
            for r in by[key].values():
                st = r["ocgb"]["slice_stats"]
                gg = st["gate"]
                g["inherit_frac"].append(st["n_inherit"] / gg["n"] if gg["n"] else np.nan)
                g["blocked"].append(sum(st["gov_blocked"].values()))
                for k in ("split", "merge", "birth", "D1", "D2"):
                    g["ev_" + k].append(st["events"].get(k, 0))
            row.update({k: ci(x, 3) for k, x in g.items()})
            var[v][SCEN_KEY[sc]] = row
    out["variants"] = var
    return out


# ------------------------------------------------------------------ real streams
def real_tables(R):
    runs = load(os.path.join(R, "real", "real_*.json"))
    by = defaultdict(dict)
    for r in runs:
        by[(r["stream"], r["variant"])][r["seed"]] = r
    out = {"n_runs": len(runs)}
    for (stream, variant), rs in sorted(by.items()):
        rs = list(rs.values())
        row = {"n_seeds": len(rs), "T": rs[0]["T"], "d": rs[0]["d"], "n_eval": rs[0]["n_eval"]}
        for s in SYSTEMS:
            if s not in rs[0]["coverage"]:
                continue
            c = lambda m: ci([r["coverage"][s][m] for r in rs])
            e = {m: c(m) for m in ("ledger", "set", "sat", "block_min")}
            e["volume"] = ci([r["volume"][s] for r in rs if r["volume"][s] is not None])
            a = np.array([r["actions"][s]["all"] for r in rs], float)
            e["actions"] = [ci(a[:, j]) for j in range(3)]
            if rs[0].get("probes"):
                pr = np.array([r["probes"][s] for r in rs], float)
                e["probes"] = [ci(pr[:, j]) for j in range(3)]
            e["throughput"] = ci([r["throughput"][s] for r in rs], 1)
            if rs[0].get("segments"):
                seg = rs[0]["segments"]
                e["segments"] = {"names": seg["names"],
                                 "ledger": np.mean([r["segments"][s]["ledger"] for r in rs], 0).round(4).tolist(),
                                 "set": np.mean([r["segments"][s]["set"] for r in rs], 0).round(4).tolist()}
            row[s] = e
        o = {m: ci([r["ocgb"][m] for r in rs if r["ocgb"].get(m) is not None])
             for m in ("n_alive_final", "n_alive_mean", "n_alive_max", "slices", "worst_ball_miscov",
                       "max_ledger_ratio", "budget_bound", "births_per_10k", "memory_floats")}
        ev = defaultdict(list)
        for r in rs:
            for k in ("split", "merge", "birth", "D1", "D2"):
                ev[k].append(r["ocgb"]["events"].get(k, 0))
            sg = defaultdict(int)
            for _, kind in r["signals"]:
                sg[kind] += 1
            ev["sig_ebh"].append(sg.get("ebh", 0))
        o["events"] = {k: ci(v, 2) for k, v in ev.items()}
        row["ocgb_struct"] = o
        out.setdefault(stream, {})[variant] = row
    # paired tests OCGB vs baselines on set-level coverage and volume (default variant)
    fam = []
    for (stream, variant), rs in sorted(by.items()):
        if variant != "default":
            continue
        for metric in ("set", "ledger", "volume"):
            for s in SYSTEMS[1:]:
                seeds = sorted(rs)
                if s not in rs[seeds[0]]["coverage"]:
                    continue
                get = (lambda r, sy: r["volume"][sy]) if metric == "volume" else (lambda r, sy: r["coverage"][sy][metric])
                a = [get(rs[k], "ocgb") for k in seeds]
                b = [get(rs[k], s) for k in seeds]
                if None in a or None in b:
                    continue
                fam.append((f"{stream}|{metric}|{s}", paired_wilcoxon(a, b)))
    adj = holm([t["p"] for _, t in fam])
    out["tests"] = {k: {**t, "p_holm": p} for (k, t), p in zip(fam, adj)}
    return out


# ------------------------------------------------------------------ GenTD26
def gentd26_tables(R):
    runs = [r for r in load(os.path.join(R, "gentd26", "gentd26_*.json")) if "config" in r]
    by = defaultdict(list)
    for r in runs:
        by[r["config"]["variant"]].append(r)
    out = {"n_runs": len(runs)}
    for variant, rs in by.items():
        row = {"n_seeds": len(rs)}
        for s in SYSTEMS:
            if s not in rs[0]["systems"]:
                continue
            S = [r["systems"][s] for r in rs]
            e = {"ledger": ci([x["ledger_coverage"] for x in S]), "set": ci([x["set_coverage"] for x in S]),
                 "sat": ci([x["sat_freq"] for x in S]),
                 "volume": ci([x["log10_union_volume_mean"] for x in S]),
                 "roll_within": ci([x["rolling_ledger"]["frac_within_002"] for x in S]),
                 "ledger_by_regime": {g: ci([x["ledger_coverage_by_regime"][g] for x in S]) for g in REGIMES},
                 "set_by_regime": {g: ci([x["set_coverage_by_regime"][g] for x in S]) for g in REGIMES},
                 "actions": [ci([x["actions"][j] for x in S]) for j in range(3)],
                 "actions_by_regime": {g: [ci([x["actions_by_regime"][g][j] for x in S]) for j in range(3)]
                                       for g in REGIMES},
                 "throughput": ci([x["throughput_per_s"] for x in S], 1)}
            row[s] = e
        st = [r["structure"] for r in rs]
        row["structure"] = {
            "slices": ci([x["n_slices"] for x in st], 2), "alive_final": ci([x["n_alive_final"] for x in st], 2),
            "events": {k: ci([x["events"].get(k, 0) for x in st], 2) for k in ("split", "merge", "birth", "D1", "D2")},
            "signals": {k: ci([x["n_signals_by_kind"].get(k, 0) for x in st], 2) for k in CHANNELS},
            "budget_bound": ci([x["budget_bound"] for x in st]),
            "max_ledger_ratio": ci([x["max_ledger_ratio"] for x in st]),
            "worst_ball": ci([r["coverage"]["worst_ball_miscov_gt500"] for r in rs]),
            "inherit_frac": ci([x["slice_stats"]["n_inherit"] / max(x["slice_stats"]["gate"]["n"], 1) for x in st], 3),
            "max_evalue_median": float(np.median([x["max_certified_evalue"] or 0 for x in st]))}
        ae = [r["anchor_eval"] for r in rs]
        n_on = ae[0]["n_onset_anchors"]
        n_tile = ae[0].get("n_tiling_windows")
        row["anchors"] = {
            "n_onset_anchors": n_on,
            "hit30": {k: ci([a["onset_hit_rate"][k] for a in ae], 3) for k in ("struct", "cert", "all")},
            "hit60": {k: ci([a["onset_hit_rate_60min"][k] for a in ae], 3) for k in ("struct", "cert", "all")},
            "base30": {k: ci([a["baseline_30min_window_signal_rate"][k] for a in ae], 3) for k in ("struct", "cert", "all")},
            # counts behind the rates: onsets x seeds and tiling windows x seeds
            "n_hit30": {k: int(round(sum(a["onset_hit_rate"][k] * n_on for a in ae))) for k in ("struct", "cert", "all")},
            "n_cases30": n_on * len(ae),
            "n_tiling_windows": n_tile,
            "n_base_hit": ({k: int(round(sum(a["baseline_30min_window_signal_rate"][k] * n_tile for a in ae)))
                            for k in ("struct", "cert", "all")} if n_tile else None),
            "tv_reference": ae[0].get("tv_reference")}
        per = []
        for k, a0 in enumerate(ae[0]["anchors"]):
            A = [a["anchors"][k] for a in ae]
            dl = lambda key: [x[key] for x in A if x.get(key) is not None]
            per.append({
                "name": a0["name"], "time": a0.get("onset"), "n_pods": a0.get("n_pods"),
                "shift_l2": (a0.get("shift") or {}).get("l2"),
                "tv_pre_s": a0.get("tv_pre_s"), "tv_n_reference": a0.get("tv_n_reference"),
                "tv_percentile": ci([x["tv_percentile"] for x in A if x.get("tv_percentile") is not None], 3),
                "hit30_struct": float(np.mean([bool(x["hit_struct"]) for x in A])),
                "hit30_cert": float(np.mean([bool(x["hit_cert"]) for x in A])),
                "hit60_struct": float(np.mean([bool(x["hit60_struct"]) for x in A])),
                "hit60_cert": float(np.mean([bool(x["hit60_cert"]) for x in A])),
                "median_delay_struct_s": float(np.median(dl("delay_s_struct"))) if dl("delay_s_struct") else None,
                "median_delay_cert_s": float(np.median(dl("delay_s_cert"))) if dl("delay_s_cert") else None})
        row["anchors"]["per_anchor"] = per
        if "null_windows" in rs[0]:
            nw0 = rs[0]["null_windows"]
            row["null_windows"] = {"n": nw0["n"],                 # low-activity windows (seed-independent)
                                   "fa_rate": {k: ci([r["null_windows"]["fa_rate"][k] for r in rs], 3)
                                               for k in ("struct", "cert", "all")},
                                   "n_hit": {k: int(sum(r["null_windows"]["n_false_alarm"][k] for r in rs))
                                             for k in ("struct", "cert", "all")},
                                   "n_cases": nw0["n"] * len(rs),
                                   "windows": [{key: w[key] for key in ("start", "n_events", "n_event_pods", "max_bucket_load")
                                                if key in w} for w in nw0["windows"]]}
        if "event_state_coupling" in rs[0]:
            c0 = rs[0]["event_state_coupling"]                  # the same in every seed (data only)
            row["coupling"] = {"hourly_corr": c0["hourly_events_vs_duty_corr"],
                               "micro_shift_mean": c0["per_event_micro_shift_mean"],
                               "micro_shift_absmax": max(abs(v) for v in c0["per_event_micro_shift_mean"]),
                               "micro_shift_std": c0["per_event_micro_shift_std"],   # spread across events
                               "n_events_sampled": c0["n_events_sampled"],
                               "same_in_all_seeds": all(r["event_state_coupling"] == c0 for r in rs)}
        if "standardization" in rs[0].get("data", {}):
            row["standardization"] = rs[0]["data"]["standardization"]
        out[variant] = row
    return out


# ------------------------------------------------------------------ overhead
def overhead_tables(R):
    runs = load(os.path.join(R, "overhead", "overhead_stream_*.json"))
    out = {"n_runs": len(runs), "streams": {}, "balls": [], "dimension": [], "length": None}
    for r in runs:
        o = r["ocgb"]
        out["streams"][r["label"][len("stream_"):]] = {
            "d": r["d"], "n_eval": r["n_eval"], "us_mean": o["us_per_round_mean"],
            "us_median": o["us_per_round_median"], "us_p99": o["us_per_round_p99"],
            "throughput": o["throughput_per_s"], "n_alive_mean": o["n_alive_mean"],
            "n_alive_max": o["n_alive_max"], "memory_mb_max": o["memory_floats_max"] * 8 / 1e6,
            "global_us": r["baselines"]["global"]["us_per_round_mean"],
            "perball_us": r["baselines"]["perball"]["us_per_round_mean"]}
    sc = load(os.path.join(R, "overhead", "scale_m*.json"))
    out["n_runs"] += len(sc)
    by = defaultdict(list)
    for r in sc:
        by[(r["m"], r["d"])].append(r)
    for (m, d), rs in sorted(by.items()):
        e = {"m": m, "d": d, "n": len(rs), "alive_mean": ci([r["alive_mean"] for r in rs], 2),
             "us_median": ci([r["us_median"] for r in rs], 2), "us_mean": ci([r["us_mean"] for r in rs], 2),
             "us_p99": ci([r["us_p99"] for r in rs], 2),
             "throughput": ci([r["throughput_per_s"] for r in rs], 0),
             "memory_mb": ci([r["memory_mb"] for r in rs], 3),
             "events_in_timed_phase": int(sum(r["events_in_timed_phase"] for r in rs))}
        if d == 8:
            out["balls"].append(e)
        if m == 8:
            out["dimension"].append(e)
    if len(out["balls"]) >= 3:                       # least-squares line: time per round against m
        x = np.array([e["m"] for e in out["balls"]], float)
        for key in ("us_median", "us_mean"):
            y = np.array([e[key]["mean"] for e in out["balls"]], float)
            slope, icpt = np.polyfit(x, y, 1)
            out[f"fit_{key}"] = {"intercept_us": float(icpt), "slope_us_per_ball": float(slope)}
    ln = load(os.path.join(R, "overhead", "scale_len_*.json"))
    if ln:
        out["n_runs"] += len(ln)
        out["length"] = {"T": ln[0]["T"], "d": ln[0]["d"], "blocks": ln[0]["blocks"]}
    plat = (runs or sc or ln or [{}])[0].get("platform")
    if plat:
        out["platform"] = plat
    return out


# ------------------------------------------------------------------ shell constructions
def shell_tables(R):
    out = {}
    per = load(os.path.join(R, "shell", "shell_periodic_s*.json"))
    if per:
        out["periodic"] = {k: per[0][k] for k in ("ledger_miscoverage", "core_miscoverage", "shell_miscoverage",
                                                  "theta_min", "theta_max", "n_rounds")}
    for name, groups in (("annulus", ("ring", "core")), ("ring", ("ring", "core")),
                         ("cluster", ("minority", "majority"))):
        rs = load(os.path.join(R, "shell", f"shell_{name}_s*.json"))
        if not rs:
            continue
        row = {"n_seeds": len(rs), "stream": rs[0].get("stream")}
        for s in rs[0]["systems"]:
            S = [r["systems"][s] for r in rs]
            e = {"ledger": ci([x["ledger_coverage"] for x in S]), "set": ci([x["set_coverage"] for x in S])}
            for g in groups:
                e[f"ledger_{g}"] = ci([x[f"ledger_coverage_{g}"] for x in S])
                e[f"set_{g}"] = ci([x[f"set_coverage_{g}"] for x in S])
                a = np.array([x[f"actions_{g}"] for x in S], float)
                e[f"actions_{g}"] = [ci(a[:, j]) for j in range(3)]
            if s == "ocgb":
                e["n_alive"] = ci([x["n_alive"] for x in S], 2)
                e["slices"] = ci([x["slices"] for x in S], 2)
            row[s] = e
        out[name] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
    a = ap.parse_args()
    R = a.results
    summary = {"synth": synth_tables(R), "real": real_tables(R), "gentd26": gentd26_tables(R),
               "overhead": overhead_tables(R), "shell": shell_tables(R)}
    # largest number of balls created by a run with the default configuration (drift-map family size)
    mx = 0
    for r in load(os.path.join(R, "synth", "synth_*_default_s*.json")) + load(os.path.join(R, "real", "real_*_default_s*.json")):
        mx = max(mx, int(r["ocgb"]["slices"]))
    for r in load(os.path.join(R, "gentd26", "gentd26_default_s*.json")):
        if "structure" in r:
            mx = max(mx, int(r["structure"].get("slices", r["structure"].get("n_slices", 0))))
    summary["max_balls_default"] = mx
    from exp_common import to_jsonable
    with open(os.path.join(R, "summary.json"), "w") as f:
        json.dump(to_jsonable(summary), f, indent=1)
    print("runs:", {k: v.get("n_runs") for k, v in summary.items() if isinstance(v, dict)})
    print("wrote", os.path.join(R, "summary.json"))


if __name__ == "__main__":
    main()
