"""Numbers quoted in the running text, generated from <results>/summary.json.

Writes ../manuscript/tables/numbers.tex, one \\newcommand per quoted number, so that the
abstract, the text and the response letter stay consistent with the tables. Macro names contain
letters only. Run with --show to print name/value pairs.

Usage: python make_numbers.py --results ../results [--show]
"""
from __future__ import annotations

import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "manuscript", "tables", "numbers.tex")
SCEN = ["mean_d2", "mean_d8", "var_d2", "var_d8"]
SCEN_TAG = {"mean_d2": "MeanTwo", "mean_d8": "MeanEight", "var_d2": "VarTwo", "var_d8": "VarEight"}
SYS_TAG = {"ocgb": "Ocgb", "global": "Global", "perball": "Perball", "static": "Split", "nexcp": "Nexcp",
           "dtaci": "Dtaci"}
REAL = ["elec2", "insects", "airlines", "yearbook16", "yearbook32", "yearbook64",
        "cifar10c_gaussian_noise", "cifar10c_fog"]
REAL_TAG = {"elec2": "Elec", "insects": "Insects", "airlines": "Airlines", "yearbook16": "YbSixteen",
            "yearbook32": "YbThirtytwo", "yearbook64": "YbSixtyfour", "cifar10c_gaussian_noise": "CifarNoise",
            "cifar10c_fog": "CifarFog"}


class Numbers:
    def __init__(self):
        self.items: dict[str, str] = {}

    def add(self, name, value):
        assert name.isalpha(), name
        assert name not in self.items, name
        self.items[name] = value

    def f(self, name, x, nd=3):
        self.add(name, "--" if x is None else f"{x:.{nd}f}")

    def i(self, name, x):
        self.add(name, "--" if x is None else f"{int(round(x)):,}".replace(",", "{,}"))

    def pct(self, name, x, nd=0):
        self.add(name, "--" if x is None else f"{100 * x:.{nd}f}")


def up3(x: float) -> float:
    """Round up to three decimals, for statements of the form "within x" or "none exceeds x"."""
    return math.ceil(x * 1000 - 1e-9) / 1000


def dynamics_stats(results: str) -> dict:
    """Seed-averaged rolling ledger coverage over all points on the mean-shift streams in d = 2
    (panel a of the dynamics figure). Per system: the minimum after the onset, the number of rounds
    after the onset from which the curve stays within 0.005 of the target (None if it does not),
    and the last value."""
    import glob
    runs = []
    for fn in sorted(glob.glob(os.path.join(results, "synth", "synth_mean_d2_drift_default_s*.json"))):
        with open(fn) as f:
            runs.append(json.load(f))
    if not runs:
        return {}
    t, t_star = runs[0]["curves"]["t"], runs[0]["t_star"]
    out = {"n": len(runs)}
    for s in runs[0]["curves"]["ledger"]:
        cols = zip(*[r["curves"]["ledger"][s] for r in runs])
        mean = [sum(c) / len(c) for c in cols]
        post = [(tt, m) for tt, m in zip(t, mean) if tt > t_star]
        outside = [tt for tt, m in post if abs(m - 0.9) > 0.005]
        back = None if (outside and outside[-1] == post[-1][0]) else ((outside[-1] + (t[1] - t[0]) - t_star) if outside else 0)
        out[s] = {"dip": min(m for _, m in post), "back_after": back, "last": post[-1][1]}
    return out


def build(S, results=None) -> Numbers:
    N = Numbers()
    dyn = dynamics_stats(results) if results else {}
    if dyn:
        for s_, tag in (("ocgb", "Ocgb"), ("perball", "Perball"), ("global", "Global")):
            N.f(f"nDynDip{tag}", dyn[s_]["dip"], 2)
        N.i("nDynBackMax", max(dyn[s_]["back_after"] for s_ in ("ocgb", "perball", "global")))
        N.f("nDynSplitLast", dyn["static"]["last"], 2)
    syn = S["synth"]
    main = syn.get("main", {}).get("drift", {})
    if main:
        N.i("nSynthSeeds", min(main[sc]["n_seeds"] for sc in SCEN if sc in main))
        for sys_ in SYS_TAG:
            vals = [main[sc][sys_]["ledger_drift"]["mean"] for sc in SCEN if sc in main]
            N.f(f"n{SYS_TAG[sys_]}DriftLo", min(vals))
            N.f(f"n{SYS_TAG[sys_]}DriftHi", max(vals))
            vals = [main[sc][sys_]["set_drift"]["mean"] for sc in SCEN if sc in main]
            N.f(f"n{SYS_TAG[sys_]}SetDriftLo", min(vals))
            N.f(f"n{SYS_TAG[sys_]}SetDriftHi", max(vals))
            for sc in SCEN:
                if sc in main:
                    e = main[sc][sys_]
                    N.f(f"n{SYS_TAG[sys_]}Drift{SCEN_TAG[sc]}", e["ledger_drift"]["mean"])
                    N.f(f"n{SYS_TAG[sys_]}Vol{SCEN_TAG[sc]}", e["vol_post"]["mean"], 2)
                    N.f(f"n{SYS_TAG[sys_]}ProbeAbstain{SCEN_TAG[sc]}", e["probe_post"][2]["mean"], 2)
                    N.f(f"n{SYS_TAG[sys_]}ProbeAccept{SCEN_TAG[sc]}", e["probe_post"][0]["mean"], 2)
                    for j, act in enumerate(("Accept", "Defer", "Abstain")):
                        N.f(f"n{SYS_TAG[sys_]}{act}All{SCEN_TAG[sc]}", e["act_all"][j]["mean"])
                        N.f(f"n{SYS_TAG[sys_]}{act}Drift{SCEN_TAG[sc]}", e["act_drift"][j]["mean"])
        for sys_ in ("ocgb", "global", "perball"):
            ab = [main[sc][sys_]["act_drift"][2]["mean"] for sc in SCEN if sc in main]
            ac = [main[sc][sys_]["act_drift"][0]["mean"] for sc in SCEN if sc in main]
            N.f(f"n{SYS_TAG[sys_]}AbstainDriftLo", min(ab), 2)
            N.f(f"n{SYS_TAG[sys_]}AbstainDriftHi", max(ab), 2)
            N.f(f"n{SYS_TAG[sys_]}AcceptDriftLo", min(ac), 2)
            N.f(f"n{SYS_TAG[sys_]}AcceptDriftHi", max(ac), 2)
        for sc in SCEN:
            if sc in main:
                ab = [main[sc][g]["probe_post"][2]["mean"] for g in ("global", "perball", "nexcp", "dtaci")]
                N.f(f"nBaseProbeAbstainLo{SCEN_TAG[sc]}", min(ab), 2)
                N.f(f"nBaseProbeAbstainHi{SCEN_TAG[sc]}", max(ab), 2)
        globals_ = ("global", "nexcp", "dtaci")
        gab = [main[sc][g]["act_drift"][2]["mean"] for sc in SCEN if sc in main for g in globals_]
        gac = [main[sc][g]["act_drift"][0]["mean"] for sc in SCEN if sc in main for g in globals_]
        N.f("nGlobalsAbstainDriftLo", min(gab), 2)
        N.f("nGlobalsAbstainDriftHi", max(gab), 2)
        N.f("nGlobalsAcceptDriftLo", min(gac), 2)
        N.f("nGlobalsAcceptDriftHi", max(gac), 2)
        vals = [main[sc][g]["ledger_drift"]["mean"] for sc in SCEN if sc in main for g in globals_]
        N.f("nGlobalsDriftLo", min(vals))
        N.f("nGlobalsDriftHi", max(vals))
        vals = [main[sc][g]["set_drift"]["mean"] for sc in SCEN if sc in main for g in globals_]
        N.f("nGlobalsSetDriftLo", min(vals))
        N.f("nGlobalsSetDriftHi", max(vals))
        sat = max(main[sc][g]["sat"]["mean"] for sc in SCEN if sc in main for g in ("ocgb", "global", "perball", "nexcp", "dtaci"))
        N.f("nSynthSatMax", math.ceil(sat * 100 - 1e-9) / 100, 2)   # "at most": rounded up
        adaptive = ("ocgb", "global", "perball", "nexcp", "dtaci")
        N.f("nAdaptiveAllDev", up3(max(abs(main[sc][g]["ledger"]["mean"] - 0.9) for sc in SCEN if sc in main for g in adaptive)))
        N.f("nNexcpAllLo", min(main[sc]["nexcp"]["ledger"]["mean"] for sc in SCEN if sc in main))
        N.f("nNexcpAllHi", max(main[sc]["nexcp"]["ledger"]["mean"] for sc in SCEN if sc in main))
        tl = syn.get("tests", {}).get("ledger", {})
        if tl:
            N.f("nAdaptiveVsOcgbAllMax", up3(max(abs(t["mean_diff"]) for k, t in tl.items() if k.split("|")[1] != "static")))
        tv = syn.get("tests", {}).get("vol_post", {})
        if tv:
            pg = [tv[f"mean_d2|{g}"]["p_holm"] for g in globals_]
            N.f("nVolPGlobalsMeanTwoLo", min(pg))
            N.f("nVolPGlobalsMeanTwoHi", max(pg))
        N.f("nSplitAllLo", min(main[sc]["static"]["ledger"]["mean"] for sc in SCEN if sc in main))
        N.f("nSplitAllHi", max(main[sc]["static"]["ledger"]["mean"] for sc in SCEN if sc in main))
        st = [main[sc]["ocgb_struct"] for sc in SCEN if sc in main]
        N.f("nSlicesLo", min(o["slices"]["mean"] for o in st), 1)
        N.f("nSlicesHi", max(o["slices"]["mean"] for o in st), 1)
        N.f("nAliveLo", min(o["n_alive_mean_post"]["mean"] for o in st), 1)
        N.f("nAliveHi", max(o["n_alive_mean_post"]["mean"] for o in st), 1)
        N.f("nBoundLo", min(o["budget_bound"]["mean"] for o in st), 3)
        N.f("nBoundHi", max(o["budget_bound"]["mean"] for o in st), 3)
        N.f("nStitchedMax", max(abs(o["stitched_deviation"]["mean"]) for o in st), 4)
        N.f("nWorstBallHi", max(o["worst_ball_miscov"]["mean"] for o in st), 3)
        for dim, tag in ((2, "Two"), (8, "Eight")):
            scs = [sc for sc in SCEN if sc in main and sc.endswith(f"d{dim}")]
            for gate, gt in (("all", "Inherit"), ("geo", "Geo"), ("pa", "Pa"), ("ns", "Ns"), ("rp", "Rp")):
                v = [main[sc]["ocgb_struct"]["gate"][gate]["mean"] for sc in scs]
                N.pct(f"n{gt}Pct{tag}Lo", min(v))
                N.pct(f"n{gt}Pct{tag}Hi", max(v))
        for sc in SCEN:
            if sc not in main:
                continue
            o = main[sc]["ocgb_struct"]
            t = SCEN_TAG[sc]
            N.f(f"nSlices{t}", o["slices"]["mean"], 1)
            N.f(f"nAlive{t}", o["n_alive_mean_post"]["mean"], 1)
            N.f(f"nBound{t}", o["budget_bound"]["mean"], 3)
            N.f(f"nStitched{t}", o["stitched_deviation"]["mean"], 4)
            N.f(f"nWorstBall{t}", o["worst_ball_miscov"]["mean"], 3)
            N.pct(f"nInheritPct{t}", o["gate"]["all"]["mean"])
            N.pct(f"nGeoPct{t}", o["gate"]["geo"]["mean"])
            N.pct(f"nPaPct{t}", o["gate"]["pa"]["mean"])
            N.pct(f"nNsPct{t}", o["gate"]["ns"]["mean"])
            N.pct(f"nRpPct{t}", o["gate"]["rp"]["mean"])
    det = syn.get("detect", {})
    if det:
        H = "H8000"
        for ch, tag in (("D2", "Dtwo"), ("ebh", "Ebh"), ("birth", "Birth"), ("split", "Splitev"), ("adwin", "Adwin"),
                        ("adwin_cell", "AdwinCell"), ("kswin", "Kswin")):
            dr = [det[sc][ch]["drift"][H]["rate"] for sc in SCEN if sc in det]
            ct = [det[sc][ch]["ctrl"][H]["rate"] for sc in SCEN if sc in det and det[sc][ch].get("ctrl")]
            dl = [det[sc][ch]["drift"][H]["median_delay"] for sc in SCEN if sc in det
                  and det[sc][ch]["drift"][H]["median_delay"] is not None]
            N.pct(f"n{tag}DetLo", min(dr))
            N.pct(f"n{tag}DetHi", max(dr))
            N.pct(f"n{tag}CtrlLo", min(ct) if ct else None)
            N.pct(f"n{tag}CtrlHi", max(ct) if ct else None)
            N.i(f"n{tag}DelayLo", min(dl) if dl else None)
            N.i(f"n{tag}DelayHi", max(dl) if dl else None)
        cert_lo = min(min(det[sc][ch]["drift"][H]["rate"] for ch in ("D2", "ebh")) for sc in SCEN if sc in det)
        cert_hi = max(max(det[sc][ch]["drift"][H]["rate"] for ch in ("D2", "ebh")) for sc in SCEN if sc in det)
        N.add("nCertDetLo", f"{100 * cert_lo:.0f}\\%")
        N.add("nCertDetHi", f"{100 * cert_hi:.0f}\\%")
        auc = [det[sc]["auc"]["drift"]["auc_certified"]["mean"] for sc in SCEN if sc in det]
        N.f("nAucLo", min(auc), 2)
        N.f("nAucHi", max(auc), 2)
        for ch, tag in (("D2", "Dtwo"), ("ebh", "Ebh"), ("birth", "Birth"), ("split", "Splitev"), ("adwin_cell", "AdwinCell")):
            pr = [det[sc][ch]["drift"][H]["precision"] for sc in SCEN if sc in det
                  and det[sc][ch]["drift"][H]["precision"] is not None]
            N.pct(f"n{tag}PrecLo", min(pr) if pr else None)
            N.pct(f"n{tag}PrecHi", max(pr) if pr else None)
        fr = [det[sc]["max_evalue"]["drift"]["frac_ge_1280"] for sc in SCEN if sc in det]
        N.pct("nEvalFracLo", min(fr))
        N.pct("nEvalFracHi", max(fr))
        cfr = [det[sc]["max_evalue"]["ctrl"]["frac_ge_1280"] for sc in SCEN if sc in det and "ctrl" in det[sc]["max_evalue"]]
        N.pct("nEvalCtrlFracHi", max(cfr))
        N.f("nEvalCtrlMedianHi", max(det[sc]["max_evalue"]["ctrl"]["median"] for sc in SCEN
                                     if sc in det and "ctrl" in det[sc]["max_evalue"]), 2)
        ctrl_auc = [det[sc]["auc"]["ctrl"]["auc_certified"]["mean"] for sc in SCEN if sc in det and "ctrl" in det[sc]["auc"]]
        N.f("nAucCtrlLo", min(ctrl_auc), 2)
        N.f("nAucCtrlHi", max(ctrl_auc), 2)
        # the control stream does not depend on the drift type: count each (dimension, seed) once
        n_ctrl = sum(det[sc]["D2"]["ctrl"][H]["n"] for sc in SCEN
                     if sc in det and det[sc]["D2"].get("ctrl") and sc.startswith("mean"))
        N.i("nCtrlRuns", n_ctrl)
        N.i("nCtrlCertSignals", sum(round(det[sc][ch]["ctrl"][H]["rate"] * det[sc][ch]["ctrl"][H]["n"])
                                    for sc in SCEN if sc in det for ch in ("D2", "ebh") if det[sc][ch].get("ctrl")))
    var = syn.get("variants", {})
    for v, tag in (("gov_off", "NoBudget"), ("gov_single", "SingleBall"), ("default", "Default"), ("gov_k4", "KFour"),
                   ("gov_k32", "KThirtytwo")):
        if v in var:
            sl = [var[v][sc]["slices"]["mean"] for sc in SCEN if sc in var[v]]
            dr = [var[v][sc]["ledger_drift"]["mean"] for sc in SCEN if sc in var[v]]
            if sl:
                N.i(f"n{tag}SlicesLo", min(sl))
                N.i(f"n{tag}SlicesHi", max(sl))
                N.f(f"n{tag}VarDriftLo", min(dr))
                N.f(f"n{tag}VarDriftHi", max(dr))
    if "gov_single" in var and "default" in var:
        dev_all = []
        for dim, tag in ((2, "Two"), (8, "Eight")):
            scs = [sc for sc in SCEN if sc.endswith(f"d{dim}") and sc in var["default"] and sc in var["gov_single"]]
            gap = [var["gov_single"][sc]["vol_post"]["mean"] - var["default"][sc]["vol_post"]["mean"] for sc in scs]
            N.f(f"nSingleVolGap{tag}Lo", min(gap), 1)
            N.f(f"nSingleVolGap{tag}Hi", max(gap), 1)
            big = [v for v in ("gov_k4", "default", "gov_k16", "gov_k32", "gov_r1", "gov_r10", "gov_off") if v in var]
            sl = [var[v][sc]["slices"]["mean"] for v in big for sc in scs]
            N.i(f"nBudgetSlices{tag}Lo", min(sl))
            N.i(f"nBudgetSlices{tag}Hi", max(sl))
            loss = [var["default"][sc]["ledger_drift"]["mean"] - var[v][sc]["ledger_drift"]["mean"]
                    for v in ("gov_k16", "gov_k32", "gov_r10", "gov_off") if v in var for sc in scs]
            N.f(f"nBudgetLoss{tag}", up3(max(loss)))
            dev = [abs(var[v][sc]["ledger_drift"]["mean"] - var["default"][sc]["ledger_drift"]["mean"])
                   for v in ("gov_k4", "gov_k16", "gov_k32", "gov_r1", "gov_r10", "gov_off") if v in var for sc in scs]
            N.f(f"nBudgetDev{tag}", up3(max(dev)))
            dev_all.extend(dev)
        if dev_all:
            N.f("nBudgetDevMax", up3(max(dev_all)))
            larger = [var[v][sc]["ledger_drift"]["mean"] - var["default"][sc]["ledger_drift"]["mean"]
                      for v in ("gov_k16", "gov_k32", "gov_r10", "gov_off") if v in var for sc in SCEN]
            N.f("nBudgetGainMax", up3(max(larger)))          # budgets larger than the default
            N.f("nBudgetLossMax", up3(-min(larger)))
    if "default" in var:
        def dev(names, scs):
            return [abs(var[n][sc]["ledger_drift"]["mean"] - var["default"][sc]["ledger_drift"]["mean"])
                    for n in names if n in var for sc in scs if sc in var[n]]
        gates = dev(("gate_cold", "gate_geo", "cold_fixed", "geo_fixed"), SCEN)
        life = dev(("purity", "decay", "purity_decay"), SCEN)
        if gates:
            N.f("nGateDevMax", max(gates))
        if life:
            N.f("nLifeDevMax", max(life))
        if "cold_fixed" in var:
            d2 = [sc for sc in SCEN if sc.endswith("d2")]
            N.f("nColdFixedAllTwoLo", min(var["cold_fixed"][sc]["ledger"]["mean"] for sc in d2))
            N.f("nColdFixedAllTwoHi", max(var["cold_fixed"][sc]["ledger"]["mean"] for sc in d2))
            N.f("nDefaultAllTwoLo", min(var["default"][sc]["ledger"]["mean"] for sc in d2))
            N.f("nDefaultAllTwoHi", max(var["default"][sc]["ledger"]["mean"] for sc in d2))
        if "shrink" in var:
            for dim, tag in ((2, "Two"), (8, "Eight")):
                scs = [sc for sc in SCEN if sc.endswith(f"d{dim}")]
                g = [var["shrink"][sc]["ledger_drift"]["mean"] - var["default"][sc]["ledger_drift"]["mean"] for sc in scs]
                N.f(f"nShrinkGain{tag}Lo", min(g))
                N.f(f"nShrinkGain{tag}Hi", max(g))
            N.f("nShrinkWorstDev", max(abs(var["shrink"][sc]["worst_ball"]["mean"] - var["default"][sc]["worst_ball"]["mean"]) for sc in SCEN))
            N.f("nShrinkAllLo", min(var["shrink"][sc]["ledger"]["mean"] for sc in SCEN))
            N.f("nShrinkAllHi", max(var["shrink"][sc]["ledger"]["mean"] for sc in SCEN))
        if "eta_005" in var and "eta_05" in var:
            d2 = [sc for sc in SCEN if sc.endswith("d2")]
            d8 = [sc for sc in SCEN if sc.endswith("d8")]
            for v, tag in (("eta_005", "Small"), ("eta_05", "Large")):
                N.f(f"nEta{tag}DriftTwoLo", min(var[v][sc]["ledger_drift"]["mean"] for sc in d2))
                N.f(f"nEta{tag}DriftTwoHi", max(var[v][sc]["ledger_drift"]["mean"] for sc in d2))
                N.f(f"nEta{tag}WorstLo", min(var[v][sc]["worst_ball"]["mean"] for sc in SCEN), 2)
                N.f(f"nEta{tag}WorstHi", max(var[v][sc]["worst_ball"]["mean"] for sc in SCEN), 2)
                N.f(f"nEta{tag}DeathTwoLo", min(var[v][sc]["ev_D2"]["mean"] for sc in d2), 2)
                N.f(f"nEta{tag}DeathTwoHi", max(var[v][sc]["ev_D2"]["mean"] for sc in d2), 2)
                N.f(f"nEta{tag}RescaleTwoLo", min(var[v][sc]["ev_D1"]["mean"] for sc in d2), 2)
                N.f(f"nEta{tag}RescaleTwoHi", max(var[v][sc]["ev_D1"]["mean"] for sc in d2), 2)
            etas = ("eta_005", "eta_01", "eta_05")
            N.f("nEtaDriftDevEight", max(abs(var[v][sc]["ledger_drift"]["mean"] - var["default"][sc]["ledger_drift"]["mean"])
                                         for v in etas for sc in d8))
            N.f("nEtaAllLo", min(var[v][sc]["ledger"]["mean"] for v in etas for sc in SCEN))
            N.f("nEtaSliceDev", max(abs(var[v][sc]["slices"]["mean"] - var["default"][sc]["slices"]["mean"])
                                    for v in etas for sc in SCEN), 1)
            N.f("nEtaVolDev", max(abs(var[v][sc]["vol_post"]["mean"] - var["default"][sc]["vol_post"]["mean"])
                                  for v in etas for sc in SCEN), 2)
    sh = S.get("shell") or {}
    if sh.get("ring"):
        for sys_, tag in (("ocgb", "Ocgb"), ("global", "Global"), ("perball", "Perball")):
            N.f(f"nRing{tag}", sh["ring"][sys_]["ledger_ring"]["mean"], 2)
            N.f(f"nRing{tag}All", sh["ring"][sys_]["ledger"]["mean"])
    if sh.get("cluster"):
        N.f("nClusterSingle", sh["cluster"]["global_K1"]["ledger_minority"]["mean"], 2)
        N.f("nClusterSingleSet", sh["cluster"]["global_K1"]["set_minority"]["mean"])
        N.f("nClusterOcgb", sh["cluster"]["ocgb"]["ledger_minority"]["mean"], 2)
        N.f("nClusterOcgbSet", sh["cluster"]["ocgb"]["set_minority"]["mean"], 2)
    real = S.get("real", {})
    sets, leds = [], []
    for st in REAL:
        r = real.get(st, {}).get("default")
        if not r:
            continue
        t = REAL_TAG[st]
        for sys_ in SYS_TAG:
            if sys_ in r:
                N.f(f"n{t}{SYS_TAG[sys_]}Ledger", r[sys_]["ledger"]["mean"])
                N.f(f"n{t}{SYS_TAG[sys_]}Set", r[sys_]["set"]["mean"])
                N.f(f"n{t}{SYS_TAG[sys_]}Sat", r[sys_]["sat"]["mean"])
                N.f(f"n{t}{SYS_TAG[sys_]}Vol", r[sys_]["volume"]["mean"], 2)
        sets.append(r["ocgb"]["set"]["mean"])
        leds.append(r["ocgb"]["ledger"]["mean"])
        N.i(f"n{t}Slices", r["ocgb_struct"]["slices"]["mean"])
        for v, vt in (("gov_off", "Off"), ("gov_all", "All"), ("gov_single", "Single")):
            rv = real.get(st, {}).get(v)
            if rv:
                N.f(f"n{t}{vt}Ledger", rv["ocgb"]["ledger"]["mean"])
                N.f(f"n{t}{vt}Set", rv["ocgb"]["set"]["mean"])
                N.f(f"n{t}{vt}Sat", rv["ocgb"]["sat"]["mean"])
                N.i(f"n{t}{vt}Slices", rv["ocgb_struct"]["slices"]["mean"])
                N.f(f"n{t}{vt}Vol", rv["ocgb"]["volume"]["mean"], 2)
                N.f(f"n{t}{vt}VolGap", rv["ocgb"]["volume"]["mean"] - r["ocgb"]["volume"]["mean"], 2)
                N.f(f"n{t}{vt}VolDrop", r["ocgb"]["volume"]["mean"] - rv["ocgb"]["volume"]["mean"], 2)
    g = S.get("gentd26", {}).get("default")
    if g:
        for sys_ in SYS_TAG:
            if sys_ in g:
                N.f(f"nGen{SYS_TAG[sys_]}Ledger", g[sys_]["ledger"]["mean"])
                N.f(f"nGen{SYS_TAG[sys_]}Set", g[sys_]["set"]["mean"])
                N.f(f"nGen{SYS_TAG[sys_]}Sat", g[sys_]["sat"]["mean"])
        sets.append(g["ocgb"]["set"]["mean"])
        leds.append(g["ocgb"]["ledger"]["mean"])
        N.i("nGenSlices", g["structure"]["slices"]["mean"])
        a = g.get("anchors", {})
        if a.get("hit30"):
            for k, tag in (("struct", "Struct"), ("cert", "Cert")):
                N.pct(f"nGenHit{tag}", a["hit30"][k]["mean"])
                N.pct(f"nGenBase{tag}", a["base30"][k]["mean"])
        if a.get("n_tiling_windows"):
            N.i("nGenTilingWindows", a["n_tiling_windows"])      # 30-min windows tiling the trace
        nw = g.get("null_windows", {})                           # low-activity windows of that tiling
        if nw.get("fa_rate"):
            N.pct("nGenNullStruct", nw["fa_rate"]["struct"]["mean"])
            N.pct("nGenNullCert", nw["fa_rate"]["cert"]["mean"])
            N.i("nGenNullWindows", nw["n"])
            ev = [w["n_events"] for w in nw.get("windows", []) if "n_events" in w]
            if ev:
                N.i("nGenNullEventsLo", min(ev))
                N.i("nGenNullEventsHi", max(ev))
        per = a.get("per_anchor") or []
        if per:
            f0 = per[0]
            N.f("nGenFirstShift", f0["shift_l2"], 2)
            N.pct("nGenFirstTvPct", f0["tv_percentile"]["mean"])
            N.pct("nGenFirstCert", f0["hit30_cert"])
            N.pct("nGenFirstStruct", f0["hit30_struct"])
            if f0.get("median_delay_cert_s") is not None:        # undefined when no seed signals
                N.f("nGenFirstDelayMin", f0["median_delay_cert_s"] / 60.0, 0)
            if f0.get("tv_pre_s") is not None:
                N.i("nGenFirstHistMin", f0["tv_pre_s"] / 60.0)    # routing history after warm-up
            if f0.get("tv_n_reference") is not None:
                N.i("nGenTvRefN", f0["tv_n_reference"])
            hit = [x["shift_l2"] for x in per if x["hit30_cert"] > 0]  # transitions with a certified signal
            if hit:
                N.f("nGenCertShiftLo", min(hit), 2)                       # same rounding as Table S6
                N.f("nGenCertShiftHi", max(hit), 2)
                frac = [x["hit30_cert"] for x in per if x["hit30_cert"] > 0]
                N.pct("nGenCertSeedLo", min(frac))
                N.pct("nGenCertSeedHi", max(frac))
            later = [x["hit30_cert"] for x in per[1:]]
            N.pct("nGenLaterCertLo", min(later))
            N.pct("nGenLaterCertHi", max(later))
            tvl = [x["tv_percentile"]["mean"] for x in per[1:]]
            N.pct("nGenLaterTvLo", min(tvl))
            N.pct("nGenLaterTvHi", max(tvl))
        cp = g.get("coupling")
        if cp:
            N.f("nGenMicroShiftMax", up3(cp["micro_shift_absmax"]))  # warm-up standard deviations
            if cp.get("micro_shift_std"):
                N.f("nGenMicroShiftSdLo", min(cp["micro_shift_std"]), 2)   # spread across events
                N.f("nGenMicroShiftSdHi", max(cp["micro_shift_std"]), 2)
        regs = {"storm(>=50 pods/5min)": "Storm", "mid": "Mid", "quiet(<15)": "Quiet"}
        for sys_ in ("ocgb", "global", "perball"):
            for rk, rt in regs.items():
                N.f(f"nGen{SYS_TAG[sys_]}Set{rt}", g[sys_]["set_by_regime"][rk]["mean"])
        N.f("nGenOcgbAbstain", g["ocgb"]["actions"][2]["mean"])
        N.f("nGenGlobalAbstain", g["global"]["actions"][2]["mean"])
        gv = S.get("gentd26", {})
        if gv.get("gov_off"):
            N.i("nGenOffSlices", gv["gov_off"]["structure"]["slices"]["mean"])
    slow = [st for st in REAL[3:] if real.get(st, {}).get("default")]      # Yearbook and CIFAR-10-C streams
    if slow:
        N.f("nSlowDriftAdaptiveDev", up3(max(abs(real[st]["default"][b]["ledger"]["mean"] - 0.9)
                                             for st in slow for b in ("ocgb", "global", "perball", "nexcp", "dtaci"))))
    sats = []
    if real.get("airlines", {}).get("default"):
        sats += [real["airlines"]["default"][b]["sat"]["mean"] for b in ("global", "perball", "nexcp", "dtaci")]
    if g:
        sats += [g[b]["sat"]["mean"] for b in ("global", "perball", "nexcp", "dtaci")]
    if sats:
        N.pct("nBaseSatLo", min(sats))
        N.pct("nBaseSatHi", max(sats))
    if sets:
        N.f("nRealSetLo", min(sets))
        N.f("nRealSetHi", max(sets))
        N.f("nRealLedgerLo", min(leds))
        N.f("nRealLedgerHi", max(leds))
    if S.get("max_balls_default"):
        N.i("nMaxBallsDefault", S["max_balls_default"])
    o = S.get("overhead", {})
    if o.get("balls"):
        b = {e["m"]: e for e in o["balls"]}
        for m, tag in ((1, "One"), (16, "Sixteen"), (64, "Sixtyfour"), (256, "TwoFiftySix")):
            if m in b:
                N.f(f"nUsMedian{tag}", b[m]["us_median"]["mean"], 0)
                N.f(f"nUsMean{tag}", b[m]["us_mean"]["mean"], 0)
                N.i(f"nThroughput{tag}", b[m]["throughput"]["mean"])
                N.f(f"nMemMb{tag}", b[m]["memory_mb"]["mean"], 2)
        if "fit_us_median" in o:
            N.f("nFitIntercept", o["fit_us_median"]["intercept_us"], 0)
            N.f("nFitSlope", o["fit_us_median"]["slope_us_per_ball"], 2)
    if o.get("length"):
        bl = o["length"]["blocks"]
        N.f("nLenFirstUs", bl[0]["us_median"], 0)
        N.f("nLenLastUs", bl[-1]["us_median"], 0)
        N.f("nLenMemMb", bl[-1]["memory_mb"], 2)
    if o.get("streams"):
        thr = [e["throughput"] for e in o["streams"].values()]
        N.i("nStreamThroughputLo", min(thr))
        N.i("nStreamThroughputHi", max(thr))
        ratio = [e["us_mean"] / e["global_us"] for e in o["streams"].values()]
        N.f("nCostRatioLo", min(ratio), 0)
        N.f("nCostRatioHi", max(ratio), 0)
        N.f("nStreamMemHi", max(e["memory_mb_max"] for e in o["streams"].values()), 1)
        N.f("nStreamUsLo", min(e["us_mean"] for e in o["streams"].values()), 0)
        N.f("nStreamUsHi", max(e["us_mean"] for e in o["streams"].values()), 0)
    return N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    with open(os.path.join(a.results, "summary.json")) as f:
        S = json.load(f)
    N = build(S, a.results)
    # every number macro used in the manuscript, the response letter or the cover letter must exist
    import glob
    import re
    used = set()
    root = os.path.join(HERE, "..")
    for pat in ("manuscript/sections/*.tex", "manuscript/tools/*.tex", "manuscript/*.tex", "response/*.tex"):
        for fn in glob.glob(os.path.join(root, pat)):
            if os.path.basename(fn) == "numbers.tex":
                continue
            with open(fn) as fh:
                used |= set(re.findall(r"\\(n[A-Z][A-Za-z]+)\b", fh.read()))
    known_tex = {"newcommand", "noindent", "newline", "normalsize", "nolinkurl", "newtheorem", "newif",
                 "newenvironment", "nonumber", "notin", "nabla", "neq", "nu", "ne", "ni", "newpage", "numberwithin"}
    missing = sorted(u for u in used if u not in N.items and u not in known_tex)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("% generated by code/make_numbers.py from summary.json; do not edit\n")
        for k, v in N.items.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
        for k in missing:
            f.write(f"\\newcommand{{\\{k}}}{{\\textbf{{??}}}}\n")
    print(f"wrote {len(N.items)} numbers to {OUT}; used in the text: {len(used)}; "
          f"MISSING: {len(missing)} {missing if missing else ''}")
    if a.show:
        for k, v in N.items.items():
            print(f"{k:38s} {v}")


if __name__ == "__main__":
    main()
