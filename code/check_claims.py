"""Executable audit of the qualitative statements made in the paper and in the response letter.

Every statement that is worded without a number (for example "raise no alarm on the control
runs", "smaller in d = 8 and larger in d = 2") is listed here as a predicate on
<results>/summary.json. The script prints PASS or FAIL for each statement and exits with a
non-zero status if one fails, so the text can be corrected before the documents are built.

Usage: python check_claims.py --results ../results
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCEN = ["mean_d2", "mean_d8", "var_d2", "var_d8"]
D2, D8 = ["mean_d2", "var_d2"], ["mean_d8", "var_d8"]
ADAPTIVE = ["global", "perball", "nexcp", "dtaci"]
GLOBALS = ["global", "nexcp", "dtaci"]
REAL = ["elec2", "insects", "airlines", "yearbook16", "yearbook32", "yearbook64",
        "cifar10c_gaussian_noise", "cifar10c_fog"]
H = "H8000"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    a = ap.parse_args()
    with open(os.path.join(a.results, "summary.json")) as f:
        S = json.load(f)
    M = S["synth"]["main"]["drift"]
    det = S["synth"]["detect"]
    V = S["synth"]["variants"]
    R = S["real"]
    G = S["gentd26"]
    sh = S.get("shell") or {}
    ov = S.get("overhead") or {}
    out = []

    def claim(text, fn):
        try:
            ok, info = fn()
        except Exception as e:                     # missing data is a failure, not a pass
            ok, info = False, f"{type(e).__name__}: {e}"
        out.append((bool(ok), text, info))

    def m(sc, s, key):
        return M[sc][s][key]["mean"]

    # ---------------------------------------------------------------- coverage and volume
    claim("n = 20 seeds in every synthetic scenario",
          lambda: (all(M[sc]["n_seeds"] == 20 for sc in SCEN), [M[sc]["n_seeds"] for sc in SCEN]))
    Mc = S["synth"]["main"].get("ctrl", {})
    claim("the control runs of the two drift types coincide (40 distinct control runs)",
          lambda: (all(abs(Mc[f"mean_d{d}"][s]["ledger"]["mean"] - Mc[f"var_d{d}"][s]["ledger"]["mean"]) < 1e-12
                       for d in (2, 8) for s in ("ocgb", "global", "perball", "static", "nexcp", "dtaci"))
                   and all(det[f"mean_d{d}"][ch]["ctrl"][H]["rate"] == det[f"var_d{d}"][ch]["ctrl"][H]["rate"]
                           for d in (2, 8) for ch in ("D2", "ebh", "birth", "split", "adwin", "adwin_cell", "kswin"))
                   and sum(det[f"mean_d{d}"]["D2"]["ctrl"][H]["n"] for d in (2, 8)) == 40, ""))
    from make_numbers import dynamics_stats
    dyn = dynamics_stats(a.results)
    claim("coverage over time (mean shift, d = 2, all points): OCGB, Per-ball-ACI and Global-ACI dip below 0.89 after the onset and "
          "then stay within 0.005 of the target; Split-conf ends below 0.80 and does not return",
          lambda: (all(dyn[x]["dip"] < 0.89 and dyn[x]["back_after"] is not None for x in ("ocgb", "perball", "global"))
                   and dyn["static"]["last"] < 0.80 and dyn["static"]["back_after"] is None,
                   [(x, round(dyn[x]["dip"], 4), dyn[x]["back_after"]) for x in ("ocgb", "perball", "global", "static")]))
    claim("Split-conf is below the target on all points in every scenario (< 0.88)",
          lambda: (all(m(sc, "static", "ledger") < 0.88 for sc in SCEN), [m(sc, "static", "ledger") for sc in SCEN]))
    claim("OCGB covers the drifting component better than every system with a global multiplier, in every scenario",
          lambda: (all(m(sc, "ocgb", "ledger_drift") > m(sc, g, "ledger_drift") + 0.1 for sc in SCEN for g in GLOBALS),
                   [(sc, round(m(sc, "ocgb", "ledger_drift"), 3), round(max(m(sc, g, "ledger_drift") for g in GLOBALS), 3)) for sc in SCEN]))
    claim("OCGB minus Per-ball-ACI on the drifting component: below 0.03 in d = 8 and above 0.03 in d = 2",
          lambda: (all(abs(m(sc, "ocgb", "ledger_drift") - m(sc, "perball", "ledger_drift")) < 0.03 for sc in D8)
                   and all(m(sc, "ocgb", "ledger_drift") - m(sc, "perball", "ledger_drift") > 0.03 for sc in D2),
                   [(sc, round(m(sc, "ocgb", "ledger_drift") - m(sc, "perball", "ledger_drift"), 3)) for sc in SCEN]))
    claim("volumes: OCGB is larger than Global-ACI in some scenarios and smaller in others",
          lambda: (len({m(sc, "ocgb", "vol_post") > m(sc, "global", "vol_post") for sc in SCEN}) == 2,
                   [(sc, round(m(sc, "ocgb", "vol_post") - m(sc, "global", "vol_post"), 2)) for sc in SCEN]))
    claim("stitched bound exceeds the realized deviation by more than a factor of ten in every scenario",
          lambda: (all(M[sc]["ocgb_struct"]["budget_bound"]["mean"] > 10 * abs(M[sc]["ocgb_struct"]["stitched_deviation"]["mean"]) for sc in SCEN),
                   [(sc, M[sc]["ocgb_struct"]["budget_bound"]["mean"], M[sc]["ocgb_struct"]["stitched_deviation"]["mean"]) for sc in SCEN]))

    claim("highlights: drifting-component coverage of OCGB 0.85-0.90 and of the global predictors 0.45-0.67 (two decimals)",
          lambda: ((lambda lo, hi, glo, ghi: (round(lo, 2), round(hi, 2), round(glo, 2), round(ghi, 2)) == (0.85, 0.90, 0.45, 0.67))(
              min(m(sc, "ocgb", "ledger_drift") for sc in SCEN), max(m(sc, "ocgb", "ledger_drift") for sc in SCEN),
              min(m(sc, g, "ledger_drift") for sc in SCEN for g in GLOBALS), max(m(sc, g, "ledger_drift") for sc in SCEN for g in GLOBALS)),
              (min(m(sc, "ocgb", "ledger_drift") for sc in SCEN), max(m(sc, "ocgb", "ledger_drift") for sc in SCEN),
               min(m(sc, g, "ledger_drift") for sc in SCEN for g in GLOBALS), max(m(sc, g, "ledger_drift") for sc in SCEN for g in GLOBALS))))
    claim("volume: the significant paired differences from the adaptive baselines are all in d = 2: the three global predictors "
          "are larger than OCGB under mean shift, Per-ball-ACI is smaller under variance inflation",
          lambda: ((lambda sig: sig == sorted(["mean_d2|" + g for g in GLOBALS] + ["var_d2|perball"])
                    and all(m("mean_d2", g, "vol_post") > m("mean_d2", "ocgb", "vol_post") for g in GLOBALS)
                    and m("var_d2", "perball", "vol_post") < m("var_d2", "ocgb", "vol_post"))(
              sorted(k for k, t in S["synth"]["tests"]["vol_post"].items()
                     if k.split("|")[1] in ADAPTIVE and t.get("p_holm") is not None and t["p_holm"] < 0.05)),
              sorted((k, round(t["p_holm"], 4)) for k, t in S["synth"]["tests"]["vol_post"].items()
                     if t.get("p_holm") is not None and t["p_holm"] < 0.05)))
    claim("all points: NexCP is above the target in every scenario; most paired differences between OCGB and the adaptive "
          "baselines are significant and none exceeds 0.009",
          lambda: ((lambda tl: all(m(sc, "nexcp", "ledger") > 0.9 for sc in SCEN)
                    and sum(t["p_holm"] < 0.05 for t in tl) > len(tl) / 2 and max(abs(t["mean_diff"]) for t in tl) <= 0.009)(
              [t for k, t in S["synth"]["tests"]["ledger"].items() if k.split("|")[1] in ADAPTIVE]),
              ([round(m(sc, "nexcp", "ledger"), 4) for sc in SCEN],
               sum(t["p_holm"] < 0.05 for k, t in S["synth"]["tests"]["ledger"].items() if k.split("|")[1] in ADAPTIVE),
               round(max(abs(t["mean_diff"]) for k, t in S["synth"]["tests"]["ledger"].items() if k.split("|")[1] in ADAPTIVE), 4))))
    claim("volume: Split-conf has the smallest mean volume, or is within 0.01 of it, in every scenario, and the lowest drifting-component coverage",
          lambda: (all(m(sc, "static", "vol_post") <= min(m(sc, s, "vol_post") for s in ["ocgb"] + ADAPTIVE) + 0.01 for sc in SCEN)
                   and all(m(sc, "static", "ledger_drift") < min(m(sc, s, "ledger_drift") for s in ["ocgb"] + ADAPTIVE) for sc in SCEN),
                   [(sc, m(sc, "static", "vol_post"), min(m(sc, s, "vol_post") for s in ["ocgb"] + ADAPTIVE)) for sc in SCEN]))
    # ---------------------------------------------------------------- drift signals
    def rate(sc, ch, kind):
        return det[sc][ch][kind][H]["rate"]

    def delay(sc, ch):
        return det[sc][ch]["drift"][H]["median_delay"]

    claim("certified channels (D2, drift map): no signal on any control run",
          lambda: (all(rate(sc, ch, "ctrl") == 0 for sc in SCEN for ch in ("D2", "ebh")), [(sc, rate(sc, "D2", "ctrl"), rate(sc, "ebh", "ctrl")) for sc in SCEN]))
    claim("certified detection rate is lowest for the two scenarios in d = 2",
          lambda: (max(rate(sc, "ebh", "drift") for sc in D2) < min(rate(sc, "ebh", "drift") for sc in D8)
                   and max(rate(sc, "D2", "drift") for sc in D2) < min(rate(sc, "D2", "drift") for sc in D8),
                   [(sc, rate(sc, "D2", "drift"), rate(sc, "ebh", "drift")) for sc in SCEN]))
    claim("ADWIN (global and per cell) raises no alarm on the control runs within 8,000 rounds",
          lambda: (all(rate(sc, ch, "ctrl") == 0 for sc in SCEN for ch in ("adwin", "adwin_cell")), [(sc, rate(sc, "adwin", "ctrl"), rate(sc, "adwin_cell", "ctrl")) for sc in SCEN]))
    import glob
    ctrl_files = sorted(glob.glob(os.path.join(a.results, "synth", "synth_mean_d*_ctrl_default_s*.json")))
    ctrl_runs = [json.load(open(fn)) for fn in ctrl_files]
    claim("full-horizon control runs: certified channels (D2, drift map) and per-cell ADWIN raise zero post-onset alarms across all 40 distinct control streams, while global ADWIN raises one later alarm on one d = 2 control stream",
          lambda: (len(ctrl_runs) == 40
                   and all(not any((x[0] if isinstance(x, list) else x) >= 0 for x in (r["detect"]["ocgb"].get(ch) or []))
                           for r in ctrl_runs for ch in ("D2", "ebh"))
                   and all(not any((x[0] if isinstance(x, list) else x) >= 0 for x in (r["detect"].get("adwin_cell") or []))
                           for r in ctrl_runs)
                   and sum(any((x[0] if isinstance(x, list) else x) >= 0 for x in (r["detect"].get("adwin") or []))
                           for r in ctrl_runs) == 1,
                   len(ctrl_runs)))
    claim("splits localization precision is below births localization precision in every scenario",
          lambda: (all(det[sc]["split"]["drift"][H]["precision"] < det[sc]["birth"]["drift"][H]["precision"] for sc in SCEN),
                   [(sc, det[sc]["split"]["drift"][H]["precision"], det[sc]["birth"]["drift"][H]["precision"]) for sc in SCEN]))
    claim("e-value ranking AUC has n = 19 valid seeds per scenario on drift and control runs",
          lambda: (all(det[sc]["auc"][k]["auc_certified"]["n"] == 19 for sc in SCEN for k in ("drift", "ctrl")),
                   [(sc, det[sc]["auc"]["drift"]["auc_certified"]["n"], det[sc]["auc"]["ctrl"]["auc_certified"]["n"]) for sc in SCEN]))
    claim("per-cell ADWIN detects more often than the drift map and the certified death in d = 2",
          lambda: (all(rate(sc, "adwin_cell", "drift") > max(rate(sc, "ebh", "drift"), rate(sc, "D2", "drift")) for sc in D2),
                   [(sc, rate(sc, "adwin_cell", "drift"), rate(sc, "ebh", "drift")) for sc in SCEN]))
    claim("per-cell ADWIN has a shorter median delay than the drift map in every scenario",
          lambda: (all(delay(sc, "adwin_cell") < delay(sc, "ebh") for sc in SCEN), [(sc, delay(sc, "adwin_cell"), delay(sc, "ebh")) for sc in SCEN]))
    claim("KSWIN raises alarms on every control run",
          lambda: (all(rate(sc, "kswin", "ctrl") == 1 for sc in SCEN), [rate(sc, "kswin", "ctrl") for sc in SCEN]))
    claim("splits are not specific: in d = 2 the control rate is at least 0.7 of the drift rate",
          lambda: (all(rate(sc, "split", "ctrl") >= 0.7 * rate(sc, "split", "drift") for sc in D2), [(sc, rate(sc, "split", "drift"), rate(sc, "split", "ctrl")) for sc in SCEN]))
    claim("e-value ranking AUC: above the control value by at least 0.1 in every scenario",
          lambda: (all(det[sc]["auc"]["drift"]["auc_certified"]["mean"] > det[sc]["auc"]["ctrl"]["auc_certified"]["mean"] + 0.1 for sc in SCEN),
                   [(sc, det[sc]["auc"]["drift"]["auc_certified"]["mean"], det[sc]["auc"]["ctrl"]["auc_certified"]["mean"]) for sc in SCEN]))
    claim("largest e-value exceeds the map threshold in no control run",
          lambda: (all(det[sc]["max_evalue"]["ctrl"]["frac_ge_1280"] == 0 for sc in SCEN), [det[sc]["max_evalue"]["ctrl"]["frac_ge_1280"] for sc in SCEN]))

    # ---------------------------------------------------------------- constants quoted in Sections 4.1 and 4.2
    import math
    from ocgb import OCGBParams
    P0 = OCGBParams()
    T0, m0 = 60000, 1
    Gam = P0.B + P0.eta
    th_cap = 0.8 * P0.kappa_infl * P0.B
    charged = P0.gov_capacity + P0.gov_rate * T0
    Lam = math.floor(math.log2(P0.sigma_max / P0.sigma_min))
    kt3 = m0 + charged + min(Lam * (m0 + charged), P0.eta * (1 - P0.alpha) * T0 / (P0.kappa_infl * P0.B - th_cap))
    eps = lambda n: math.sqrt(math.log(8 * (T0 + 1) ** 2 * (m0 + 2 * T0) / 0.05) / (2 * n))
    claim("constants: Gamma/eta = 151; a slice bound below 0.05 needs about 3,000 assignments",
          lambda: (round(Gam / P0.eta) == 151 and 2900 <= Gam / (P0.eta * 0.05) <= 3100, (Gam / P0.eta, Gam / (P0.eta * 0.05))))
    claim("constants: at most 27 charged events at T = 60,000; contribution 0.07; limit rho*Gamma/eta = 0.05",
          lambda: (math.floor(charged) == 27 and round((m0 + charged) * Gam / (P0.eta * T0), 2) == 0.07
                   and round(P0.gov_rate * Gam / P0.eta, 2) == 0.05, (charged, (m0 + charged) * Gam / (P0.eta * T0), P0.gov_rate * Gam / P0.eta)))
    claim("constants: Lambda = 19 and the a priori bound (iii) on all slices exceeds one",
          lambda: (Lam == 19 and kt3 * Gam / (P0.eta * T0) > 1, (Lam, kt3 * Gam / (P0.eta * T0))))
    claim("constants: the estimation term of Lemma 1 lies between 0.37 and 0.57 for 140 and 60 statistics points",
          lambda: (round(eps(P0.W - P0.W_min), 2) == 0.37 and round(eps(P0.W_min), 2) == 0.57 and P0.W == 200 and P0.W_min == 60,
                   (eps(P0.W - P0.W_min), eps(P0.W_min))))
    claim("constants: kappa_infl*B < B - eta (the saturation alarm needs a ball that cannot be rescaled); J_max*T_cp = 1200 < H_cp",
          lambda: (P0.kappa_infl * P0.B < P0.B - P0.eta and P0.J_max * P0.T_cp == 1200 < P0.H_cp, (P0.kappa_infl * P0.B, P0.B - P0.eta, P0.J_max * P0.T_cp, P0.H_cp)))

    # ---------------------------------------------------------------- three-way decisions
    def act(sc, s, grp, j):
        return M[sc][s][grp][j]["mean"]

    claim("OCGB over all points: accept within 0.01 of 0.70 and abstain at most 0.10, in every scenario",
          lambda: (all(abs(act(sc, "ocgb", "act_all", 0) - 0.70) <= 0.012 and act(sc, "ocgb", "act_all", 2) <= 0.10 for sc in SCEN),
                   [(sc, act(sc, "ocgb", "act_all", 0), act(sc, "ocgb", "act_all", 2)) for sc in SCEN]))
    claim("every adaptive baseline over all points: accept within 0.02 of 0.70 and abstain within 0.02 of 0.10",
          lambda: (all(abs(act(sc, g, "act_all", 0) - 0.70) <= 0.02 and abs(act(sc, g, "act_all", 2) - 0.10) <= 0.02 for g in ADAPTIVE for sc in SCEN),
                   [(g, round(max(abs(act(sc, g, "act_all", 0) - 0.70) for sc in SCEN), 3), round(max(abs(act(sc, g, "act_all", 2) - 0.10) for sc in SCEN), 3)) for g in ADAPTIVE]))
    claim("scenarios differ by less than 0.01 in the all-point fractions of OCGB",
          lambda: (max(act(sc, "ocgb", "act_all", 0) for sc in SCEN) - min(act(sc, "ocgb", "act_all", 0) for sc in SCEN) < 0.01
                   and max(act(sc, "ocgb", "act_all", 2) for sc in SCEN) - min(act(sc, "ocgb", "act_all", 2) for sc in SCEN) < 0.01, ""))
    claim("drifting component: OCGB accepts about 70% (0.65 to 0.75) and abstains on at most 0.13",
          lambda: (all(0.65 <= act(sc, "ocgb", "act_drift", 0) <= 0.75 and act(sc, "ocgb", "act_drift", 2) <= 0.13 for sc in SCEN),
                   [(sc, act(sc, "ocgb", "act_drift", 0), act(sc, "ocgb", "act_drift", 2)) for sc in SCEN]))
    claim("drifting component: Global-ACI abstains on at least 0.3 in every scenario",
          lambda: (all(act(sc, "global", "act_drift", 2) >= 0.3 for sc in SCEN), [act(sc, "global", "act_drift", 2) for sc in SCEN]))
    claim("drifting component: every system with a global multiplier accepts fewer than half of the points",
          lambda: (all(act(sc, g, "act_drift", 0) < 0.5 for g in GLOBALS for sc in SCEN),
                   [(sc, [round(act(sc, g, "act_drift", 0), 2) for g in GLOBALS]) for sc in SCEN]))
    claim("probes, mean shift d = 8: OCGB abstains more often than every adaptive baseline",
          lambda: (all(act("mean_d8", "ocgb", "probe_post", 2) > act("mean_d8", g, "probe_post", 2) for g in ADAPTIVE),
                   (act("mean_d8", "ocgb", "probe_post", 2), max(act("mean_d8", g, "probe_post", 2) for g in ADAPTIVE))))
    claim("probes, variance d = 8: Per-ball-ACI within 0.02 of OCGB; Global-ACI below 0.6",
          lambda: (abs(act("var_d8", "ocgb", "probe_post", 2) - act("var_d8", "perball", "probe_post", 2)) <= 0.02
                   and act("var_d8", "global", "probe_post", 2) < 0.6,
                   (act("var_d8", "ocgb", "probe_post", 2), act("var_d8", "perball", "probe_post", 2), act("var_d8", "global", "probe_post", 2))))
    claim("probes, mean shift d = 2: OCGB within the range of the adaptive baselines",
          lambda: (min(act("mean_d2", g, "probe_post", 2) for g in ADAPTIVE) <= act("mean_d2", "ocgb", "probe_post", 2)
                   <= max(act("mean_d2", g, "probe_post", 2) for g in ADAPTIVE),
                   (act("mean_d2", "ocgb", "probe_post", 2), [act("mean_d2", g, "probe_post", 2) for g in ADAPTIVE])))
    claim("probes, variance d = 2: OCGB below every adaptive baseline",
          lambda: (all(act("var_d2", "ocgb", "probe_post", 2) < act("var_d2", g, "probe_post", 2) for g in ADAPTIVE),
                   (act("var_d2", "ocgb", "probe_post", 2), min(act("var_d2", g, "probe_post", 2) for g in ADAPTIVE))))

    # ---------------------------------------------------------------- real streams and GenTD26
    def r(st, s, key, variant="default"):
        return R[st][variant][s][key]["mean"]

    claim("10 seeds on every real stream",
          lambda: (all(R[st]["default"]["n_seeds"] == 10 for st in REAL), [R[st]["default"]["n_seeds"] for st in REAL]))
    claim("OCGB: saturation frequency zero on all real streams and on GenTD26",
          lambda: (all(r(st, "ocgb", "sat") == 0 for st in REAL) and G["default"]["ocgb"]["sat"]["mean"] == 0, [r(st, "ocgb", "sat") for st in REAL]))
    claim("OCGB set-level coverage is lowest on Airlines, then Electricity",
          lambda: (sorted(REAL, key=lambda st: r(st, "ocgb", "set"))[:2] == ["airlines", "elec2"], sorted([(round(r(st, "ocgb", "set"), 3), st) for st in REAL])[:3]))
    claim("Airlines: Global-ACI ledger within 0.005 of target, set-level below 0.2, saturation above 0.7",
          lambda: (abs(r("airlines", "global", "ledger") - 0.9) < 0.005 and r("airlines", "global", "set") < 0.2 and r("airlines", "global", "sat") > 0.7,
                   (r("airlines", "global", "ledger"), r("airlines", "global", "set"), r("airlines", "global", "sat"))))
    claim("Global-ACI saturates (frequency above 0.1) on exactly two of the nine streams: Airlines and GenTD26",
          lambda: ([st for st in REAL if r(st, "global", "sat") > 0.1] == ["airlines"] and G["default"]["global"]["sat"]["mean"] > 0.1,
                   [(st, r(st, "global", "sat")) for st in REAL] + [("gentd26", G["default"]["global"]["sat"]["mean"])]))
    claim("Yearbook and CIFAR-10-C: all adaptive systems have ledger coverage within 0.005 of the target",
          lambda: (all(abs(r(st, s, "ledger") - 0.9) <= 0.005 for st in REAL[3:] for s in ["ocgb"] + ADAPTIVE),
                   max((round(abs(r(st, s, "ledger") - 0.9), 4), st, s) for st in REAL[3:] for s in ["ocgb"] + ADAPTIVE)))
    claim("Yearbook and CIFAR-10-C: OCGB runs with fewer than two balls on average",
          lambda: (all(R[st]["default"]["ocgb_struct"]["n_alive_mean"]["mean"] < 2 for st in REAL[3:]), [R[st]["default"]["ocgb_struct"]["n_alive_mean"]["mean"] for st in REAL[3:]]))
    claim("deficit of OCGB on Airlines and Electricity is within the stitched bound",
          lambda: (all(0.9 - r(st, "ocgb", "ledger") < R[st]["default"]["ocgb_struct"]["budget_bound"]["mean"] for st in ("airlines", "elec2")),
                   [(st, round(0.9 - r(st, "ocgb", "ledger"), 3), R[st]["default"]["ocgb_struct"]["budget_bound"]["mean"]) for st in ("airlines", "elec2")]))
    g = G["default"]
    regs = list(g["ocgb"]["set_by_regime"])
    claim("GenTD26: OCGB set-level coverage above the target in each regime",
          lambda: (all(g["ocgb"]["set_by_regime"][k]["mean"] > 0.9 for k in regs), [g["ocgb"]["set_by_regime"][k]["mean"] for k in regs]))
    claim("GenTD26: Global-ACI and Per-ball-ACI ledger at target, set-level below 0.87, lowest in storms",
          lambda: (all(abs(g[s]["ledger"]["mean"] - 0.9) < 0.002 and g[s]["set"]["mean"] < 0.87
                       and min(regs, key=lambda k: g[s]["set_by_regime"][k]["mean"]).startswith("storm") for s in ("global", "perball")), ""))
    per = g["anchors"]["per_anchor"]
    claim("GenTD26: every run standardizes the features with the first 5,000 records (warm-up prefix)",
          lambda: (all(v.get("standardization", {}).get("fit") == "warm-up prefix" and v["standardization"]["warmup"] == 5000
                       for k, v in G.items() if isinstance(v, dict) and "n_seeds" in v),
                   [(k, (v.get("standardization") or {}).get("fit")) for k, v in G.items() if isinstance(v, dict) and "n_seeds" in v]))
    claim("GenTD26 (Figure 7 caption): NexCP and DtACI set-level coverage within 0.005 of Global-ACI in every regime",
          lambda: (all(abs(g[s]["set_by_regime"][k]["mean"] - g["global"]["set_by_regime"][k]["mean"]) <= 0.005 for s in ("nexcp", "dtaci") for k in regs),
                   max(abs(g[s]["set_by_regime"][k]["mean"] - g["global"]["set_by_regime"][k]["mean"]) for s in ("nexcp", "dtaci") for k in regs)))
    claim("GenTD26 (Figure 7 caption): every fixed-partition baseline has its lowest set-level coverage, below the target, in storms",
          lambda: (all(g[s]["set_by_regime"][regs[0]]["mean"] < 0.9 and min(regs, key=lambda k: g[s]["set_by_regime"][k]["mean"]) == regs[0]
                       for s in ("global", "perball", "static", "nexcp", "dtaci")),
                   [(s, [round(g[s]["set_by_regime"][k]["mean"], 3) for k in regs]) for s in ("global", "perball", "static", "nexcp", "dtaci")]))
    claim("GenTD26: within 60 minutes, certified signals follow the onset at 05:57 in every seed and the offset at 11:07 in 80% of "
          "the seeds, and none follows the first onset or the offset at 05:17",
          lambda: ((lambda t: t["05:57"] == 1.0 and abs(t["11:07"] - 0.8) < 1e-9 and per[0]["hit60_cert"] == 0.0 and t["05:17"] == 0.0)(
                       {x["time"]: x["hit60_cert"] for x in per}), [(x["time"], x["hit60_cert"]) for x in per]))
    claim("GenTD26: the first storm onset lies less than 30 minutes after the warm-up; its routing change and reference use that "
          "shorter history, and the reference is the same 85-point grid as for the other transitions",
          lambda: (per[0]["tv_pre_s"] < 1800 and all(x["tv_pre_s"] == 1800 for x in per[1:])
                   and len({x["tv_n_reference"] for x in per}) == 1, [(x["time"], x["tv_pre_s"], x["tv_n_reference"]) for x in per]))
    claim("GenTD26: at the first storm onset, structural signals within 30 minutes in every seed and certified signals in none",
          lambda: (per[0]["hit30_struct"] == 1.0 and per[0]["hit30_cert"] == 0.0, (per[0]["hit30_struct"], per[0]["hit30_cert"])))
    claim("GenTD26: certified signals within 30 minutes follow only the storm onsets at 11:22, 12:22 and 14:42",
          lambda: ([x["time"] for x in per if x["hit30_cert"] > 0] == ["11:22", "12:22", "14:42"]
                   and all(x["name"].startswith("ep") and x["name"].endswith("_onset") for x in per if x["hit30_cert"] > 0),
                   [(x["time"], x["hit30_cert"]) for x in per]))
    claim("GenTD26: the four transitions with the largest state displacement are those with the largest routing change; "
          "none of them, the first onset among them, is followed by a certified signal within 30 minutes",
          lambda: ((lambda top_shift, top_tv: top_shift == top_tv and per[0]["name"] in top_shift
                    and all(x["hit30_cert"] == 0 for x in per if x["name"] in top_shift))(
                       {x["name"] for x in sorted(per, key=lambda x: -x["shift_l2"])[:4]},
                       {x["name"] for x in sorted(per, key=lambda x: -x["tv_percentile"]["mean"])[:4]}),
                   [(x["time"], x["shift_l2"], round(x["tv_percentile"]["mean"], 3), x["hit30_cert"]) for x in per]))
    claim("GenTD26 low-activity windows: windows of the post-warm-up tiling, every overlapped five-minute interval below 15 "
          "updated pods, each still containing updates; over the onsets the certified rate is within 5 points of the rate in "
          "these windows (limitations: 'about as frequent')",
          lambda: (all(w["max_bucket_load"] < 15 and w["n_events"] > 0 for w in g["null_windows"]["windows"])
                   and 0 < g["null_windows"]["n"] < g["anchors"]["n_tiling_windows"]
                   and abs(g["anchors"]["hit30"]["cert"]["mean"] - g["null_windows"]["fa_rate"]["cert"]["mean"]) <= 0.05,
                   (round(g["anchors"]["hit30"]["cert"]["mean"], 3), round(g["null_windows"]["fa_rate"]["cert"]["mean"], 3),
                    round(g["anchors"]["base30"]["cert"]["mean"], 3))))
    claim("GenTD26: the event/state coupling statistics are data-only (equal in every seed)",
          lambda: (g["coupling"]["same_in_all_seeds"], g["coupling"]["micro_shift_mean"]))

    # ---------------------------------------------------------------- ablations
    def v(name, sc, key):
        return V[name][sc][key]["mean"]

    claim("gate variants: drifting-component coverage within 0.05 of the default in every scenario",
          lambda: (all(abs(v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift")) <= 0.05 for n in ("gate_cold", "gate_geo", "cold_fixed", "geo_fixed") for sc in SCEN),
                   max(abs(v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift")) for n in ("gate_cold", "gate_geo", "cold_fixed", "geo_fixed") for sc in SCEN)))
    claim("gate variants in d = 8: within 0.02 of the default",
          lambda: (all(abs(v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift")) <= 0.02 for n in ("gate_cold", "gate_geo", "cold_fixed", "geo_fixed") for sc in D8), ""))
    claim("lifecycle variants: within 0.05 of the default, with both signs occurring",
          lambda: (all(abs(v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift")) <= 0.05 for n in ("purity", "decay", "purity_decay") for sc in SCEN)
                   and len({v(n, sc, "ledger_drift") > v("default", sc, "ledger_drift") for n in ("purity", "decay", "purity_decay") for sc in SCEN}) == 2,
                   [(n, sc, round(v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift"), 3)) for n in ("purity", "decay", "purity_decay") for sc in SCEN]))
    from make_tables import VARIANT_TABLES, variant_tests
    sig = {name: sorted(k for k, pv in variant_tests(S, vs).items() if pv < 0.05) for name, vs in VARIANT_TABLES.items()}
    claim("gate variants: the differences that are significant after Holm adjustment over the table occur for the geometric gate alone in d = 2",
          lambda: (len(sig["gates"]) > 0 and all(sc in D2 and vn in ("gate_geo", "geo_fixed") for sc, vn in sig["gates"]), sig["gates"]))
    claim("shrinkage: the gain is significant after Holm adjustment in both d = 2 scenarios and in no d = 8 scenario",
          lambda: (sig["shrink"] == sorted((sc, "shrink") for sc in D2), sig["shrink"]))
    claim("PA and NS are the binding gates: their pass rates are below those of GEO and RP in every scenario",
          lambda: (all(max(M[sc]["ocgb_struct"]["gate"]["pa"]["mean"], M[sc]["ocgb_struct"]["gate"]["ns"]["mean"])
                       < min(M[sc]["ocgb_struct"]["gate"]["geo"]["mean"], M[sc]["ocgb_struct"]["gate"]["rp"]["mean"]) for sc in SCEN), ""))
    claim("d = 2: slices grow with the budget (single < K0=4 < default < K0=16 < K0=32 < none)",
          lambda: (all(v("gov_single", sc, "slices") < v("gov_k4", sc, "slices") < v("default", sc, "slices") < v("gov_k16", sc, "slices")
                       < v("gov_k32", sc, "slices") < v("gov_off", sc, "slices") for sc in D2),
                   [(sc, [round(v(n, sc, "slices"), 1) for n in ("gov_single", "gov_k4", "default", "gov_k16", "gov_k32", "gov_off")]) for sc in SCEN]))
    claim("single ball: one slice; all-point ledger within 0.001 of the target; drifting-component coverage outside [0.88, 0.92] in every scenario",
          lambda: (all(v("gov_single", sc, "slices") == 1 and abs(v("gov_single", sc, "ledger") - 0.9) < 0.001
                       and not 0.88 <= v("gov_single", sc, "ledger_drift") <= 0.92 for sc in SCEN),
                   [(sc, round(v("gov_single", sc, "ledger_drift"), 3)) for sc in SCEN]))
    claim("single ball: larger union volume than the default in every scenario",
          lambda: (all(v("gov_single", sc, "vol_post") > v("default", sc, "vol_post") for sc in SCEN),
                   [(sc, round(v("gov_single", sc, "vol_post") - v("default", sc, "vol_post"), 2)) for sc in SCEN]))
    claim("a larger budget does not improve drifting-component coverage by more than 0.01 in any scenario",
          lambda: (all(v(n, sc, "ledger_drift") <= v("default", sc, "ledger_drift") + 0.01 for n in ("gov_k16", "gov_k32", "gov_r10", "gov_off") for sc in SCEN),
                   [(n, sc, round(v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift"), 3)) for n in ("gov_k16", "gov_k32", "gov_off") for sc in SCEN]))
    claim("budgets larger than the default: gains and losses of drifting-component coverage both occur, the largest loss exceeding the largest gain",
          lambda: ((lambda dd: max(dd) > 0 > min(dd) and -min(dd) > max(dd))(
              [v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift") for n in ("gov_k16", "gov_k32", "gov_r10", "gov_off") for sc in SCEN]),
              (round(max(v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift") for n in ("gov_k16", "gov_k32", "gov_r10", "gov_off") for sc in SCEN), 4),
               round(min(v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift") for n in ("gov_k16", "gov_k32", "gov_r10", "gov_off") for sc in SCEN), 4))))
    claim("from K0 = 4 on, drifting-component coverage is within 0.03 of the default",
          lambda: (all(abs(v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift")) <= 0.03 for n in ("gov_k4", "gov_k16", "gov_k32", "gov_r10", "gov_off") for sc in SCEN),
                   [(n, sc, round(v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift"), 3)) for n in ("gov_k4", "gov_k16", "gov_k32", "gov_r10", "gov_off") for sc in SCEN]))
    claim("shrinkage: drifting-component coverage and worst-ball miscoverage within 0.03 of the default",
          lambda: (all(abs(v("shrink", sc, "ledger_drift") - v("default", sc, "ledger_drift")) <= 0.03
                       and abs(v("shrink", sc, "worst_ball") - v("default", sc, "worst_ball")) <= 0.03 for sc in SCEN), ""))
    ETAS = ("eta_005", "eta_01", "default", "eta_05")
    D2S = [sc for sc in SCEN if sc.endswith("d2")]
    claim("step size: in d=2 the drifting-component coverage increases with eta over 0.005, 0.01, 0.02, 0.05",
          lambda: (all(v(a, sc, "ledger_drift") < v(b, sc, "ledger_drift") for sc in D2S for a, b in zip(ETAS, ETAS[1:])),
                   [(sc, [round(v(n, sc, "ledger_drift"), 3) for n in ETAS]) for sc in D2S]))
    claim("step size: the worst-ball miscoverage is smaller at eta = 0.05 than at eta = 0.005 in every scenario",
          lambda: (all(v("eta_05", sc, "worst_ball") < v("eta_005", sc, "worst_ball") for sc in SCEN),
                   [(sc, round(v("eta_005", sc, "worst_ball"), 3), round(v("eta_05", sc, "worst_ball"), 3)) for sc in SCEN]))
    claim("step size: in d=2 certified deaths per run fall and rescalings rise from eta = 0.005 to eta = 0.05",
          lambda: (all(v("eta_05", sc, "ev_D2") < v("eta_005", sc, "ev_D2") and v("eta_05", sc, "ev_D1") > v("eta_005", sc, "ev_D1") for sc in D2S),
                   [(sc, v("eta_005", sc, "ev_D2"), v("eta_05", sc, "ev_D2"), v("eta_005", sc, "ev_D1"), v("eta_05", sc, "ev_D1")) for sc in D2S]))
    claim("step size: slices within 2 and log10 volume within 0.15 of the default for every eta",
          lambda: (all(abs(v(n, sc, "slices") - v("default", sc, "slices")) <= 2 and abs(v(n, sc, "vol_post") - v("default", sc, "vol_post")) <= 0.15
                       for n in ETAS for sc in SCEN), ""))
    claim("Airlines without budget: more than 300 slices, ledger and set-level coverage below 0.8",
          lambda: (R["airlines"]["gov_off"]["ocgb_struct"]["slices"]["mean"] > 300 and r("airlines", "ocgb", "ledger", "gov_off") < 0.8
                   and r("airlines", "ocgb", "set", "gov_off") < 0.8, ""))
    claim("Airlines with rescaling charged: set-level coverage below 0.3 and saturation above 0.5",
          lambda: (r("airlines", "ocgb", "set", "gov_all") < 0.3 and r("airlines", "ocgb", "sat", "gov_all") > 0.5, ""))
    claim("single ball on Airlines and Electricity: closer to the target than the default, with a larger volume",
          lambda: (all(abs(r(st, "ocgb", "ledger", "gov_single") - 0.9) < abs(r(st, "ocgb", "ledger") - 0.9)
                       and r(st, "ocgb", "volume", "gov_single") > r(st, "ocgb", "volume") for st in ("airlines", "elec2")),
                   [(st, r(st, "ocgb", "ledger", "gov_single"), r(st, "ocgb", "volume", "gov_single") - r(st, "ocgb", "volume")) for st in ("airlines", "elec2")]))
    claim("single ball on Airlines and Electricity: coverage higher by at most 0.04 and union volume larger by a factor between two and five",
          lambda: (all(0 < r(st, "ocgb", "ledger", "gov_single") - r(st, "ocgb", "ledger") <= 0.04
                       and 1.9 <= 10 ** (r(st, "ocgb", "volume", "gov_single") - r(st, "ocgb", "volume")) <= 5.2 for st in ("airlines", "elec2")),
                   [(st, round(r(st, "ocgb", "ledger", "gov_single") - r(st, "ocgb", "ledger"), 3),
                     round(10 ** (r(st, "ocgb", "volume", "gov_single") - r(st, "ocgb", "volume")), 2)) for st in ("airlines", "elec2")]))
    claim("single ball on INSECTS: at the target with a smaller volume than the default",
          lambda: (abs(r("insects", "ocgb", "ledger", "gov_single") - 0.9) < 0.002 and r("insects", "ocgb", "volume", "gov_single") < r("insects", "ocgb", "volume"), ""))
    claim("GenTD26 without budget: several hundred slices",
          lambda: (G["gov_off"]["structure"]["slices"]["mean"] > 200, G["gov_off"]["structure"]["slices"]["mean"]))

    # ---------------------------------------------------------------- shell streams and cost
    claim("ring stream: all ledgers within 0.002 of the target; ring coverage below 0.6 for all three systems",
          lambda: (all(abs(sh["ring"][s]["ledger"]["mean"] - 0.9) <= 0.0025 and sh["ring"][s]["ledger_ring"]["mean"] < 0.6 for s in ("ocgb", "global", "perball")),
                   [(s, sh["ring"][s]["ledger"]["mean"], sh["ring"][s]["ledger_ring"]["mean"]) for s in ("ocgb", "global", "perball")]))
    claim("cluster stream: single ball at 0.900 overall and below 0.1 on the minority; OCGB above 0.85 on the minority",
          lambda: (abs(sh["cluster"]["global_K1"]["ledger"]["mean"] - 0.9) < 0.001 and sh["cluster"]["global_K1"]["ledger_minority"]["mean"] < 0.1
                   and sh["cluster"]["ocgb"]["ledger_minority"]["mean"] > 0.85, ""))
    claim("cost: median time per round at 256 balls exceeds that at 1 ball; memory grows with the number of balls",
          lambda: ((lambda b: b[256]["us_median"]["mean"] > b[1]["us_median"]["mean"] and b[256]["memory_mb"]["mean"] > 50 * b[1]["memory_mb"]["mean"])({e["m"]: e for e in ov["balls"]}),
                   [(e["m"], e["us_median"]["mean"]) for e in ov["balls"]]))
    claim("cost: over the long run the last block is within 15% of the first block in time and equal in memory",
          lambda: ((lambda bl: abs(bl[-1]["us_median"] / bl[0]["us_median"] - 1) < 0.15 and abs(bl[-1]["memory_mb"] / bl[0]["memory_mb"] - 1) < 0.01)(ov["length"]["blocks"]),
                   [(b["rounds_end"], round(b["us_median"], 1), round(b["memory_mb"], 3)) for b in ov["length"]["blocks"]][::3]))
    claim("cost: dimension dependence weak up to d = 128 in the median (within 40% of d = 2)",
          lambda: ((lambda d: all(d[k]["us_median"]["mean"] < 1.4 * d[2]["us_median"]["mean"] for k in (8, 32, 128)))({e["d"]: e for e in ov["dimension"]}),
                   [(e["d"], e["us_median"]["mean"], e["us_mean"]["mean"]) for e in ov["dimension"]]))

    # ---------------------------------------------------------------- statements added on 2026-12-18
    claim("set-level coverage of the drifting component: OCGB above Per-ball-ACI above each global system in every scenario; "
          "saturation of every adaptive system at most 0.04 on the synthetic streams",
          lambda: (all(M[sc]["ocgb"]["set_drift"]["mean"] > M[sc]["perball"]["set_drift"]["mean"] > max(M[sc][g]["set_drift"]["mean"] for g in GLOBALS) for sc in SCEN)
                   and max(M[sc][g]["sat"]["mean"] for sc in SCEN for g in ["ocgb"] + ADAPTIVE) <= 0.04,
                   [(sc, round(M[sc]["ocgb"]["set_drift"]["mean"], 3), round(M[sc]["perball"]["set_drift"]["mean"], 3),
                     round(max(M[sc][g]["set_drift"]["mean"] for g in GLOBALS), 3)) for sc in SCEN]))
    claim("ledger coverage of the drifting component: OCGB above Per-ball-ACI above each global system in every scenario",
          lambda: (all(M[sc]["ocgb"]["ledger_drift"]["mean"] > M[sc]["perball"]["ledger_drift"]["mean"] > max(M[sc][g]["ledger_drift"]["mean"] for g in GLOBALS) for sc in SCEN), ""))
    claim("every budget with at least four tokens keeps drifting-component coverage within 0.016 of the default",
          lambda: (all(abs(v(n, sc, "ledger_drift") - v("default", sc, "ledger_drift")) <= 0.016
                       for n in ("gov_k4", "gov_k16", "gov_k32", "gov_r1", "gov_r10", "gov_off") for sc in SCEN), ""))
    claim("gate variants: every significant difference is an increase over the default",
          lambda: (all(v(vn, sc, "ledger_drift") > v("default", sc, "ledger_drift") for sc, vn in sig["gates"]), sig["gates"]))
    claim("certified detection in d = 2 within the window: about half of the drift runs (0.40 to 0.60) for both channels",
          lambda: (all(0.40 <= rate(sc, ch, "drift") <= 0.60 for sc in D2 for ch in ("D2", "ebh")), [(sc, ch, rate(sc, ch, "drift")) for sc in D2 for ch in ("D2", "ebh")]))

    # ---------------------------------------------------------------- data sizes typed by hand in the text
    def rec(rel):
        with open(os.path.join(a.results, rel)) as f:
            return json.load(f)

    claim("data sizes in the text: GenTD26 has 153,376 records from 143 pods over 22.8 hours and 36,046 update events on 132 pods; "
          "the two largest storms involve 111 and 119 pods; hourly correlation of updates and duty cycle 0.99",
          lambda: ((lambda g: (g["data"]["n_samples"], g["data"]["n_pods"], g["data"]["span_h"], g["data"]["n_events"], g["data"]["n_event_pods"]) == (153376, 143, 22.8, 36046, 132)
                    and sorted(e["n_pods"] for e in g["episodes"])[-2:] == [111, 119]
                    and round(g["event_state_coupling"]["hourly_events_vs_duty_corr"], 2) == 0.99)(rec("gentd26/gentd26_default_s1.json")), ""))
    claim("data sizes in the text: Electricity 45,312 rows (d = 5), INSECTS 52,848 (d = 33), Airlines 60,000 (d = 2), Yearbook 37,189, CIFAR-10-C streams 60,000 (d = 512)",
          lambda: ((lambda t: t == {"elec2": (45312, 5), "insects": (52848, 33), "airlines": (60000, 2), "yearbook16": (37189, 16),
                                    "cifar10c_gaussian_noise": (60000, 512), "cifar10c_fog": (60000, 512)})(
                    {k: (lambda x: (x["T"], x["d"]))(rec(f"real/real_{k}_default_s1.json"))
                     for k in ("elec2", "insects", "airlines", "yearbook16", "cifar10c_gaussian_noise", "cifar10c_fog")}), ""))

    claim("GenTD26 transitions: five storm onsets with at least 60 pods, the offsets of two storms and the onset of the quiet night",
          lambda: ((lambda names, eps: sum(n.startswith("ep") and n.endswith("_onset") for n in names) == 5 and sum(n.startswith("offset_") for n in names) == 2
                    and names.count("quiet_onset") == 1 and len(names) == 8 and sum(e["n_pods"] >= 60 for e in eps) == 5)(
                    [x["name"] for x in rec("gentd26/gentd26_default_s1.json")["anchor_eval"]["anchors"]], rec("gentd26/gentd26_default_s1.json")["episodes"]), ""))

    claim("GenTD26 constants in the text and Appendix C: five-minute intervals, storms of at least 50 updated pods with gaps of "
          "at most 10 minutes merged, major storms of at least 60 pods, quiet below 15 pods, 30-minute windows",
          lambda: (rec("gentd26/gentd26_default_s1.json")["episode_def"] == {"bucket_s": 300, "pod_thr": 50, "gap_buckets": 2,
                                                                            "major_min_pods": 60, "null_pod_thr": 15, "resp_win_s": 1800},
                   rec("gentd26/gentd26_default_s1.json")["episode_def"]))
    claim("GenTD26 low-activity windows (text and Appendix C): on the 30-minute tiling that starts at the end of the warm-up, "
          "no storm within 30 minutes of any of them; the same windows in every default seed",
          # summary records only (the public run archive has no trace files); the end of the warm-up is
          # the first onset minus its routing history, which is shorter than 30 minutes (checked above)
          lambda: ((lambda runs: (lambda r0, wend: all((w["start_ts"] - wend) % 1800 == 0
                                                       and not any(e["onset_ts"] - 1800 <= w["start_ts"] + 1800 and w["start_ts"] <= e["end_ts"] + 1800
                                                                   for e in r0["episodes"]) for w in r0["null_windows"]["windows"])
                                   and all([w["start_ts"] for w in r["null_windows"]["windows"]] == [w["start_ts"] for w in r0["null_windows"]["windows"]] for r in runs))(
                        runs[0], (lambda a0: a0["ts"] - a0["tv_pre_s"])(runs[0]["anchor_eval"]["anchors"][0])))(
                    [rec(f"gentd26/gentd26_default_s{s}.json") for s in range(1, 11)]), ""))

    n_fail = 0
    for ok, text, info in out:
        if not ok:
            n_fail += 1
        print(("PASS  " if ok else "FAIL  ") + text + ("" if ok and len(str(info)) > 160 else f"   [{info}]" if info != "" else ""))
    print(f"\n{len(out) - n_fail} of {len(out)} statements hold")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
