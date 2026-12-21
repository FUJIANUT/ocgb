"""LaTeX table bodies generated from <results>/summary.json.

Every table of the paper is produced here, so that each reported number can be traced to
the result files. Output: ../manuscript/tables/*.tex (tabular environments only; captions
and labels live in the manuscript).

Usage: python make_tables.py --results ../results
"""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "manuscript", "tables")
SYS = ["ocgb", "global", "perball", "static", "nexcp", "dtaci"]
LAB = {"ocgb": r"\OCGB{}", "global": "Global-ACI", "perball": "Per-ball-ACI", "static": "Split-conf",
       "nexcp": "NexCP", "dtaci": "DtACI"}
SCEN = ["mean_d2", "mean_d8", "var_d2", "var_d8"]
SCEN_LAB = {"mean_d2": "mean shift, $d{=}2$", "mean_d8": "mean shift, $d{=}8$",
            "var_d2": "variance, $d{=}2$", "var_d8": "variance, $d{=}8$"}
# variants listed in each ablation table (rows other than the default are tested against it)
VARIANT_TABLES = {"gates": ["default", "gate_cold", "gate_geo", "cold_fixed", "geo_fixed"],
                  "lifecycle": ["default", "purity", "decay", "purity_decay"],
                  "shrink": ["default", "shrink"],
                  "sens": ["eta_005", "eta_01", "default", "eta_05"]}
STREAMS = [("elec2", "Electricity"), ("insects", "INSECTS"), ("airlines", "Airlines"),
           ("yearbook16", "Yearbook-16"), ("yearbook32", "Yearbook-32"), ("yearbook64", "Yearbook-64"),
           ("cifar10c_gaussian_noise", "CIFAR-10-C noise"), ("cifar10c_fog", "CIFAR-10-C fog")]


def pm(e, nd=3, pct=False):
    """mean ± half-width as a math string."""
    if e is None or e.get("mean") is None:
        return "--"
    return f"${e['mean']:.{nd}f}\\pm{e['ci']:.{nd}f}$"


def num(e, nd=3):
    if e is None or e.get("mean") is None:
        return "--"
    return f"${e['mean']:.{nd}f}$"


def star(p):
    """Significance marker from a Holm-adjusted p-value."""
    if p is None:
        return ""
    return r"^{\ast\ast}" if p < 0.01 else (r"^{\ast}" if p < 0.05 else "")


def write(name, lines):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", name)


def tab_main(S):
    """Drifting-component ledger coverage and union volume, six systems, four scenarios."""
    main, tests = S["synth"]["main"]["drift"], S["synth"]["tests"]
    L = [r"\begin{tabular}{l" + "c" * len(SYS) + "}", r"\toprule",
         "Scenario & " + " & ".join(LAB[s] for s in SYS) + r" \\", r"\midrule",
         r"\multicolumn{%d}{l}{\emph{Ledger coverage on the drifting component (target $0.90$)}} \\" % (len(SYS) + 1)]
    for sc in SCEN:
        if sc not in main:
            continue
        cells = []
        for s in SYS:
            e = main[sc][s]["ledger_drift"]
            mark = "" if s == "ocgb" else star(tests["ledger_drift"].get(f"{sc}|{s}", {}).get("p_holm"))
            cells.append(f"${e['mean']:.3f}\\pm{e['ci']:.3f}{mark}$")
        L.append(f"{SCEN_LAB[sc]} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", r"\multicolumn{%d}{l}{\emph{Ledger coverage, all points}} \\" % (len(SYS) + 1)]
    for sc in SCEN:
        if sc not in main:
            continue
        cells = []
        for s in SYS:
            e = main[sc][s]["ledger"]
            mark = "" if s == "ocgb" else star(tests["ledger"].get(f"{sc}|{s}", {}).get("p_holm"))
            cells.append(f"${e['mean']:.3f}\\pm{e['ci']:.3f}{mark}$")
        L.append(f"{SCEN_LAB[sc]} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", r"\multicolumn{%d}{l}{\emph{$\log_{10}$ union volume after the onset}} \\" % (len(SYS) + 1)]
    for sc in SCEN:
        if sc not in main:
            continue
        cells = []
        for s in SYS:
            e = main[sc][s]["vol_post"]
            mark = "" if s == "ocgb" else star(tests["vol_post"].get(f"{sc}|{s}", {}).get("p_holm"))
            cells.append(f"${e['mean']:.2f}\\pm{e['ci']:.2f}{mark}$")
        L.append(f"{SCEN_LAB[sc]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_main.tex", L)


def tab_struct(S):
    """OCGB structure on the synthetic streams: balls, slices, events, gates, ledger terms."""
    main = S["synth"]["main"]["drift"]
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         "Quantity & " + " & ".join(SCEN_LAB[s] for s in SCEN) + r" \\", r"\midrule"]
    rows = [("alive balls after the onset", lambda o: pm(o["n_alive_mean_post"], 1)),
            ("slices (balls created)", lambda o: pm(o["slices"], 1)),
            ("splits", lambda o: pm(o["events"]["split"], 1)),
            ("births", lambda o: pm(o["events"]["birth"], 1)),
            ("D1 rescalings", lambda o: pm(o["events"]["D1"], 1)),
            ("D2 deaths", lambda o: pm(o["events"]["D2"], 1)),
            ("merges", lambda o: pm(o["events"]["merge"], 1)),
            ("events refused by the budget", lambda o: pm(o["gate"]["blocked"], 0)),
            (r"bound of \Cref{thm:ledger}(d) with this count", lambda o: pm(o["budget_bound"], 3)),
            ("stitched ledger deviation", lambda o: pm(o["stitched_deviation"], 4)),
            ("worst ball, ledger miscoverage", lambda o: pm(o["worst_ball_miscov"], 3)),
            (r"split children passing GEO", lambda o: pm(o["gate"]["geo"], 2)),
            (r"\quad passing PA", lambda o: pm(o["gate"]["pa"], 2)),
            (r"\quad passing NS", lambda o: pm(o["gate"]["ns"], 2)),
            (r"\quad passing RP", lambda o: pm(o["gate"]["rp"], 2)),
            (r"\quad inheriting (all gates)", lambda o: pm(o["gate"]["all"], 2))]
    for lab, fn in rows:
        L.append(lab + " & " + " & ".join(fn(main[s]["ocgb_struct"]) if s in main else "--" for s in SCEN) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_struct.tex", L)


def tab_detect(S, H="H8000"):
    det = S["synth"]["detect"]
    chans = [("birth", "births (structural)"), ("split", "splits (structural)"), ("D2", "certified death (D2)"),
             ("ebh", "drift map (e-BH)"), ("adwin", "ADWIN, global"), ("adwin_cell", "ADWIN, per cell"),
             ("kswin", "KSWIN, global")]
    L = [r"\begin{tabular}{l" + "cccc" * 1 + "cccc}", r"\toprule",
         r" & \multicolumn{4}{c}{detected within $8{,}000$ rounds (drift\,/\,control)} & \multicolumn{4}{c}{median delay in rounds (drift runs)} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         "Channel & " + " & ".join(["m2", "m8", "v2", "v8"] * 2) + r" \\", r"\midrule"]
    for ch, lab in chans:
        a, b = [], []
        for sc in SCEN:
            d = det.get(sc, {}).get(ch, {})
            dr, ct = d.get("drift"), d.get("ctrl")
            a.append("--" if not dr else f"${dr[H]['rate']:.2f}/{ct[H]['rate']:.2f}$" if ct else f"${dr[H]['rate']:.2f}$")
            md = None if not dr else dr[H]["median_delay"]
            b.append("--" if md is None else f"${md:,.0f}$".replace(",", "{,}"))
        L.append(lab + " & " + " & ".join(a) + " & " + " & ".join(b) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_detect.tex", L)
    # localisation precision and e-value ranking
    L = [r"\begin{tabular}{lcccc}", r"\toprule", "Quantity & " + " & ".join(SCEN_LAB[s] for s in SCEN) + r" \\", r"\midrule",
         r"\multicolumn{5}{l}{\emph{Fraction of signals located in the drifting region}} \\"]
    for ch, lab in (("birth", "births"), ("split", "splits"), ("D2", "certified death"), ("ebh", "drift map"), ("adwin_cell", "ADWIN, per cell")):
        L.append(f"\\quad {lab} & " + " & ".join(
            "--" if det.get(sc, {}).get(ch, {}).get("drift", {}).get(H, {}).get("precision") is None
            else f"${det[sc][ch]['drift'][H]['precision']:.2f}$" for sc in SCEN) + r" \\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{5}{l}{\emph{E-values $6{,}000$ rounds after the onset}} \\")
    for k, lab in (("auc_certified", r"\quad ranking AUC, drift runs"),):
        L.append(lab + " & " + " & ".join(pm(det[sc]["auc"]["drift"][k], 2) if sc in det else "--" for sc in SCEN) + r" \\")
        L.append(r"\quad ranking AUC, control runs & " + " & ".join(
            pm(det[sc]["auc"]["ctrl"][k], 2) if sc in det and "ctrl" in det[sc]["auc"] else "--" for sc in SCEN) + r" \\")
    L.append(r"\quad largest $E_i$, median (drift\,/\,control) & " + " & ".join(
        "--" if sc not in det else f"${det[sc]['max_evalue']['drift']['median']:,.0f}/{det[sc]['max_evalue'].get('ctrl', {}).get('median', float('nan')):.2f}$".replace(",", "{,}")
        for sc in SCEN) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_localize.tex", L)


def tab_threeway(S):
    main = S["synth"]["main"]["drift"]
    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         "Scenario & Quantity & " + " & ".join(LAB[s] for s in SYS) + r" \\", r"\midrule"]
    for sc in SCEN:
        if sc not in main:
            continue
        rows = [("abstain, all points", lambda e: num(e["act_all"][2])),
                ("accept, all points", lambda e: num(e["act_all"][0])),
                ("abstain, drifting comp.", lambda e: num(e["act_drift"][2])),
                ("accept, drifting comp.", lambda e: num(e["act_drift"][0])),
                ("abstain, near-OOD probes", lambda e: num(e["probe_post"][2])),
                ("accept, near-OOD probes", lambda e: num(e["probe_post"][0]))]
        for k, (lab, fn) in enumerate(rows):
            L.append((SCEN_LAB[sc] if k == 0 else "") + f" & {lab} & " + " & ".join(fn(main[sc][s]) for s in SYS) + r" \\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write("tab_threeway.tex", L)


def variant_tests(S, variants):
    """Paired tests of each variant against the default on the ledger coverage of the drifting
    component, Holm-adjusted over all scenarios and variants of one table: {(scenario, variant): p}."""
    from exp_common import holm
    V = S["synth"]["variants"]
    fam = []
    for sc in SCEN:
        for v in variants:
            t = ((V.get(v, {}).get(sc) or {}).get("ledger_drift") or {}).get("vs_default")
            if v != "default" and t and t.get("p") is not None:
                fam.append((sc, v, t["p"]))
    adj = holm([p for _, _, p in fam])
    return {(sc, v): p for (sc, v, _), p in zip(fam, adj)}


def tab_variants(S, name, variants, labels):
    V = S["synth"]["variants"]
    ph = variant_tests(S, variants)
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r"Scenario & Variant & ledger, all & ledger, drifting & $\log_{10}$ vol. & slices & worst ball \\", r"\midrule"]
    for sc in SCEN:
        k = 0
        for v in variants:
            r = V.get(v, {}).get(sc)
            if not r:
                continue
            p = ph.get((sc, v))
            mark = "" if v == "default" or p is None else (r"^{\ast\ast}" if p < 0.01 else (r"^{\ast}" if p < 0.05 else ""))
            ld = r["ledger_drift"]
            L.append((SCEN_LAB[sc] if k == 0 else "") + f" & {labels[v]} & {pm(r['ledger'])} & "
                     f"${ld['mean']:.3f}\\pm{ld['ci']:.3f}{mark}$ & {pm(r['vol_post'], 2)} & {pm(r['slices'], 1)} & {pm(r['worst_ball'])}" + r" \\")
            k += 1
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write(name, L)


def tab_gov_synth(S):
    V = S["synth"]["variants"]
    order = [("gov_single", "single ball ($K_0{=}0$, $\\rho{=}0$)"), ("gov_k4", "$K_0{=}4$"),
             ("default", "default ($K_0{=}8$, $\\rho{=}3.3{\\times}10^{-4}$)"), ("gov_k16", "$K_0{=}16$"),
             ("gov_k32", "$K_0{=}32$"), ("gov_r1", "$\\rho{=}10^{-4}$"), ("gov_r10", "$\\rho{=}10^{-3}$"),
             ("gov_all", "rescaling charged"), ("gov_birth", "births charged only"), ("gov_off", "no budget"),
             ("d1_nogrow", "no scale doubling")]
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r"Scenario & Budget & slices & ledger, all & ledger, drifting & set, drifting & saturation \\", r"\midrule"]
    for sc in SCEN:
        k = 0
        for v, lab in order:
            r = V.get(v, {}).get(sc)
            if not r:
                continue
            L.append((SCEN_LAB[sc] if k == 0 else "") + f" & {lab} & {pm(r['slices'], 1)} & {pm(r['ledger'])} & {pm(r['ledger_drift'])} & {pm(r['set_drift'])} & {num(r['sat'])}" + r" \\")
            k += 1
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write("tab_gov_synth.tex", L)


def tab_real_main(S):
    """Main-text table: OCGB against the two adaptive baselines on a frozen partition."""
    R = S["real"]
    cols = ["ocgb", "global", "perball"]
    L = [r"\begin{tabular}{l" + "cccc" * len(cols) + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{4}{c}{%s}" % LAB[s] for s in cols) + r" \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
         "Stream ($d$) & " + " & ".join(["ledger & set & sat. & vol."] * len(cols)) + r" \\", r"\midrule"]
    rows = [(lab, R.get(st, {}).get("default")) for st, lab in STREAMS]
    g = S.get("gentd26", {}).get("default")
    for lab, r in rows:
        if not r:
            continue
        L.append(f"{lab} (${r['d']}$) & " + " & ".join(
            f"{num(r[s]['ledger'])} & {num(r[s]['set'])} & {num(r[s]['sat'], 2)} & {num(r[s]['volume'], 1)}" for s in cols) + r" \\")
    if g:
        L.append(r"\midrule")
        L.append("GenTD26 ($3$) & " + " & ".join(
            f"{num(g[s]['ledger'])} & {num(g[s]['set'])} & {num(g[s]['sat'], 2)} & {num(g[s]['volume'], 1)}" for s in cols) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_real_main.tex", L)


def tab_real(S):
    R = S["real"]
    cols = SYS
    L = [r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
         "Stream ($d$) & Quantity & " + " & ".join(LAB[s] for s in cols) + r" \\", r"\midrule"]
    for st, lab in STREAMS:
        r = R.get(st, {}).get("default")
        if not r:
            continue
        rows = [("ledger", lambda e: num(e["ledger"])), ("set-level", lambda e: num(e["set"])),
                ("saturation", lambda e: num(e["sat"])), (r"$\log_{10}$ vol.", lambda e: num(e["volume"], 2))]
        for k, (q, fn) in enumerate(rows):
            L.append((f"{lab} (${r['d']}$)" if k == 0 else "") + f" & {q} & " + " & ".join(fn(r[s]) for s in cols) + r" \\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write("tab_real.tex", L)
    # structure of OCGB on the real streams and the effect of the budget
    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r"Stream & Budget & slices & alive (mean) & ledger & set-level & saturation & $\log_{10}$ vol. \\", r"\midrule"]
    for st, lab in STREAMS[:3]:
        k = 0
        for v, vl in (("gov_single", "single ball"), ("default", "default"), ("gov_all", "rescaling charged"),
                      ("gov_off", "no budget")):
            r = R.get(st, {}).get(v)
            if not r:
                continue
            e, o = r["ocgb"], r["ocgb_struct"]
            L.append((lab if k == 0 else "") + f" & {vl} & {num(o['slices'], 0)} & {num(o['n_alive_mean'], 1)} & {num(e['ledger'])} & {num(e['set'])} & {num(e['sat'])} & {num(e['volume'], 2)}" + r" \\")
            k += 1
        L.append(r"\addlinespace")
    g = S.get("gentd26", {})
    k = 0
    for v, vl in (("gov_single", "single ball"), ("default", "default"), ("gov_all", "rescaling charged"), ("gov_off", "no budget")):
        r = g.get(v)
        if not r:
            continue
        e, o = r["ocgb"], r["structure"]
        L.append(("GenTD26" if k == 0 else "") + f" & {vl} & {num(o['slices'], 0)} & {num(o['alive_final'], 1)}$^{{\\dagger}}$ & {num(e['ledger'])} & {num(e['set'])} & {num(e['sat'])} & {num(e['volume'], 2)}" + r" \\")
        k += 1
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_gov_real.tex", L)
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r"Stream & slices & alive (mean\,/\,max) & births & splits & rescalings & D2 deaths \\", r"\midrule"]
    for st, lab in STREAMS:
        r = R.get(st, {}).get("default")
        if not r:
            continue
        o = r["ocgb_struct"]
        ev = o["events"]
        L.append(f"{lab} & {num(o['slices'], 1)} & {num(o['n_alive_mean'], 1)}\\,/\\,{num(o['n_alive_max'], 0)} & {num(ev['birth'], 1)} & {num(ev['split'], 1)} & {num(ev['D1'], 1)} & {num(ev['D2'], 1)}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_real_struct.tex", L)


def tab_gentd26(S):
    g = S.get("gentd26", {}).get("default")
    if not g:
        return
    regs = ["storm(>=50 pods/5min)", "mid", "quiet(<15)"]
    cols = SYS
    L = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
         "Quantity & " + " & ".join(LAB[s] for s in cols) + r" \\", r"\midrule"]
    rows = [("ledger coverage", lambda e: pm(e["ledger"])), ("set-level coverage", lambda e: pm(e["set"])),
            ("saturation frequency", lambda e: pm(e["sat"])),
            (r"set-level, storm", lambda e: num(e["set_by_regime"][regs[0]])),
            (r"set-level, intermediate", lambda e: num(e["set_by_regime"][regs[1]])),
            (r"set-level, quiet", lambda e: num(e["set_by_regime"][regs[2]])),
            (r"abstain fraction", lambda e: num(e["actions"][2])),
            (r"$\log_{10}$ union volume", lambda e: pm(e["volume"], 2))]
    for lab, fn in rows:
        L.append(lab + " & " + " & ".join(fn(g[s]) if s in g else "--" for s in cols) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_gentd26.tex", L)
    per = g["anchors"]["per_anchor"]
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r"Transition & Time & $\|\Delta\mu\|_2$ & routing TV pct. & structural & certified & median certified delay (s) \\", r"\midrule"]
    for a in per:
        kind = "quiet onset" if a["name"] == "quiet_onset" else ("onset" if a["name"].endswith("_onset") else "offset")
        md = a["median_delay_cert_s"]
        short = a.get("tv_pre_s") is not None and a["tv_pre_s"] < 1800     # shorter routing history
        tv = num(a["tv_percentile"], 2) + (r"$^{\dagger}$" if short else "")
        L.append(f"{kind} & {a['time']} & ${a['shift_l2']:.2f}$ & {tv} & ${a['hit30_struct']:.1f}$ & ${a['hit30_cert']:.1f}$ & " + ("--" if md is None else f"${md:.0f}$") + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_gentd26_anchors.tex", L)


def tab_cost(S):
    o = S.get("overhead", {})
    if not o.get("streams"):
        return
    names = [("synth_mean_d2", "synthetic, $d{=}2$"), ("synth_mean_d8", "synthetic, $d{=}8$")] + \
            [(k, v) for k, v in STREAMS] + [("gentd26", "GenTD26")]
    L = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r"Stream & $d$ & alive (mean) & mean $\mu$s & median $\mu$s & rounds/s & state (MB) & Global-ACI $\mu$s \\", r"\midrule"]
    for k, lab in names:
        e = o["streams"].get(k)
        if not e:
            continue
        thr = f"${e['throughput']:,.0f}$".replace(",", "{,}")
        L.append(f"{lab} & ${e['d']}$ & ${e['n_alive_mean']:.1f}$ & ${e['us_mean']:.0f}$ & ${e['us_median']:.0f}$ & "
                 f"{thr} & ${e['memory_mb_max']:.2f}$ & ${e['global_us']:.0f}$" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_cost.tex", L)
    if o.get("balls"):
        L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Alive balls $m$ & median $\mu$s/round & mean $\mu$s/round & 99th pct. $\mu$s & rounds/s & state (MB) \\", r"\midrule"]
        for e in o["balls"]:
            thr = f"${e['throughput']['mean']:,.0f}$".replace(",", "{,}")
            L.append(f"${e['m']}$ & {pm(e['us_median'], 1)} & {pm(e['us_mean'], 1)} & {num(e['us_p99'], 0)} & {thr} & {num(e['memory_mb'], 2)}" + r" \\")
        L += [r"\midrule", r"Dimension $d$ ($m{=}8$) & & & & & \\"]
        for e in o["dimension"]:
            thr = f"${e['throughput']['mean']:,.0f}$".replace(",", "{,}")
            L.append(f"${e['d']}$ & {pm(e['us_median'], 1)} & {pm(e['us_mean'], 1)} & {num(e['us_p99'], 0)} & {thr} & {num(e['memory_mb'], 2)}" + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        write("tab_scale.tex", L)


def tab_shell(S):
    sh = S.get("shell", {})
    if not sh:
        return
    L = [r"\begin{tabular}{llccc}", r"\toprule",
         r" & & ledger & \multicolumn{2}{c}{sub-population} \\", r"\cmidrule(lr){4-5}",
         r"Stream & System & all points & ledger & set-level \\", r"\midrule"]
    for name, grp, lab, systems in (("ring", "ring", "ring", ["ocgb", "global", "perball"]),
                                    ("cluster", "minority", "cluster",
                                     ["ocgb", "global_K1", "global", "perball"])):
        r = sh.get(name)
        if not r:
            continue
        for k, s in enumerate(systems):
            if s not in r:
                continue
            sl = {"ocgb": r"\OCGB{}", "global": "Global-ACI", "perball": "Per-ball-ACI",
                  "global_K1": "single adaptive ball"}[s]
            L.append((lab if k == 0 else "") + f" & {sl} & {pm(r[s]['ledger'])} & {pm(r[s]['ledger_' + grp])} & {pm(r[s]['set_' + grp])}" + r" \\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write("tab_shell.tex", L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    a = ap.parse_args()
    with open(os.path.join(a.results, "summary.json")) as f:
        S = json.load(f)
    if S["synth"].get("main"):
        tab_main(S)
        tab_struct(S)
        tab_detect(S)
        tab_threeway(S)
        tab_variants(S, "tab_gates.tex", VARIANT_TABLES["gates"],
                     {"default": "four gates, window cold start", "gate_cold": "never inherit",
                      "gate_geo": "GEO gate only", "cold_fixed": "four gates, fixed cold start",
                      "geo_fixed": "GEO only, fixed cold start"})
        tab_variants(S, "tab_lifecycle.tex", VARIANT_TABLES["lifecycle"],
                     {"default": "calibration-driven", "purity": "compactness split only",
                      "decay": "staleness decay, no D2", "purity_decay": "both replacements"})
        tab_variants(S, "tab_shrink.tex", VARIANT_TABLES["shrink"],
                     {"default": "no shrinkage", "shrink": "radius shrinkage, $n_s{=}300$"})
        tab_gov_synth(S)
        if "eta_005" in S["synth"]["variants"]:
            tab_variants(S, "tab_sens.tex", VARIANT_TABLES["sens"],
                         {"eta_005": "$\\eta{=}0.005$", "eta_01": "$\\eta{=}0.01$",
                          "default": "$\\eta{=}0.02$ (default)", "eta_05": "$\\eta{=}0.05$"})
    if S.get("real", {}).get("n_runs"):
        tab_real(S)
        tab_real_main(S)
    tab_gentd26(S)
    tab_cost(S)
    tab_shell(S)


if __name__ == "__main__":
    main()
