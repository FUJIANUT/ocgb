"""Data figures of the paper, drawn from the per-run result files.

Usage: python make_figures.py --results ../results [--only NAME ...]
Figures are written to ../manuscript/figures as vector PDF (and PNG previews).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "manuscript", "figures")
SCEN = [("mean", 2), ("mean", 8), ("var", 2), ("var", 8)]
SCEN_LABEL = {("mean", 2): "mean shift\n$d=2$", ("mean", 8): "mean shift\n$d=8$",
              ("var", 2): "variance\n$d=2$", ("var", 8): "variance\n$d=8$"}
SCEN_SHORT = {("mean", 2): "mean shift, $d=2$", ("mean", 8): "mean shift, $d=8$",
              ("var", 2): "variance inflation, $d=2$", ("var", 8): "variance inflation, $d=8$"}
SYS = fs.METHOD_ORDER


def load_synth(R):
    by = defaultdict(dict)
    for f in glob.glob(os.path.join(R, "synth", "synth_*.json")):
        with open(f) as fh:
            r = json.load(fh)
        by[(r["kind"], r["d"], r["drift"], r["variant"])][r["seed"]] = r
    return by


def vals(runs, path):
    out = []
    for seed in sorted(runs):
        o = runs[seed]
        try:
            for p in path:
                o = o[p]
        except (KeyError, TypeError):
            continue
        if o is not None:
            out.append(o)
    return out


# ------------------------------------------------------------------ figure: main panel
def fig_main(R):
    """a: ledger coverage on the drifting component; b: union volume relative to OCGB."""
    by = load_synth(R)
    fs.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL_W, 2.2), gridspec_kw={"wspace": 0.33})
    off = np.linspace(-0.34, 0.34, len(SYS))
    inner = ["$d=2$", "$d=8$", "$d=2$", "$d=8$"]
    outer = [(0.5, "mean shift"), (2.5, "variance inflation")]
    ax = axes[0]
    for i, sc in enumerate(SCEN):
        runs = by.get((sc[0], sc[1], True, "default"), {})
        for j, s in enumerate(SYS):
            v = vals(runs, ["coverage", s, "ledger_drift"])
            if v:
                fs.point_ci(ax, i + off[j], v, fs.METHOD_COLOR[s], fs.METHOD_MARKER[s], seed=j)
    ax.set_ylim(0.0, 1.015)
    ax.set_ylabel("ledger coverage,\ndrifting component")
    fs.target_line(ax, 0.9, "0.90")
    ax = axes[1]
    for i, sc in enumerate(SCEN):
        runs = by.get((sc[0], sc[1], True, "default"), {})
        seeds = sorted(runs)
        ref = {k: runs[k]["volume"]["ocgb"]["post"] for k in seeds}
        for j, s in enumerate(SYS):
            if s == "ocgb":
                continue
            v = [runs[k]["volume"][s]["post"] - ref[k] for k in seeds
                 if runs[k]["volume"][s]["post"] is not None and ref[k] is not None]
            if v:
                fs.point_ci(ax, i + off[j], v, fs.METHOD_COLOR[s], fs.METHOD_MARKER[s], seed=j)
    ax.axhline(0.0, color=fs.METHOD_COLOR["ocgb"], lw=0.8)
    ax.set_ylabel("$\\log_{10}$ volume ratio to OCGB")
    ax.text(1.012, 0.0, "OCGB", transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=6, color=fs.INK2, clip_on=False)
    for ax, letter in zip(axes, "ab"):
        fs.two_level_xaxis(ax, inner, outer)
        ax.set_xlim(-0.55, len(SCEN) - 0.45)
        ax.axvline(1.5, color=fs.GRID, lw=0.5, zorder=0)
        fs.hgrid(ax)
        fs.panel_label(ax, letter, dx=-0.17)
    fs.method_legend(fig, SYS, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fs.save(fig, os.path.join(FIG, "fig_drifted_coverage"))


# ------------------------------------------------------------------ figure: dynamics
def fig_dynamics(R, kind="mean", d=2):
    by = load_synth(R)
    runs = by.get((kind, d, True, "default"), {})
    runs = {k: r for k, r in runs.items() if r.get("curves")}
    fs.use_style()
    fig, axes = plt.subplots(1, 3, figsize=(fs.FULL_W, 2.09), gridspec_kw={"wspace": 0.42})
    show = ["static", "perball", "global", "ocgb"]
    styles = {"static": (0,(4,1,1,1)), "perball": (0,(1,1)), "global": (0,(3,1.2)), "ocgb": "-"}
    if not runs:
        return
    any_run = next(iter(runs.values()))
    t = np.asarray(any_run["curves"]["t"]) / 1000.0
    t_star = any_run["t_star"] / 1000.0
    for ax, key, ylab in zip(axes, ("ledger", "ledger_comp0", "volume"),
                             ("rolling ledger coverage,\nall points", "rolling ledger coverage,\ndrifting component",
                              r"$\log_{10}$ union volume")):
        for s in show:
            M = np.array([[np.nan if x is None else x for x in r["curves"][key][s]] for r in runs.values()], float)
            # Show the stated window only once all seeds have a complete window.
            keep = np.isfinite(M).all(axis=0)
            if key == "ledger":
                keep &= (t - t[0]) * 1000 + 1 >= 2000
            times = t[keep]
            M = M[:, keep]
            m = np.mean(M, 0)
            n = np.sum(np.isfinite(M), 0)
            sd = np.nanstd(M, 0, ddof=1) if len(M) > 1 else np.zeros_like(m)
            from scipy import stats
            h = stats.t.ppf(0.975, np.maximum(n - 1, 1)) * sd / np.sqrt(np.maximum(n, 1))
            ax.fill_between(times, m - h, m + h, color=fs.METHOD_COLOR[s], alpha=0.15, linewidth=0)
            ax.plot(times, m, color=fs.METHOD_COLOR[s], ls=styles[s], lw=0.96, label=fs.METHOD_LABEL[s])
        ax.axvline(t_star, color=fs.INK2, lw=0.6, ls=(0, (4, 2)))
        ax.set_xlabel("round ($\\times10^3$)")
        ax.set_ylabel(ylab)
        ax.set_xlim(t[0], t[-1])
        ax.set_xticks([10, 30, 50])                 # the onset is at 30
        fs.hgrid(ax)
    for ax in axes[:2]:
        fs.target_line(ax, 0.9)
    axes[0].set_ylim(0.75, 0.96)
    axes[0].set_yticks([0.80, 0.85, 0.90, 0.95])
    axes[1].set_ylim(0.16, 1.015)

    for ax, letter in zip(axes, "abc"):
        fs.panel_label(ax, letter, dx=-0.22)
    handles = [Line2D([], [], color=fs.METHOD_COLOR[s], ls=styles[s], lw=1.2, label=fs.METHOD_LABEL[s]) for s in reversed(show)]
    fig.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fs.save(fig, os.path.join(FIG, "fig_dynamics"))



# ------------------------------------------------------------------ figures: GenTD26
REGIMES = [("storm(>=50 pods/5min)", "storm"), ("mid", "intermediate"), ("quiet(<15)", "quiet")]


def load_gentd26(R, variant="default"):
    runs = {}
    for f in glob.glob(os.path.join(R, "gentd26", f"gentd26_{variant}_s*.json")):
        if f.endswith("_traces.json"):
            continue
        with open(f) as fh:
            r = json.load(fh)
        runs[r["config"]["seed"]] = r
    return runs


def fig_gentd26_regime(R):
    """Ledger and set-level coverage by operating regime on the serving-cluster stream."""
    runs = load_gentd26(R)
    if not runs:
        return
    fs.use_style()
    show = ["ocgb", "global", "perball", "static"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL_W, 2.12), gridspec_kw={"wspace": 0.38})
    off = np.linspace(-0.27, 0.27, len(show))
    for ax, key, ylab in zip(axes, ("ledger_coverage_by_regime", "set_coverage_by_regime"),
                             ("ledger coverage", "set-level coverage")):
        for i, (rk, _) in enumerate(REGIMES):
            for j, s in enumerate(show):
                v = [r["systems"][s][key][rk] for r in runs.values() if s in r["systems"]]
                if v:
                    fs.point_ci(ax, i + off[j], v, fs.METHOD_COLOR[s], fs.METHOD_MARKER[s], seed=j)
        ax.set_xticks(range(len(REGIMES)))
        ax.set_xticklabels([lab for _, lab in REGIMES])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(REGIMES) - 0.5)
        ax.set_ylabel(ylab)
        ax.set_ylim(0.40, 1.015)
        fs.target_line(ax, 0.9, "0.90")
        fs.hgrid(ax)
    for ax, letter in zip(axes, "ab"):
        fs.panel_label(ax, letter, dx=-0.15)
    fs.method_legend(fig, show, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fs.save(fig, os.path.join(FIG, "fig_gentd26_regime"))


LABEL_POS = {"11:07": ((0, -12), "center"), "11:22": ((-6, -3), "right")}   # (offset in points, alignment)


def fig_gentd26_decouple(R):
    """Regime transitions: state displacement against routing reallocation, shaded by the
    fraction of seeds with a certified signal within 30 minutes."""
    runs = load_gentd26(R)
    if not runs:
        return
    fs.use_style()
    rs = list(runs.values())
    A0 = rs[0]["anchor_eval"]["anchors"]
    fig, ax = plt.subplots(figsize=(fs.HALF_W, 2.42))
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", fs.SEQ_BLUES)
    x_max = max([(a0.get("shift") or {}).get("l2") or 0 for a0 in A0] + [0.58])
    for k, a0 in enumerate(A0):
        A = [r["anchor_eval"]["anchors"][k] for r in rs]
        x = (a0.get("shift") or {}).get("l2")
        tv = [a["tv_percentile"] for a in A if a.get("tv_percentile") is not None]
        if x is None or not tv:
            continue
        y = float(np.mean(tv))
        cert = float(np.mean([bool(a["hit_cert"]) for a in A]))
        struct = float(np.mean([bool(a["hit_struct"]) for a in A]))
        onset = a0["name"].endswith("_onset")
        ax.scatter([x], [y], s=34, marker="o" if onset else "s", color=cmap(cert), edgecolors=fs.INK,
                   linewidths=0.5, zorder=3)
        offset, ha = LABEL_POS.get(a0["onset"], ((5, 4), "left"))   # labels clear of nearby markers
        ax.annotate(f"{a0['onset']}", (x, y), xytext=offset, textcoords="offset points", fontsize=6,
                    color=fs.INK2, ha=ha)
    ax.set_xlabel(r"state displacement $\|\Delta\mu\|_2$ at the transition")
    ax.set_ylabel("routing reallocation\n(percentile of total variation)")
    ax.set_ylim(0, 1.07)
    ax.set_xlim(0, round(1.1 * x_max + 0.005, 2))
    fs.hgrid(ax)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("seeds with a certified signal\nwithin 30 min", fontsize=6)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)
    cb.solids.set_rasterized(False)
    handles = [Line2D([], [], marker="o", color="none", mec=fs.INK, mfc="white", ms=4.5, mew=0.5, label="onset"),
               Line2D([], [], marker="s", color="none", mec=fs.INK, mfc="white", ms=4.5, mew=0.5, label="offset")]
    ax.legend(handles=handles, loc="lower right", handletextpad=0.2)
    fs.save(fig, os.path.join(FIG, "fig_gentd26_decouple"))



# ------------------------------------------------------------------ figure: detection by channel
CH_ROWS = [("birth", "births", "birth"), ("D2", "certified death", "D2"), ("ebh", "drift map (e-BH)", "ebh"),
           ("adwin", "ADWIN, global", "adwin"), ("adwin_cell", "ADWIN, per cell", "adwin_cell")]


def _first_signal(run, ch, H):
    ev = run["detect"]["ocgb"][ch] if ch in ("birth", "split", "D2", "ebh") else run["detect"][ch]
    ev = ev or []
    t = [x[0] if isinstance(x, list) else x for x in ev]
    t = [x for x in t if 0 <= x <= H]
    return min(t) if t else None


def fig_detection(R, H=8000):
    """First signal of each channel after the onset: drift runs (filled) and control runs (open)."""
    by = load_synth(R)
    fs.use_style()
    fig, axes = plt.subplots(1, 4, figsize=(fs.FULL_W, 2.28), sharey=True, gridspec_kw={"wspace": 0.53})
    for ax, sc in zip(axes, SCEN):
        dr = by.get((sc[0], sc[1], True, "default"), {})
        ct = by.get((sc[0], sc[1], False, "default"), {})
        for i, (ch, lab, ckey) in enumerate(CH_ROWS):
            y = len(CH_ROWS) - 1 - i
            col = fs.CHANNEL_COLOR[ckey]
            d = [_first_signal(r, ch, H) for r in dr.values()]
            c = [_first_signal(r, ch, H) for r in ct.values()]
            dd = [x for x in d if x is not None]
            cc = [x for x in c if x is not None]
            rng = np.random.default_rng(i)
            ax.scatter(np.asarray(dd) / 1000.0, y + 0.16 + rng.uniform(-0.09, 0.09, len(dd)), s=5, color=col,
                       linewidths=0, zorder=3)
            ax.scatter(np.asarray(cc) / 1000.0, y - 0.20 + rng.uniform(-0.07, 0.07, len(cc)), s=5,
                       facecolors="none", edgecolors=col, linewidths=0.5, zorder=3)
            if dd:
                ax.plot([np.median(dd) / 1000.0] * 2, [y + 0.02, y + 0.32], color=fs.INK, lw=0.8, zorder=4)
            ax.text(1.02, y + 0.16, f"{len(dd)}/{len(d)}", transform=ax.get_yaxis_transform(), fontsize=6.25,
                    va="center", ha="left", color=fs.INK, clip_on=False)
            ax.text(1.02, y - 0.20, f"{len(cc)}/{len(c)}", transform=ax.get_yaxis_transform(), fontsize=6.25,
                    va="center", ha="left", color=fs.INK2, clip_on=False)
        ax.set_xlim(-0.22, H / 1000.0 + 0.22)
        ax.set_xticks([0,4,8])
        ax.set_ylim(-0.6, len(CH_ROWS) - 0.4)
        ax.set_yticks(range(len(CH_ROWS)))
        ax.set_yticklabels([lab for _, lab, _ in reversed(CH_ROWS)])
        ax.tick_params(axis="y", length=0)
        ax.set_title(SCEN_SHORT[sc], fontsize=6.5, pad=3)
        for yy in range(len(CH_ROWS) - 1):
            ax.axhline(yy + 0.5, color=fs.GRID, lw=0.4, zorder=0)
        ax.axvline(2.0, color=fs.RULE, lw=0.5, ls=(0,(2,2)), zorder=0)     # end of the drift ramp
    handles = [Line2D([], [], marker="o", color="none", mfc=fs.NEUTRAL_DARK, mec="none", ms=3, label="drift run"),
               Line2D([], [], marker="o", color="none", mfc="none", mec=fs.NEUTRAL_DARK, mew=0.5, ms=3, label="control run"),
               Line2D([], [], marker="|", color="none", mec=fs.INK, mew=1.1, ms=6.0, label="median (drift)")]
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.09))
    fig.supxlabel("rounds after onset ($\\times10^3$)", fontsize=7, y=-0.03)
    fs.save(fig, os.path.join(FIG, "fig_detection"))


# ------------------------------------------------------------------ figure: three-way decisions
def fig_threeway(R):
    """Action fractions on the drifting component and on near-out-of-distribution probes."""
    by = load_synth(R)
    fs.use_style()
    fig, axes = plt.subplots(2, 4, figsize=(fs.FULL_W, 2.9), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.12, "hspace": 0.28})
    order = list(reversed(SYS))
    cols = [fs.ACTION_COLOR[a] for a in ("accept", "defer", "abstain")]
    for j, sc in enumerate(SCEN):
        runs = by.get((sc[0], sc[1], True, "default"), {})
        for i, (key, sub) in enumerate((("actions", "drift"), ("probes", "post"))):
            ax = axes[i, j]
            for k, s in enumerate(order):
                v = np.array([r[key][s][sub] for r in runs.values() if r.get(key) and r[key][s][sub][0] is not None], float)
                if not len(v):
                    continue
                m = v.mean(0)
                left = 0.0
                for a in range(3):
                    ax.barh(k, m[a], left=left, height=0.62, color=cols[a], edgecolor="white", linewidth=0.5)
                    left += m[a]
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1.0])
            ax.set_xticklabels(["0", "0.5", "1"])
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels([fs.METHOD_LABEL[s] for s in order])
            ax.tick_params(axis="y", length=0)
            if i == 0:
                ax.set_title(SCEN_SHORT[sc], fontsize=6.5, pad=3)
                ax.axvline(0.7, color=fs.INK, lw=0.5, ls=(0, (3, 2)))
                ax.axvline(0.9, color=fs.INK, lw=0.5, ls=(0, (3, 2)))
    fig.supxlabel("fraction of points", fontsize=7, y=0.0)
    axes[0, 0].set_ylabel("drifting component")
    axes[1, 0].set_ylabel("near-OOD probes")
    for ax, letter in zip((axes[0, 0], axes[1, 0]), "ab"):
        fs.panel_label(ax, letter, dx=-0.62)
    handles = [Patch(facecolor=fs.ACTION_COLOR[a], label=a) for a in ("accept", "defer", "abstain")]
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04), handlelength=1.0)
    fs.save(fig, os.path.join(FIG, "fig_threeway"))



# ------------------------------------------------------------------ figure: ablations
VAR_STYLE = {            # variant -> (label, colour, marker)
    "default": ("default", fs.METHOD_COLOR["ocgb"], "o"),
    "gate_cold": ("never inherit", fs.NEUTRAL_DARK, "s"),
    "gate_geo": ("GEO gate only", fs.NEUTRAL_MID, "^"),
    "cold_fixed": ("fixed cold start", fs.NEUTRAL_LIGHT, "D"),
    "purity": ("compactness split only", fs.NEUTRAL_DARK, "s"),
    "decay": ("staleness decay, no D2", fs.NEUTRAL_MID, "^"),
    "purity_decay": ("both replacements", fs.NEUTRAL_LIGHT, "D"),
}


def _variant_panel(ax, by, variants, path, ylabel):
    off = np.linspace(-0.27, 0.27, len(variants))
    for i, sc in enumerate(SCEN):
        for j, v in enumerate(variants):
            runs = by.get((sc[0], sc[1], True, v), {})
            x = vals(runs, path)
            if x:
                lab, col, mk = VAR_STYLE[v]
                fs.point_ci(ax, i + off[j], x, col, mk, seed=j, ms=3.6)
    fs.two_level_xaxis(ax, ["$d=2$", "$d=8$", "$d=2$", "$d=8$"], [(0.5, "mean shift"), (2.5, "variance inflation")])
    ax.set_xlim(-0.55, len(SCEN) - 0.45)
    ax.axvline(1.5, color=fs.GRID, lw=0.5, zorder=0)
    ax.set_ylabel(ylabel)
    fs.hgrid(ax)


def fig_ablation(R):
    """Inheritance and lifecycle variants: ledger coverage on the drifting component."""
    by = load_synth(R)
    fs.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL_W, 2.25), gridspec_kw={"wspace": 0.52})
    groups = [["default", "gate_cold", "gate_geo", "cold_fixed"], ["default", "purity", "decay", "purity_decay"]]
    for ax, variants, letter in zip(axes, groups, "ab"):
        _variant_panel(ax, by, variants, ["coverage", "ocgb", "ledger_drift"], "ledger coverage,\ndrifting component")
        ax.set_ylim(0.6, 1.015)
        fs.target_line(ax, 0.9, "0.90")
        fs.panel_label(ax, letter, dx=-0.17, dy=1.20)          # above the two-row key of the panel
        handles = [Line2D([], [], color=VAR_STYLE[v][1], marker=VAR_STYLE[v][2], ms=3.8, mec="white", mew=0.4, lw=0,
                          label=VAR_STYLE[v][0]) for v in variants]
        ax.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02), columnspacing=0.9,
                  handletextpad=0.3)
    fs.save(fig, os.path.join(FIG, "fig_ablation"))


def fig_shrinkage(R):
    """Optional radius shrinkage of young balls: worst-ball ledger and drifting-component coverage."""
    by = load_synth(R)
    fs.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(fs.TWO_THIRDS_W, 1.75), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(SCEN))[::-1]
    for ax, path, lab in zip(axes, (["ocgb", "worst_ball_miscov"], ["coverage", "ocgb", "ledger_drift"]),
                             ("worst ball, ledger miscoverage", "ledger coverage, drifting component")):
        for yy, sc in zip(y, SCEN):
            a = by.get((sc[0], sc[1], True, "default"), {})
            b = by.get((sc[0], sc[1], True, "shrink"), {})
            seeds = sorted(set(a) & set(b))
            va = [vals({k: a[k]}, path) for k in seeds]
            vb = [vals({k: b[k]}, path) for k in seeds]
            ok = [i for i in range(len(seeds)) if va[i] and vb[i]]
            if not ok:
                continue
            ma, mb = np.mean([va[i][0] for i in ok]), np.mean([vb[i][0] for i in ok])
            ax.plot([ma, mb], [yy, yy], color=fs.NEUTRAL_MID, lw=1.0, zorder=2)
            ax.scatter([ma], [yy], s=16, facecolors="white", edgecolors=fs.INK, linewidths=0.7, zorder=3)
            ax.scatter([mb], [yy], s=16, color=fs.METHOD_COLOR["ocgb"], linewidths=0, zorder=3)
        ax.set_xlabel(lab)
        ax.set_yticks(y)
        ax.set_yticklabels([SCEN_SHORT[s] for s in SCEN])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color=fs.GRID, linewidth=0.4)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.6, len(SCEN) - 0.4)
    handles = [Line2D([], [], marker="o", color="none", mfc="white", mec=fs.INK, mew=0.7, ms=4, label="shrinkage off"),
               Line2D([], [], marker="o", color="none", mfc=fs.METHOD_COLOR["ocgb"], mec="none", ms=4, label="shrinkage on")]
    fig.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(0.6, 1.1))
    for ax, letter in zip(axes, "ab"):
        fs.panel_label(ax, letter, dx=-0.02 if letter == "b" else -0.62)
    fs.save(fig, os.path.join(FIG, "fig_shrinkage"))


def fig_evalue(R):
    """Largest ball-level e-value 6,000 rounds after the onset: drift runs against control runs."""
    by = load_synth(R)
    fs.use_style()
    fig, ax = plt.subplots(figsize=(fs.HALF_W, 2.20))
    for i, sc in enumerate(SCEN):
        for drift, dx, filled in ((True, -0.14, True), (False, 0.14, False)):
            runs = by.get((sc[0], sc[1], drift, "default"), {})
            v = np.array([max(x, 1e-3) for x in vals(runs, ["detect", "max_evalue"])])
            if not len(v):
                continue
            rng = np.random.default_rng(i)
            xs = i + dx + rng.uniform(-0.08, 0.08, len(v))
            if filled:
                ax.scatter(xs, v, s=6, color=fs.CHANNEL_COLOR["ebh"], linewidths=0, zorder=3)
            else:
                ax.scatter(xs, v, s=6, facecolors="none", edgecolors=fs.NEUTRAL_DARK, linewidths=0.5, zorder=3)
    ax.set_yscale("log")
    ax.axhline(1280.0, color=fs.INK2, lw=0.6, ls=(0, (4, 2)))
    ax.text(1.012, 1280.0, "1,280", transform=ax.get_yaxis_transform(), fontsize=6,
            color=fs.INK2, va="center", ha="left", clip_on=False)
    ax.axhline(1.0, color=fs.RULE, lw=0.5)
    fs.two_level_xaxis(ax, ["$d=2$", "$d=8$", "$d=2$", "$d=8$"], [(0.5, "mean shift"), (2.5, "variance inflation")])
    ax.set_xlim(-0.5, len(SCEN) - 0.5)
    ax.set_ylabel("largest ball-level e-value $E_i$")
    handles = [Line2D([], [], marker="o", color="none", mfc=fs.CHANNEL_COLOR["ebh"], mec="none", ms=3.2, label="drift run"),
               Line2D([], [], marker="o", color="none", mfc="none", mec=fs.NEUTRAL_DARK, mew=0.5, ms=3.2, label="control run")]
    ax.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    fs.save(fig, os.path.join(FIG, "fig_evalue_gap"))


def fig_governor(R):
    """Slice budget: number of slices and coverage on the drifting component across budgets."""
    by = load_synth(R)
    fs.use_style()
    order = [("gov_single", "Single"), ("gov_k4", "4"), ("default", "8"), ("gov_k16", "16"),
             ("gov_k32", "32"), ("gov_r10", "Fast"), ("gov_off", "Off")]
    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL_W, 2.1), gridspec_kw={"wspace": 0.30})
    cols = {("mean", 2): "#0072B2", ("mean", 8): "#D55E00", ("var", 2): "#0072B2", ("var", 8): "#D55E00"}
    mks = {("mean", 2): "o", ("mean", 8): "s", ("var", 2): "^", ("var", 8): "D"}
    off = np.linspace(-0.27, 0.27, len(SCEN))
    for ax, path, ylab in zip(axes, (["ocgb", "slices"], ["coverage", "ocgb", "ledger_drift"]),
                              ("slices\n(balls created)", "ledger coverage,\ndrifting component")):
        for i, (v, _) in enumerate(order):
            for j, sc in enumerate(SCEN):
                x = vals(by.get((sc[0], sc[1], True, v), {}), path)
                if x:
                    fs.point_ci(ax, i + off[j], x, cols[sc], mks[sc], dots=False, ms=3.4)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([lab for _, lab in order], fontsize=6.6)
        ax.set_xlabel("Bucket capacity or policy")
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_ylabel(ylab)
        fs.hgrid(ax)
    axes[0].set_yscale("log")
    axes[1].set_ylim(0.6, 1.015)
    fs.target_line(axes[1], 0.9, "0.90")
    handles = [Line2D([], [], marker=mks[sc], color="none", mfc=cols[sc], mec="white", mew=0.4, ms=4,
                      label=SCEN_SHORT[sc]) for sc in SCEN]
    fig.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), columnspacing=1.0)
    for ax, letter in zip(axes, "ab"):
        fs.panel_label(ax, letter, dx=-0.17)
    fs.save(fig, os.path.join(FIG, "fig_governor"))


def fig_cost(R):
    """Per-round time against the number of alive balls, the dimension and the rounds processed."""
    sc = []
    for f in glob.glob(os.path.join(R, "overhead", "scale_m*.json")):
        with open(f) as fh:
            sc.append(json.load(fh))
    ln = sorted(glob.glob(os.path.join(R, "overhead", "scale_len_*.json")))
    if not sc:
        return
    fs.use_style()
    fig, axes = plt.subplots(1, 3, figsize=(fs.FULL_W, 2.09), gridspec_kw={"wspace": 0.42})
    col = fs.METHOD_COLOR["ocgb"]

    def curve(ax, key_runs, xs):
        for stat, ls, mk, lab in (("us_mean", "-", "o", "mean"), ("us_median", (0, (4, 2)), "s", "median")):
            y = [np.mean([r[stat] for r in key_runs[x]]) for x in xs]
            ax.plot(xs, y, color=col, lw=1.0, ls=ls, marker=mk, ms=3, mec="white", mew=0.3, label=lab)
            for x in xs:
                ax.scatter([x] * len(key_runs[x]), [r[stat] for r in key_runs[x]], s=3, color=col, alpha=0.35,
                           linewidths=0, zorder=2)

    by = defaultdict(list)
    for r in sc:
        if r["d"] == 8:
            by[r["m"]].append(r)
    ms = sorted(by)
    curve(axes[0], by, ms)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(ms)
    axes[0].set_xticklabels([str(m) if m in (1, 4, 16, 64, 256) else "" for m in ms])
    axes[0].set_xlabel("alive balls $m_t$ ($d=8$)")
    axes[0].legend(loc="upper left")
    byd = defaultdict(list)
    for r in sc:
        if r["m"] == 8:
            byd[r["d"]].append(r)
    ds = sorted(byd)
    curve(axes[1], byd, ds)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(ds)
    axes[1].set_xticklabels([str(d) for d in ds])
    axes[1].set_xlabel("dimension $d$ (8 balls)")
    if ln:
        with open(ln[0]) as fh:
            L = json.load(fh)
        x = [b["rounds_end"] / 1e6 for b in L["blocks"]]
        axes[2].plot(x, [b["us_mean"] for b in L["blocks"]], color=col, lw=1.0, marker="o", ms=3, mec="white", mew=0.3)
        axes[2].plot(x, [b["us_median"] for b in L["blocks"]], color=col, lw=1.0, ls=(0, (4, 2)), marker="s", ms=3,
                     mec="white", mew=0.3)
        axes[2].set_xlabel("rounds processed ($10^6$)")
        axes[2].set_xlim(0, None)
    for ax, letter in zip(axes, "abc"):
        ax.set_ylabel("time per round ($\\mu$s)")
        ax.set_ylim(0, None)
        fs.hgrid(ax)
        fs.panel_label(ax, letter, dx=-0.30)
    fs.save(fig, os.path.join(FIG, "fig_cost"))


FIGS = {"main": fig_main, "dynamics": fig_dynamics, "gentd26_regime": fig_gentd26_regime,
        "gentd26_decouple": fig_gentd26_decouple, "detection": fig_detection,
        "threeway": fig_threeway, "ablation": fig_ablation,
        "evalue": fig_evalue, "governor": fig_governor, "cost": fig_cost}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    for name, fn in FIGS.items():
        if a.only and name not in a.only:
            continue
        fn(a.results)
        print("drew", name)
