"""Shared figure style for the OCGB paper (Nature/Science conventions).

Every figure script imports this module so that fonts, sizes, colours and mark
weights are identical across the paper.

Conventions
  * figures use a 137.6 mm design canvas and are scaled to the manuscript column;
  * sans-serif type (Helvetica/Arial), 7 pt body, 6.5 pt ticks, 8 pt bold lowercase
    panel letters placed outside the top-left corner of each panel; all other lettering
    is lower case with an initial capital (applied on save by `sentence_case`);
  * left/bottom axes only, 0.5 pt lines, outward ticks, no background grid; explicit reference lines for target values;
  * one colour per method everywhere in the paper (colour-blind-safe Okabe-Ito
    order, validated for adjacent-pair separation); text is always set in ink
    colours, never in a series colour;
  * uncertainty is shown as 95% confidence intervals with the individual seeds as
    small dots; vector PDF output with embedded TrueType fonts.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

MM = 1 / 25.4                      # inches per millimetre
FULL_W = 137.6 * MM                # manuscript text width (390 pt)
HALF_W = 89.0 * MM                 # single-column width of Nature/Science
TWO_THIRDS_W = 114.0 * MM

INK = "#1a1a1a"                    # primary text / axes
INK2 = "#555555"                   # secondary text, annotations
RULE = "#b3b3b3"                   # reference lines
GRID = "#c6cbd0"                   # hairline grid
FILL = "#f2f2f2"                   # neutral shaded regions

# ---- categorical palette: fixed colour per method (never cycled) --------------
METHOD_ORDER = ["ocgb", "global", "perball", "static", "nexcp", "dtaci"]
METHOD_LABEL = {
    "ocgb": "OCGB",
    "global": "Global-ACI",
    "perball": "Per-ball-ACI",
    "static": "Split-conf",
    "nexcp": "NexCP",
    "dtaci": "DtACI",
}
METHOD_COLOR = {
    "ocgb": "#0072B2",      # blue
    "global": "#D55E00",    # vermillion
    "perball": "#009E73",   # bluish green
    "static": "#E69F00",    # orange
    "nexcp": "#CC79A7",     # reddish purple
    "dtaci": "#56B4E9",     # sky blue
}
METHOD_MARKER = {"ocgb": "o", "global": "s", "perball": "^", "static": "D",
                 "nexcp": "v", "dtaci": "P"}

# ---- signal channels of OCGB (detection figure) -------------------------------
CHANNEL_COLOR = {
    "birth": "#0072B2", "split": "#56B4E9", "D2": "#D55E00", "ebh": "#CC79A7",
    "adwin": "#7f7f7f", "kswin": "#b3b3b3", "adwin_cell": "#4d4d4d",
}

# ---- three-way actions (ordered, light -> dark single hue = nested regions) ----
ACTION_COLOR = {"accept": "#9ecae1", "defer": "#4292c6", "abstain": "#08519c"}

# ---- sequential / neutral helpers ---------------------------------------------
SEQ_BLUES = ["#deebf7", "#9ecae1", "#4292c6", "#08519c"]
NEUTRAL_DARK, NEUTRAL_MID, NEUTRAL_LIGHT = "#4d4d4d", "#808080", "#b0b0b0"


def _pick_font() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Helvetica", "Arial", "Helvetica Neue", "Liberation Sans", "DejaVu Sans"):
        if cand in names:
            return cand
    return "sans-serif"


def use_style() -> None:
    """Apply the paper-wide rcParams."""
    font = _pick_font()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font, "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlepad": 3, "axes.labelpad": 2.5,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.pad": 2, "ytick.major.pad": 2,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.4,
        "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "patch.linewidth": 0.5, "hatch.linewidth": 0.5,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "legend.handletextpad": 0.5, "legend.columnspacing": 1.2,
        "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
        "figure.dpi": 150, "savefig.dpi": 600,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.055,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def panel_label(ax, letter: str, dx: float = -0.02, dy: float = 1.04) -> None:
    """Bold lowercase panel letter outside the top-left corner of `ax`.

    The letter is right-aligned to the left edge of the y-axis label area so that
    panel letters of a row share a baseline.
    """
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=8, fontweight="bold",
            va="bottom", ha="right", color=INK)


def hgrid(ax) -> None:
    """Keep the background white. Explicit statistical reference lines are separate."""
    ax.yaxis.grid(False)
    ax.set_axisbelow(True)


def target_line(ax, y: float, label: str | None = None, **kw) -> None:
    """Dashed reference line (e.g. the nominal level); the label sits outside the right edge."""
    ax.axhline(y, color=INK2, linewidth=0.6, linestyle=(0, (4, 2)), zorder=1, **kw)
    if label:
        ax.text(1.012, y, label, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=6, color=INK2, clip_on=False)


def mean_ci(values, level: float = 0.95):
    """Mean and half-width of a two-sided t confidence interval (NaNs ignored)."""
    from scipy import stats
    v = np.asarray([x for x in values if x is not None], float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    m = float(v.mean())
    if len(v) < 2:
        return m, 0.0
    h = float(stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return m, h


def seed_dots(ax, x: float, values, color: str, width: float = 0.035, seed: int = 0,
              size: float = 2.0, alpha: float = 0.52, zorder: int = 3) -> None:
    """Individual runs as small jittered dots (deterministic jitter)."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    jit = rng.uniform(-width, width, size=len(v))
    ax.scatter(x + jit, v, s=size, color=color, alpha=alpha, linewidths=0, zorder=zorder)


def point_ci(ax, x: float, values, color: str, marker: str = "o", dots: bool = True,
             label: str | None = None, seed: int = 0, ms: float = 3.8):
    """Mean with a 95% CI bar, optionally with the individual seeds behind it."""
    m, h = mean_ci(values)
    if dots:
        seed_dots(ax, x, values, color, seed=seed)
    ax.errorbar([x], [m], yerr=[h], fmt=marker, color=color, ms=ms, mfc=color,
                mec="white", mew=0.4, elinewidth=0.8, capsize=0, zorder=4, label=label)
    return m, h


def method_legend(ax_or_fig, methods, ncol: int | None = None, **kw):
    """Legend with one marker per method, in the fixed method order."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=METHOD_COLOR[m], marker=METHOD_MARKER[m], ms=3.8,
                      mec="white", mew=0.4, lw=0, label=METHOD_LABEL[m]) for m in methods]
    return ax_or_fig.legend(handles=handles, ncol=ncol or len(methods), **kw)


_KEEP_CASE = ("e-BH", "e-value")          # names that keep a lower-case initial


def _cap(text: str) -> str:
    """Lettering rule of Nature: lower-case type with the first letter capitalized."""
    lead = len(text) - len(text.lstrip())
    core = text[lead:]
    if not core or not core[0].islower() or core.startswith(_KEEP_CASE):
        return text
    return text[:lead] + core[0].upper() + core[1:]


def sentence_case(fig) -> None:
    """Capitalize the first letter of every label, key entry and category name of `fig`.

    Strings that start with mathematics or a digit, single bold panel letters and the names in
    `_KEEP_CASE` are left as they are.
    """
    import matplotlib.text as mtext
    fig.canvas.draw()                                  # materialize the tick labels
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            labels = [t.get_text() for t in axis.get_ticklabels()]
            capped = [_cap(x) for x in labels]
            if capped != labels:                       # category names set by hand
                axis.set_ticks(axis.get_ticklocs())
                axis.set_ticklabels(capped)
    for t in fig.findobj(mtext.Text):
        txt = t.get_text()
        if len(txt.strip()) == 1 and str(t.get_fontweight()) in ("bold", "700"):
            continue                                   # panel letters a, b, c
        t.set_text(_cap(txt))


def save(fig, path_without_ext: str, png: bool = True) -> None:
    """Write the vector PDF (and a 300-dpi PNG preview) of a figure."""
    os.makedirs(os.path.dirname(path_without_ext) or ".", exist_ok=True)
    sentence_case(fig)
    fig.savefig(path_without_ext + ".pdf")
    if png:
        fig.savefig(path_without_ext + ".png", dpi=300)
    plt.close(fig)


def two_level_xaxis(ax, inner, outer, y_outer: float = -0.13) -> None:
    """Tick labels `inner` (one per position) and group labels `outer` = [(x_center, text), ...]
    set below them."""
    ax.set_xticks(range(len(inner)))
    ax.set_xticklabels(inner)
    ax.tick_params(axis="x", length=0)
    for xc, text in outer:
        ax.text(xc, y_outer, text, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=7, color=INK)
