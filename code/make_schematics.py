"""Schematic figures of the paper: fig1_motivation and fig2_method.

Both are drawn at their final size (manuscript text width) with the shared style of
`figstyle`. They are illustrations, not data plots: the point clouds are synthetic.
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "manuscript", "figures")

# scene shared by the panels of figure 1 (data units)
CENTERS = np.array([[2.0, 6.2], [5.4, 6.8], [7.8, 5.0], [3.0, 3.0],
                    [6.2, 2.4], [8.6, 7.6], [1.4, 4.4]])
RADII = np.array([0.85, 0.95, 0.80, 0.90, 0.85, 0.72, 0.70])
DRIFT = 1                              # index of the cohort that shifts
SHIFT = np.array([0.12, 1.76])
XLIM, YLIM = (0.0, 10.0), (0.6, 10.08)
POINT = "#8c8c8c"


def ball(ax, c, r, ec, lw=0.9, ls="-", fc="none", z=3):
    ax.add_patch(Circle(c, r, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(ax, p, q, color=fs.INK, lw=0.7, ls="-", scale=7.5, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=scale, color=color, clip_on=False,
                                 lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=z))


def cloud(rng, c, r, n=14):
    return c + r * 0.5 * rng.standard_normal((n, 2))


def fig1():
    fs.use_style()
    rng = np.random.default_rng(3)
    clouds = [cloud(rng, c, r) for c, r in zip(CENTERS, RADII)]
    shifted = clouds[DRIFT] + SHIFT
    fig, axes = plt.subplots(1, 4, figsize=(fs.FULL_W, 1.84))
    fig.subplots_adjust(left=0.012, right=0.988, top=0.86, bottom=0.115, wspace=0.07)
    titles = ["Local shift", "Global calibration", "Global detector", "OCGB"]
    notes = ["One group moves", "All radii expand",
             "Alarm time", "Local adjustment"]
    for ax, letter, title, note in zip(axes, "abcd", titles, notes):
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_edgecolor(fs.RULE)
            s.set_linewidth(0.5)
        ax.text(0.0, 1.045, letter, transform=ax.transAxes, fontsize=8, fontweight="bold",
                va="bottom", ha="left")
        ax.text(0.104, 1.05, title, transform=ax.transAxes, fontsize=7, va="bottom", ha="left")
        ax.text(0.5, -0.045, note, transform=ax.transAxes, fontsize=6.6, va="top", ha="center",
                color=fs.INK2)

    def points(ax, moved):
        for k, pts in enumerate(clouds):
            if k == DRIFT and moved:
                ax.scatter(shifted[:, 0], shifted[:, 1], s=2.6, color=fs.METHOD_COLOR["ocgb"],
                           linewidths=0, zorder=2)
            else:
                ax.scatter(pts[:, 0], pts[:, 1], s=2.6, color=POINT, alpha=0.75, linewidths=0,
                           zorder=2)

    # a: summary and the local shift
    ax = axes[0]
    points(ax, moved=True)
    for k, (c, r) in enumerate(zip(CENTERS, RADII)):
        ball(ax, c, r, fs.NEUTRAL_DARK)
    # Put the motion vector in clear space beside the old and new centers.
    x, y = CENTERS[DRIFT]
    arrow(ax, (x - 1.40, y), (x - 1.40 + SHIFT[0], y + SHIFT[1]), lw=0.88, scale=8)
    ball(ax, CENTERS[DRIFT] + SHIFT, RADII[DRIFT], fs.METHOD_COLOR["ocgb"], lw=0.65, ls=(0,(2,2)),z=1)

    # b: one global multiplier
    ax = axes[1]
    points(ax, moved=True)
    for c, r in zip(CENTERS, RADII):
        ball(ax, c, r, fs.NEUTRAL_LIGHT, lw=0.6, ls=(0, (3, 2)), z=2)
        ball(ax, c, 1.42 * r, fs.METHOD_COLOR["global"], lw=0.9)

    # c: a detector reports a time
    ax = axes[2]
    t = np.linspace(0.6, 9.4, 240)
    rr = np.random.default_rng(5)
    y = 3.6 + 0.16 * rr.standard_normal(len(t)).cumsum() * 0.12 + 0.12 * np.sin(2.3 * t)
    y = y + np.where(t > 5.3, 2.4, 0.0) * (1 - np.exp(-np.clip(t - 5.3, 0, None) * 3.0))
    ax.plot(t, y, color=fs.NEUTRAL_MID, lw=0.9, zorder=3)
    arrow(ax,(0.6,1.9),(9.4,1.9),lw=0.57,scale=6.5)
    ax.plot([5.9, 5.9], [1.9, 8.2], color=fs.INK, lw=0.7, ls=(0, (3, 2)))
    ax.text(6.25, 8.25, "Alarm", fontsize=6.5, va="top", ha="left")
    ax.text(9.4, 1.6, "time", fontsize=6.35, va="top", ha="right", color=fs.INK2)
    ax.text(0.7, 8.25, "Statistic", fontsize=6.35, va="top", ha="left", color=fs.INK2)

    # d: OCGB re-covers the affected region only
    ax = axes[3]
    points(ax, moved=True)
    for k, (c, r) in enumerate(zip(CENTERS, RADII)):
        if k == DRIFT:
            ball(ax, c, r, fs.NEUTRAL_LIGHT, lw=0.6, ls=(0, (3, 2)), z=2)
            ball(ax, c + SHIFT, r, fs.METHOD_COLOR["ocgb"], lw=1.1,
                 fc=(0.0, 0.447, 0.698, 0.14), z=1)
        else:
            ball(ax, c, r, fs.NEUTRAL_DARK)
    fs.save(fig, os.path.join(FIG, "fig1_motivation"))


def rbox(ax, x, y, w, h, lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="white", ec=fs.INK, lw=lw, zorder=1))


def elbow(ax, pts, color=fs.INK2, lw=0.6):
    """Dashed polyline with an arrow head on its last segment."""
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=color, lw=lw, ls=(0, (3, 2)), zorder=2, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls="-", scale=7.8, z=4)


def fig2():
    fs.use_style()
    Wmm, Hmm, Ybot = 137.6, 59.0, 2.6        # drawing units are millimetres; Ybot trims the empty band below
    fig = plt.figure(figsize=(Wmm * fs.MM, (Hmm - Ybot) * fs.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, Wmm)
    ax.set_ylim(Ybot, Hmm)
    ax.set_aspect("equal")
    ax.axis("off")
    blue, light = fs.METHOD_COLOR["ocgb"], fs.ACTION_COLOR["accept"]
    y0, h = 11.0, 39.5                      # boxes: bottom and height
    ymid = y0 + h / 2
    b1, b2, b3 = (14.0, 35.5), (55.5, 35.5), (97.0, 39.6)     # (x, width)
    for (x, w), title in zip((b1, b2, b3), ("Local quantiles",
                                            "Ball lifecycle", "Decisions and signals")):
        rbox(ax, x, y0, w, h)
        ax.text(x + 2.0, y0 + h - 2.2, title, fontsize=7, fontweight="bold", va="top", ha="left")

    # stream
    ax.text(6.5, ymid + 6.0, "stream", fontsize=6.5, ha="center", va="center")
    ax.scatter(np.linspace(1.2, 8.3, 5), [ymid] * 5, s=4, color=fs.NEUTRAL_MID, linewidths=0)
    ax.text(6.5, ymid - 4.6, "$x_t$", fontsize=7, ha="center", va="center")
    arrow(ax, (9.2, ymid), (b1[0], ymid))
    arrow(ax, (b1[0] + b1[1], ymid), (b2[0], ymid))
    arrow(ax, (b2[0] + b2[1], ymid), (b3[0], ymid))

    # box 1: balls with the two radii
    for (cx, cy, ro, ri) in [(22.5, 34.0, 5.6, 3.7), (39.5, 37.0, 4.8, 3.2), (36.0, 25.3, 5.2, 3.5)]:
        ball(ax, (cx, cy), ro, blue, lw=0.9)
        ball(ax, (cx, cy), ri, fs.ACTION_COLOR["defer"], lw=0.7, ls=(0, (2.5, 1.8)))
        ax.scatter([cx], [cy], s=3, color=fs.INK, linewidths=0, zorder=4)
    ang = np.deg2rad(35)
    ax.plot([22.5, 22.5 + 5.6 * np.cos(ang)], [34.0, 34.0 + 5.6 * np.sin(ang)], color=fs.INK,
            lw=0.6, zorder=4)
    ax.text(22.5, 25.0, r"$r_b=\sigma_b(\theta_b)_+$", fontsize=6.5, ha="center", va="center")
    ax.text(b1[0] + 2.0, 18.6, "Two levels per ball", fontsize=6.35, va="center", ha="left")
    ax.text(b1[0] + 2.0, 15.6, "One ledger per slice", fontsize=6.35, va="center", ha="left")

    # box 2: lifecycle pictograms
    def pict(cx, cy, kind):
        g = fs.NEUTRAL_DARK
        if kind == "split":
            ball(ax, (cx - 3.6, cy), 1.9, g, lw=0.7)
            arrow(ax, (cx - 1.2, cy), (cx + 0.9, cy), lw=0.65, scale=5.3)
            ball(ax, (cx + 2.6, cy + 1.3), 1.25, g, lw=0.7)
            ball(ax, (cx + 3.6, cy - 1.3), 1.25, g, lw=0.7)
        elif kind == "merge":
            ball(ax, (cx - 4.0, cy + 1.3), 1.25, g, lw=0.7)
            ball(ax, (cx - 3.0, cy - 1.3), 1.25, g, lw=0.7)
            arrow(ax, (cx - 1.2, cy), (cx + 0.9, cy), lw=0.65, scale=5.3)
            ball(ax, (cx + 3.2, cy), 1.9, g, lw=0.7)
        elif kind == "birth":
            ball(ax, (cx - 3.2, cy), 1.7, fs.NEUTRAL_LIGHT, lw=0.6, ls=(0, (2, 1.5)))
            arrow(ax, (cx - 1.0, cy), (cx + 1.1, cy), lw=0.65, scale=5.3)
            ball(ax, (cx + 3.2, cy), 1.7, blue, lw=0.9)
        else:
            ball(ax, (cx, cy), 1.9, g, lw=0.7)
            ax.plot([cx - 1.0, cx + 1.0], [cy - 1.0, cy + 1.0], color=fs.METHOD_COLOR["global"], lw=0.8)
            ax.plot([cx - 1.0, cx + 1.0], [cy + 1.0, cy - 1.0], color=fs.METHOD_COLOR["global"], lw=0.8)
        ax.text(cx, cy - 4.1, kind, fontsize=6.35, ha="center", va="center")

    cxa, cxb = b2[0] + 9.8, b2[0] + 26.0
    pict(cxa, 39.0, "split")
    pict(cxb, 39.0, "merge")
    pict(cxa, 28.6, "birth")
    pict(cxb, 28.6, "D2 removal")
    ax.text(b2[0] + 2.0, 19.3, "D1 rescales inflated balls", fontsize=6.35, va="center",
            ha="left")
    ax.text(b2[0] + 2.0, 14.95, "Tokens limit births,\nsplits and merges", fontsize=6.35, va="center", ha="left")

    # box 3: outputs
    x3, w3 = b3
    ysplit = 30.0
    ax.plot([x3 + 1.5, x3 + w3 - 1.5], [ysplit, ysplit], color=fs.RULE, lw=0.5, zorder=2)
    ax.text(x3 + 2.0, 43.2, "Prediction before update", fontsize=6.35, va="center", ha="left")
    cx, cy, ro, ri = x3 + 8.6, 36.0, 4.6, 2.9
    ax.add_patch(Circle((cx, cy), ro, fc=fs.ACTION_COLOR["defer"], ec="none", alpha=0.55, zorder=2))
    ax.add_patch(Circle((cx, cy), ri, fc="white", ec="none", zorder=2))
    ax.add_patch(Circle((cx, cy), ri, fc=light, ec="none", alpha=0.8, zorder=2))
    ball(ax, (cx, cy), ro, blue, lw=0.9)
    ball(ax, (cx, cy), ri, fs.ACTION_COLOR["defer"], lw=0.7, ls=(0, (2.5, 1.8)))
    xl = x3 + 17.5
    for k, (lab, fc, ec) in enumerate([("accept", light, "none"),
                                       ("defer", fs.ACTION_COLOR["defer"], "none"),
                                       ("abstain", "white", fs.NEUTRAL_MID)]):
        yy = 39.2 - 3.2 * k
        ax.add_patch(Rectangle((xl, yy - 0.95), 1.9, 1.9, fc=fc, ec=ec, lw=0.5,
                               alpha=0.8 if k == 0 else (0.55 if k == 1 else 1.0), zorder=3))
        ax.text(xl + 3.0, yy, lab, fontsize=6.35, va="center", ha="left")
    ax.text(x3 + 2.0, 26.6, "Evidence after update", fontsize=6.35, va="center", ha="left")
    rows = [("o", fs.CHANNEL_COLOR["birth"], "birth or split"),
            ("s", fs.CHANNEL_COLOR["D2"], "D2 removal (FWER)"),
            ("D", fs.CHANNEL_COLOR["ebh"], "e-BH map (FDR)")]
    for k, (mk, col, lab) in enumerate(rows):
        yy = 22.9 - 3.3 * k
        ax.scatter([x3 + 3.2], [yy], s=9, marker=mk, color=col, linewidths=0, zorder=3)
        ax.text(x3 + 5.4, yy, lab, fontsize=6.35, va="center", ha="left")

    # feedback elbows
    top, bot = y0 + h, y0
    xa, xb = b1[0] + b1[1] / 2, b2[0] + b2[1] / 2
    elbow(ax, [(xb, top), (xb, top + 4.0), (xa, top + 4.0), (xa, top)])
    ax.text((xa + xb) / 2, top + 5.6, "Split children inherit or use a window quantile", fontsize=6.35,
            ha="center", va="center", color=fs.INK2)
    elbow(ax, [(xa, bot), (xa, bot - 4.0), (xb, bot - 4.0), (xb, bot)])
    ax.text((xa + xb) / 2, bot - 5.7, "Frozen checkpoints supply drift evidence", fontsize=6.35,
            ha="center", va="center", color=fs.INK2)
    fs.save(fig, os.path.join(FIG, "fig2_method"))


if __name__ == "__main__":
    fig1()
    fig2()
    print("wrote", os.path.abspath(os.path.join(FIG, "fig1_motivation.pdf")))
    print("wrote", os.path.abspath(os.path.join(FIG, "fig2_method.pdf")))
