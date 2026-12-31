"""Draws figure.png: order of convergence, and optimal paths in the double well."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 300, "savefig.facecolor": "white"})
GRAY, NAVY, BRICK = "#9b9b9b", "#1f3a5f", "#a63d2f"

import hjb_upwind as hj


def draw():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    for s, n, color, mark in ((0.0, (51, 101, 201, 401, 801), NAVY, "o"), (0.5, (51, 101, 201, 401), BRICK, "s")):
        a.loglog(4 / (np.array(n) - 1), hj.errors(n, s), color=color, marker=mark, ms=5, lw=1.3, mfc="white",
                 label="without noise" if s == 0 else f"noise $s = {s}$")
    x0, x1, y0 = 0.012, 0.024, 4.6e-3
    a.plot([x0, x1, x1, x0], [y0, y0, 2 * y0, y0], color=GRAY, lw=1)
    a.text(x1 * 1.06, y0 * 1.38, "1", color="#555555", va="center")
    a.text((x0 * x1) ** 0.5, y0 * 0.87, "1", color="#555555", ha="center", va="top")
    a.set(xlabel="distance $h$ between two points", ylabel=r"largest error of $V$ on $|x|\leq 1$")
    a.set_title("Linear drift, exact solution known", loc="left")
    for axis, ticks in ((a.xaxis, [0.005, 0.01, 0.02, 0.04, 0.08]), (a.yaxis, [0.003, 0.005, 0.01, 0.02, 0.05])):
        axis.set_major_locator(plt.FixedLocator(ticks))
        axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(plt.NullFormatter())
    x, t, V = hj.double_well(401)
    X = hj.paths(x, t, V, np.linspace(-1.75, 1.75, 15))
    start = np.linspace(-1.75, 1.75, 15)
    free = np.empty_like(X)
    free[0] = start
    for k in range(len(t) - 1):
        free[k + 1] = free[k] + (t[k + 1] - t[k]) * (free[k] - free[k] ** 3)
    for i in range(X.shape[1]):
        b.plot(t, free[:, i], color="#bdbdbd", lw=0.9, label="without control" if i == 0 else None)
    for i in range(X.shape[1]):
        b.plot(t, X[:, i], color=NAVY, lw=1.2, label="optimal paths, target 0" if i == 0 else None)
    b.set(xlabel="time $t$", ylabel="position $x$", xlim=(0, 2), ylim=(-1.85, 1.85))
    b.set_title("Double well, drift $x-x^3$", loc="left")
    for ax in (a, b):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, handlelength=1.8, columnspacing=1.2)
    return fig


if __name__ == "__main__":
    draw().savefig("figure.png", bbox_inches="tight")
