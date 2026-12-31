"""Draws figure.png: the errors of the scheme on logarithmic scales, and optimal paths in the double well."""

from plotstyle import *
import hjb_upwind as hj


def draw_errors(ax):
    """Largest error against the distance between two points; every symbol is one computation."""
    for s, n, color, mark, size in ((0.5, (51, 101, 201, 401), BRICK, "s", 10), (0.0, (51, 101, 201, 401, 801), "black", "o", 5.5)):
        h, e = 4 / (np.array(n) - 1), hj.errors(n, s)
        p, c = np.polyfit(np.log(h), np.log(e), 1)
        g = np.array([0.0042, 0.1])
        if s == 0:
            ax.plot(g, np.exp(c) * g**p, color="black", lw=1.0)
        ax.plot(h, e, mark, color=color, ms=size, mfc="none" if s else color, mew=1.6)
        yield h, e, p, np.exp(c)


def draw():
    fig = plt.figure(figsize=(7.0, 9.6))
    a, b = axes(fig, 0.9, 6.0, 5.9, 3.25), axes(fig, 0.9, 1.15, 5.9, 3.35)
    a.set(xscale="log", yscale="log", xlim=(0.0042, 0.1), ylim=(2.2e-3, 7.5e-2))
    (h1, e1, p1, _), (h0, e0, p0, c0) = draw_errors(a)
    a.grid(True, which="major", color="#C4C4C4", lw=0.7)
    a.grid(True, which="minor", color="#E4E4E4", lw=0.6)
    a.set_axisbelow(True)
    for axis, ticks in ((a.xaxis, [0.005, 0.01, 0.02, 0.05, 0.1]), (a.yaxis, [0.005, 0.01, 0.02, 0.05])):
        axis.set_major_locator(plt.FixedLocator(ticks))
        axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:g}$"))
        axis.set_minor_formatter(plt.NullFormatter())
    x0, x1, y0 = 0.026, 0.052, 5.2e-3
    a.fill([x0, x1, x1], [y0, y0, 2 * y0], fc="#DCE9F3", ec=BLUE, lw=1.3)
    a.text((x0 * x1) ** 0.5, y0 * 0.86, "1", color=BLUE, ha="center", va="top")
    a.text(x1 * 1.06, y0 * 1.42, "1", color=BLUE, va="center")
    a.set(xlabel="distance $h$ between two points", ylabel=r"largest error of $V$ for $|x|\leq1$")
    a.set_title("(a) linear drift, where the solution is known", loc="left")
    g = np.geomspace(0.0042, 0.1, 400)
    callout(a, f"fitted line ${c0:.2f}\\,h^{{{p0:.2f}}}$", (0.0085, 1.9e-2), (g, c0 * g**p0), (0.0135, 8.2e-3))
    key(fig, [line("black", "without noise", 0, marker="o", ms=5.5), line(BRICK, "with noise $s=0.5$", 0, marker="s", ms=10, mfc="none", mew=1.6), line(BLUE, "slope 1", 1.3)], 3, 3.85, 5.36)

    x, t, V = hj.double_well(401)
    start = np.linspace(-1.75, 1.75, 15)
    X, free = hj.paths(x, t, V, start), np.empty((len(t), 15))
    free[0] = start
    for k in range(len(t) - 1):
        free[k + 1] = free[k] + (t[k + 1] - t[k]) * (free[k] - free[k] ** 3)
    b.plot(t, free, color="#B0B0B0", lw=1.4)
    b.plot(t, X, color=BLUE, lw=2.0)
    b.set(xlabel="time $t$", ylabel="position $x$", xlim=(0, 2), ylim=(-1.85, 1.85), xticks=[0, 0.5, 1, 1.5, 2], yticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
    b.set_title("(b) double well, drift $x-x^3$, final cost $x^2$", loc="left")
    callout(b, "without control: to the wells $\\pm1$", (1.38, 1.5), (t, free[:, 13]), (1.05, 1.05), "#555555")
    callout(b, "optimal path: toward 0", (1.38, -1.42), (t, X[:, 2]), (1.25, -0.82), BLUE)
    key(fig, [line("#B0B0B0", "without control", 1.4), line(BLUE, "optimal paths", 2.0)], 2, 3.85, 0.5)
    return fig


if __name__ == "__main__":
    draw().savefig("figure.png")
