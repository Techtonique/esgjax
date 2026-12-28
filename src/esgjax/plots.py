"""Matplotlib views (``pip install esgjax[plot]``)."""

import numpy as np

from ._core import TimeSeries
from .diagnostics import CorrelationTest, MartingaleTest, MCConvergence

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def _axes(ax):
    if ax is None:
        import matplotlib.pyplot as plt

        ax = plt.subplots(figsize=(7, 4), layout="constrained")[1]
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    return ax


def _interval(ax, t, est, ci, target, est_label, ci_label, xlabel, ylabel):
    ax.fill_between(t, ci[:, 0], ci[:, 1], color=BLUE, alpha=0.2, lw=0, label=ci_label)
    ax.plot(t, est, color=BLUE, lw=2, label=est_label)
    if target is not None:
        ax.axhline(target, color=INK, lw=1, ls="--")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.legend(frameon=False)
    return ax


def esgplotbands(x, ax=None):
    """Fan chart of simulations, or interval plot of a test or convergence result."""
    ax = _axes(ax)
    if isinstance(x, MartingaleTest):
        if x.method != "onevsone":
            raise ValueError("only 'onevsone' results have one interval per date")
        return _interval(ax, x.time, x.mean, x.conf_int, 0.0, "mean",
                         f"{100 * (1 - x.alpha):g}% interval", "time", "D(t)X(t) - p0")
    if isinstance(x, CorrelationTest):
        return _interval(ax, x.time, x.estimate, x.conf_int, None, "estimate",
                         "confidence interval", "time", "correlation")
    if isinstance(x, MCConvergence):
        return _interval(ax, x.n, x.avg_price, x.conf_int, None, "average",
                         "confidence interval", "number of scenarios", "Monte Carlo price")
    v = np.asarray(x.values)
    q = np.quantile(v, [0, 0.05, 0.25, 0.75, 0.95, 1], axis=1)
    for lo, hi, alpha, label in ((0, 5, 0.12, "min-max"), (1, 4, 0.22, "5%-95%"),
                                 (2, 3, 0.38, "25%-75%")):
        ax.fill_between(x.time, q[lo], q[hi], color=BLUE, alpha=alpha, lw=0, label=label)
    ax.plot(x.time, v.mean(1), color=INK, lw=2, label="mean")
    ax.set(xlabel="time", ylabel="value")
    ax.legend(frameon=False, loc="upper left")
    return ax


def esgplotts(x: TimeSeries, ax=None, max_paths=200):
    """Individual paths (the first ``max_paths`` scenarios)."""
    ax = _axes(ax)
    v = np.asarray(x.values)[:, :max_paths]
    ax.plot(x.time, v, color=BLUE, lw=0.8, alpha=max(0.15, min(1.0, 8 / v.shape[1])))
    ax.set(xlabel="time", ylabel="value")
    return ax


def esgplotshocks(x, y=None, labels=("x", "y"), max_points=5000):
    """Scatter of a pair of shocks with marginal histograms, optionally
    against a second pair. Returns the figure."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplot_mosaic(
        [["top", "."], ["main", "right"]], figsize=(6, 6), layout="constrained",
        width_ratios=[4, 1], height_ratios=[1, 4])
    for a in axs.values():
        _axes(a).grid(False)
    axs["top"].sharex(axs["main"])
    axs["right"].sharey(axs["main"])
    axs["top"].axis("off")
    axs["right"].axis("off")
    for pair, color, label in zip((x, y), (BLUE, ORANGE), labels):
        if pair is None:
            continue
        a, b = (np.asarray(s.values if isinstance(s, TimeSeries) else s).ravel() for s in pair)
        step = max(1, a.size // max_points)
        axs["main"].scatter(a[::step], b[::step], s=8, color=color, alpha=0.4, lw=0, label=label)
        axs["top"].hist(a, 50, density=True, color=color, alpha=0.5)
        axs["right"].hist(b, 50, density=True, color=color, alpha=0.5, orientation="horizontal")
    axs["main"].set(xlabel="first shock", ylabel="second shock")
    if y is not None:
        axs["main"].legend(frameon=False)
    return fig
