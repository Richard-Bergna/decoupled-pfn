"""Shared figure style for the examples.

One colour per quantity, the same in every figure: blue = epistemic, orange =
aleatoric, aqua = total. Strategies take the colour of the uncertainty they act
on (grey = random); the optional ones of the active-learning example take the
three ``EXTRA`` colours. The sets were checked for colour-vision-deficiency
separation, and everything a colour carries is also labelled in text.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

EPISTEMIC = "#257de0"
ALEATORIC = "#f47230"
TOTAL = "#00b894"
INK = "#191919"
INK_2 = "#666666"
MUTED = "#9c9c9c"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NO_DATA = "#f3f3f3"
EXTRA = ("#f2a600", "#ee7fac", "#008a17")  # yellow, magenta, green

#: One-hue sequential ramp (light = low, dark = high) for heatmaps.
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue",
    ["#f5f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)

FIGURES = Path(__file__).resolve().parents[1] / "figures"


def use_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.15,
        }
    )


def save(fig, name: str, out=None) -> Path:
    path = Path(out) if out else FIGURES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"saved {path}")
    return path


def strategy_figure(
    *,
    x,
    f,
    noise_std,
    strategies,
    picked,
    curves,
    steps,
    problem_title,
    curve_title,
    curve_xlabel,
    shaded=(),
    shaded_label="",
    marker=None,
    n_bins=40,
):
    """Layout shared by the optimisation and active-learning examples.

    Left: the problem (true function with its +-2 noise-std band) and, below it, one
    strip per strategy with the share of its samples in each part of the input range.
    Right: one curve per strategy (mean over runs in bold, single runs thin).

    strategies : list of (name, colour)
    picked     : {name: 1-D array of sampled inputs, all runs pooled}
    curves     : {name: (n_runs, len(steps)) array}
    shaded     : intervals highlighted in the strips, labelled ``shaded_label``
    marker     : optional (x, y, label) annotated on the function
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig = plt.figure(figsize=(9.6, 2.6 + 0.8 * len(strategies)))
    grid = fig.add_gridspec(
        1 + len(strategies), 2, width_ratios=[1.5, 1], height_ratios=[2.3] + [1] * len(strategies), hspace=0.22, wspace=0.2
    )
    ax_f = fig.add_subplot(grid[0, 0])
    ax_strips = [fig.add_subplot(grid[i + 1, 0], sharex=ax_f) for i in range(len(strategies))]
    ax_curve = fig.add_subplot(grid[:, 1])

    ax_f.fill_between(x, f - 2 * noise_std, f + 2 * noise_std, color=ALEATORIC, alpha=0.22, lw=0, label="± 2 noise std")
    ax_f.plot(x, f, color=INK, lw=1.4, label="true function f(x)")
    if marker is not None:
        ax_f.plot([marker[0]], [marker[1]], marker="o", ms=6, color=INK, mec="white", mew=1.2, zorder=5)
        ax_f.annotate(marker[2], marker[:2], xytext=(8, -3), textcoords="offset points", fontsize=8.5, color=INK_2, va="top")
    ax_f.set_title(problem_title)
    ax_f.set_ylabel("y")
    margin = 0.015 * (x[-1] - x[0])
    ax_f.set_xlim(x[0] - margin, x[-1] + margin)
    low, high = ax_f.get_ylim()
    ax_f.set_ylim(low - 0.16 * (high - low), high + 0.12 * (high - low))  # room for the legend and the label
    for lo, hi in shaded:
        ax_f.axvspan(lo, hi, color=NO_DATA, lw=0, zorder=0)
        ax_f.text((lo + hi) / 2, 0.03, shaded_label, transform=ax_f.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5, color=INK_2)
    ax_f.legend(loc="upper left", ncol=2, columnspacing=1.2, handlelength=1.3, borderaxespad=0.2)
    plt.setp(ax_f.get_xticklabels(), visible=False)

    bins = np.linspace(x[0], x[-1], n_bins + 1)
    share = {name: np.histogram(picked[name], bins=bins)[0] / max(len(picked[name]), 1) for name, _ in strategies}
    top = 1.5 * max(v.max() for v in share.values())  # head room for the strip labels
    for ax, (name, color) in zip(ax_strips, strategies):
        for lo, hi in shaded:
            ax.axvspan(lo, hi, color=NO_DATA, lw=0, zorder=0)
        ax.bar(bins[:-1], share[name], width=0.8 * np.diff(bins), align="edge", color=color, lw=0, zorder=2)
        ax.set_ylim(0, top)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(2))
        ax.text(0.012, 0.95, name, transform=ax.transAxes, fontsize=9, color=INK, va="top")
        if ax is not ax_strips[-1]:
            plt.setp(ax.get_xticklabels(), visible=False)
    ax_strips[len(strategies) // 2].set_ylabel("share of samples")
    ax_strips[-1].set_xlabel("x")

    for name, color in strategies:
        for run in curves[name]:
            ax_curve.plot(steps, run, color=color, lw=0.8, alpha=0.3)
        ax_curve.plot(steps, curves[name].mean(axis=0), color=color, label=name)
    ax_curve.set_title(curve_title)
    ax_curve.set_xlabel(curve_xlabel)
    ax_curve.set_xlim(steps[0], steps[-1])
    ax_curve.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax_curve.set_ylim(bottom=0)
    ax_curve.legend(loc="best", borderaxespad=0.4)
    return fig
