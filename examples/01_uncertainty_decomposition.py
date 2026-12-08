#!/usr/bin/env python3
"""Epistemic vs aleatoric uncertainty on a 1-D toy problem.

The data have a hole in the middle and noise that grows to the right. Dec-ICL
reports two separate numbers per input: epistemic uncertainty (large where there
is no data) and aleatoric uncertainty (the noise level). Tuned-ICL, the matched
single-head baseline, reports one total uncertainty that mixes the two.

    python examples/01_uncertainty_decomposition.py
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import _plotting as P
from decoupled_pfn import DecICL, TunedICL
from decoupled_pfn.toy import gap_regression

DATA_RANGES = [(-4.0, -1.2), (0.2, 4.0)]


def shade_no_data(ax, x_min, x_max):
    edges = [x_min] + [v for lo_hi in DATA_RANGES for v in lo_hi] + [x_max]
    for lo, hi in zip(edges[0::2], edges[1::2]):
        ax.axvspan(lo, hi, color=P.NO_DATA, lw=0, zorder=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    parser.add_argument("--n", type=int, default=200, help="number of training points")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="output image path")
    args = parser.parse_args()

    toy = gap_regression(n=args.n, seed=args.seed)
    x_grid = np.linspace(-5.5, 5.5, 331).reshape(-1, 1)

    dec = DecICL(device=args.device).fit(toy.X, toy.y).predict_uncertainty(x_grid)
    tuned = TunedICL(device=args.device).fit(toy.X, toy.y).predict_uncertainty(x_grid)

    x = x_grid[:, 0]
    truth, noise = toy.f(x_grid), toy.noise_std(x_grid)
    has_data = np.zeros_like(x, dtype=bool)
    for lo, hi in DATA_RANGES:
        has_data |= (x >= lo) & (x <= hi)
    print(f"{'':28s}{'with data':>12s}{'no data':>12s}")
    for label, values in [
        ("Dec-ICL epistemic std", dec.epistemic_std),
        ("Dec-ICL aleatoric std", dec.aleatoric_std),
        ("Tuned-ICL total std", tuned.total_std),
        ("true noise std", noise),
    ]:
        print(f"{label:28s}{values[has_data].mean():12.3f}{values[~has_data].mean():12.3f}")
    err = np.abs(dec.aleatoric_std - noise)[has_data]
    print(f"Dec-ICL |aleatoric std - true noise std| where there is data: mean {err.mean():.3f}, max {err.max():.3f}")

    P.use_style()
    fig, axes = plt.subplots(
        2, 2, figsize=(9.6, 5.8), sharex=True, sharey="row", gridspec_kw={"height_ratios": [1.2, 1], "hspace": 0.3, "wspace": 0.05}
    )
    (ax_dec, ax_tuned), (ax_split, ax_total) = axes
    key = dict(ncol=2, columnspacing=1.2, handlelength=1.3, handletextpad=0.6, borderaxespad=0.3)

    # --- top row: the fits -------------------------------------------------------------
    for ax, pred, color, title in [
        (ax_dec, dec, P.EPISTEMIC, "Dec-ICL"),
        (ax_tuned, tuned, P.TOTAL, "Tuned-ICL (single-head baseline)"),
    ]:
        shade_no_data(ax, x[0], x[-1])
        inner = 2 * pred.epistemic_std if pred.epistemic_std is not None else np.zeros_like(x)
        outer = 2 * pred.total_std
        ax.fill_between(x, pred.mean - outer, pred.mean - inner, color=P.TOTAL, alpha=0.25, lw=0, zorder=1)
        ax.fill_between(x, pred.mean + inner, pred.mean + outer, color=P.TOTAL, alpha=0.25, lw=0, zorder=1)
        ax.fill_between(x, pred.mean - inner, pred.mean + inner, color=P.EPISTEMIC, alpha=0.30, lw=0, zorder=1)
        ax.scatter(toy.X[:, 0], toy.y, s=8, color=P.MUTED, alpha=0.75, lw=0, zorder=2)
        ax.plot(x, truth, color=P.INK, lw=1.2, zorder=3)
        ax.plot(x, pred.mean, color=color, zorder=4)
        ax.set_title(title)
        for lo, hi in [(x[0], -4.0), (-1.2, 0.2), (4.0, x[-1])]:
            ax.text((lo + hi) / 2, -4.25, "no data", ha="center", va="center", fontsize=8, color=P.INK_2)
    ax_dec.set_ylabel("y")
    ax_dec.set_ylim(-4.8, 5.6)
    truth_key = plt.Line2D([], [], color=P.INK, lw=1.2, label="true function")
    data_key = plt.Line2D([], [], color=P.MUTED, marker="o", ms=3.5, lw=0, label="training data")
    epi_key = plt.Rectangle((0, 0), 1, 1, color=P.EPISTEMIC, alpha=0.30, lw=0, label="± 2 epistemic std")
    total_key = plt.Rectangle((0, 0), 1, 1, color=P.TOTAL, alpha=0.25, lw=0, label="± 2 total std")
    ax_dec.legend(handles=[truth_key, data_key, epi_key, total_key], loc="upper left", **key)
    ax_tuned.legend(handles=[truth_key, data_key, total_key], loc="upper left", **key)

    # --- bottom row: the uncertainties themselves -----------------------------------------
    top = 1.3 * max(dec.epistemic_std.max(), dec.aleatoric_std.max(), tuned.total_std.max())
    for ax in (ax_split, ax_total):
        shade_no_data(ax, x[0], x[-1])
        ax.plot(x, noise, color=P.INK, lw=1.2, zorder=3)
        ax.set_xlabel("x")
        ax.set_xlim(x[0], x[-1])
    ax_split.plot(x, dec.epistemic_std, color=P.EPISTEMIC, zorder=4)
    ax_split.plot(x, dec.aleatoric_std, color=P.ALEATORIC, zorder=4)
    ax_total.plot(x, tuned.total_std, color=P.TOTAL, zorder=4)
    ax_split.set_ylabel("standard deviation")
    ax_split.set_ylim(0, top)
    ax_split.set_title("Dec-ICL: two separate uncertainties")
    ax_total.set_title("Tuned-ICL: one total uncertainty")
    noise_key = plt.Line2D([], [], color=P.INK, lw=1.2, label="true noise std")
    key["ncol"] = 3
    ax_split.legend(
        handles=[
            plt.Line2D([], [], color=P.EPISTEMIC, label="epistemic std"),
            plt.Line2D([], [], color=P.ALEATORIC, label="aleatoric std"),
            noise_key,
        ],
        loc="upper left",
        **key,
    )
    ax_total.legend(handles=[plt.Line2D([], [], color=P.TOTAL, label="total std"), noise_key], loc="upper left", **key)

    P.save(fig, "uncertainty_decomposition.png", args.out)


if __name__ == "__main__":
    main()
