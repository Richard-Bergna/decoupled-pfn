#!/usr/bin/env python3
"""Out-of-distribution detection with epistemic uncertainty.

Training inputs form two clusters in the plane; the targets are almost
noise-free in one cluster and very noisy in the other. A good "have I seen
inputs like this?" score should be low on *both* clusters and high everywhere
else. Epistemic uncertainty does that. Total uncertainty is also high on the
noisy cluster, so it mistakes noisy-but-familiar inputs for unfamiliar ones.

    python examples/02_ood_detection.py
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

import _plotting as P
from decoupled_pfn import DecICL, TunedICL
from decoupled_pfn.toy import two_cluster_regression

CENTRES = np.array([[-2.0, -2.0], [2.0, 2.0]])  # quiet cluster, noisy cluster
SPREAD = 0.7
BOX = 6.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    parser.add_argument("--n", type=int, default=300, help="number of training points")
    parser.add_argument("--grid", type=int, default=45, help="heatmap resolution per axis")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="output image path")
    args = parser.parse_args()

    toy = two_cluster_regression(n=args.n, seed=args.seed)

    # x_norm="context": each query is scored on its own, independent of the rest of the batch.
    dec = DecICL(device=args.device, x_norm="context").fit(toy.X, toy.y)
    tuned = TunedICL(device=args.device, x_norm="context").fit(toy.X, toy.y)

    # --- detection benchmark: fresh in-distribution points vs points far from both clusters
    rng = np.random.default_rng(args.seed + 1)
    cluster = rng.integers(0, 2, size=300)
    X_in = CENTRES[cluster] + SPREAD * rng.standard_normal((300, 2))
    candidates = rng.uniform(-BOX, BOX, size=(4000, 2))
    distance = np.linalg.norm(candidates[:, None, :] - CENTRES[None], axis=-1).min(axis=1)
    X_out = candidates[distance > 3 * SPREAD][:300]
    X_eval = np.concatenate([X_in, X_out])
    is_out = np.r_[np.zeros(len(X_in)), np.ones(len(X_out))]
    noisy_or_out = np.r_[cluster == 1, np.ones(len(X_out), dtype=bool)]

    p_dec, p_tuned = dec.predict_uncertainty(X_eval), tuned.predict_uncertainty(X_eval)
    scores = {
        "Dec-ICL epistemic std": p_dec.epistemic_std,
        "Dec-ICL total std": p_dec.total_std,
        "Tuned-ICL total std": p_tuned.total_std,
    }
    print(f"AUROC for detecting {len(X_out)} out-of-distribution points among {len(X_in)} in-distribution points")
    print(f"{'score':26s}{'all in-dist.':>14s}{'noisy cluster only':>20s}")
    for name, score in scores.items():
        auc_all = roc_auc_score(is_out, score)
        auc_noisy = roc_auc_score(is_out[noisy_or_out], score[noisy_or_out])
        print(f"{name:26s}{auc_all:14.3f}{auc_noisy:20.3f}")

    # --- heatmaps over the plane -----------------------------------------------------------
    axis = np.linspace(-BOX, BOX, args.grid)
    gx, gy = np.meshgrid(axis, axis)
    X_grid = np.column_stack([gx.ravel(), gy.ravel()])
    g_dec, g_tuned = dec.predict_uncertainty(X_grid), tuned.predict_uncertainty(X_grid)
    panels = [
        ("Dec-ICL epistemic std", g_dec.epistemic_std),
        ("Dec-ICL aleatoric std", g_dec.aleatoric_std),
        ("Tuned-ICL total std", g_tuned.total_std),
    ]
    vmax = max(values.max() for _, values in panels)

    P.use_style()
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.75), sharex=True, sharey=True, gridspec_kw={"wspace": 0.06})
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]
    for ax, (title, values) in zip(axes, panels):
        mesh = ax.pcolormesh(gx, gy, values.reshape(gx.shape), cmap=P.BLUES, vmin=0.0, vmax=vmax, shading="gouraud", rasterized=True)
        ax.scatter(toy.X[:, 0], toy.X[:, 1], s=3, color=P.INK, alpha=0.45, linewidth=0, zorder=3)  # training inputs
        ax.text(-2.0, 0.0, "training inputs,\nquiet targets", ha="center", va="bottom", fontsize=8, path_effects=halo, zorder=4)
        ax.text(2.0, 4.0, "training inputs,\nnoisy targets", ha="center", va="bottom", fontsize=8, path_effects=halo, zorder=4)
        ax.set_title(title)
        ax.set_xlabel("x₁")
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xticks([-4, 0, 4])
        ax.set_yticks([-4, 0, 4])
    axes[0].set_ylabel("x₂")
    bar = fig.colorbar(mesh, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label("standard deviation (units of y)")
    bar.outline.set_visible(False)
    P.save(fig, "ood_detection.png", args.out)


if __name__ == "__main__":
    main()
