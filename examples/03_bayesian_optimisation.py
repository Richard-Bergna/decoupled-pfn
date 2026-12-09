#!/usr/bin/env python3
"""Bayesian optimisation with Dec-ICL as the surrogate model.

Minimise a noisy 1-D function. Its global minimum, at the left edge, is quiet;
around x = 2 the observations are very noisy. The acquisition is a lower
confidence bound. Dec-ICL can build it from the epistemic uncertainty alone
(latent mean - beta * epistemic std), which does not react to observation noise;
a single-head model such as Tuned-ICL only has the total uncertainty.

The loop is the candidate-set procedure of the paper's appendix (Thompson-sampling
and LCB ablations; its main results use a gradient-based LogEI acquisition, which
is not part of this release): a fixed grid of candidates, a random initial
design, then one evaluation per step at the not-yet-evaluated candidate with the
lowest acquisition value. Evaluated candidates are removed, so the grid has to
be dense: a coarse one runs out of candidates near the minimum. Simple regret is
f(incumbent) - min f, where the incumbent is the evaluated point with the lowest
(noisy) observation. The objective is a toy problem, not a benchmark of the paper.

    python examples/03_bayesian_optimisation.py

About 8 minutes on one CPU core. Our own runs of this toy used 3200 candidates
and 100 steps (--candidates 3200 --steps 100).
"""
from __future__ import annotations

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np

import _plotting as P
from decoupled_pfn import DecICL, TunedICL
from decoupled_pfn.acquisition import lower_confidence_bound
from decoupled_pfn.toy import noisy_sine

NOISY = (1.0, 3.0)  # here the noise std is above 0.4; far from x = 2 it is 0.05


def minimise(objective, candidates, acquisition, n_initial, n_steps, seed):
    """Run one optimisation. ``acquisition(X, y, X_candidates, rng)`` returns one score per
    candidate (lowest is evaluated next). Returns evaluated inputs, observations, regret curve."""
    rng = np.random.default_rng(seed)
    chosen = list(rng.choice(len(candidates), size=n_initial, replace=False))
    y = list(objective.observe(candidates[chosen], rng))
    regret = []
    for step in range(n_steps + 1):
        incumbent = candidates[chosen[int(np.argmin(y))]]
        regret.append(max(0.0, float(objective.f(incumbent[None])[0]) - objective.f_opt))
        if step == n_steps:
            break
        remaining = np.setdiff1d(np.arange(len(candidates)), chosen)
        scores = acquisition(candidates[chosen], np.asarray(y), candidates[remaining], rng)
        nxt = int(remaining[int(np.argmin(scores))])
        chosen.append(nxt)
        y.append(float(objective.observe(candidates[nxt : nxt + 1], rng)[0]))
    return candidates[chosen], np.asarray(y), np.asarray(regret)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    parser.add_argument("--candidates", type=int, default=1600, help="size of the candidate grid")
    parser.add_argument("--initial", type=int, default=10, help="size of the random initial design")
    parser.add_argument("--steps", type=int, default=30, help="evaluations after the initial design")
    parser.add_argument("--seeds", type=int, default=5, help="number of repetitions")
    parser.add_argument("--beta", type=float, default=2.0, help="confidence-bound multiplier")
    parser.add_argument("--out", default=None, help="output image path")
    args = parser.parse_args()

    objective = noisy_sine()
    lo, hi = objective.bounds[0]
    candidates = np.linspace(lo, hi, args.candidates).reshape(-1, 1)

    # --- the strategies: this is all the modelling code ------------------------------------
    def epistemic_lcb(X, y, X_cand, rng):
        p = DecICL(device=args.device).fit(X, y).predict_uncertainty(X_cand)
        return lower_confidence_bound(p.latent_mean, p.epistemic_var, args.beta)

    def total_lcb(X, y, X_cand, rng):
        p = TunedICL(device=args.device).fit(X, y).predict_uncertainty(X_cand)
        return lower_confidence_bound(p.mean, p.total_var, args.beta)

    def random_search(X, y, X_cand, rng):
        return rng.random(len(X_cand))

    methods = [
        ("Dec-ICL, epistemic LCB", epistemic_lcb, P.EPISTEMIC),
        ("Tuned-ICL, total LCB", total_lcb, P.TOTAL),
        ("random search", random_search, P.MUTED),
    ]

    picked, regret, noisy_share = {}, {}, {}
    for name, acquisition, _ in methods:
        start = time.time()
        runs = [minimise(objective, candidates, acquisition, args.initial, args.steps, seed) for seed in range(args.seeds)]
        picked[name] = np.concatenate([X[args.initial :, 0] for X, _, _ in runs])  # evaluations chosen by the strategy
        regret[name] = np.stack([r for _, _, r in runs])
        noisy_share[name] = [np.mean((X[args.initial :, 0] >= NOISY[0]) & (X[args.initial :, 0] <= NOISY[1])) for X, _, _ in runs]
        print(f"{name}: {args.seeds} runs in {time.time() - start:.0f} s", flush=True)

    print(f"\n{args.seeds} seeds, {args.initial} initial points + {args.steps} steps, {args.candidates} candidates")
    print(f"{'':26s}{'evaluations in the noisy region':>33s}{'final regret (mean)':>22s}{'runs ending at the minimum':>29s}")
    for name, _, _ in methods:
        noisy = np.mean((picked[name] >= NOISY[0]) & (picked[name] <= NOISY[1]))
        final = regret[name][:, -1]
        print(f"{name:26s}{noisy:32.0%} {final.mean():22.3f}{np.sum(final < 0.05):23d} / {len(final)}")
    print("\nevaluations in the noisy region, run by run:")
    for name, _, _ in methods:
        print(f"{name:26s}" + "".join(f"{share:6.0%}" for share in noisy_share[name]))

    P.use_style()
    x = np.linspace(lo, hi, 600)
    f = objective.f(x.reshape(-1, 1))
    fig = P.strategy_figure(
        x=x,
        f=f,
        noise_std=objective.noise_std(x.reshape(-1, 1)),
        strategies=[(name, color) for name, _, color in methods],
        picked=picked,
        curves=regret,
        steps=args.initial + np.arange(args.steps + 1),
        problem_title="The objective: a quiet minimum and a noisy region",
        curve_title="Simple regret" + (f" (mean of {args.seeds} runs)" if args.seeds > 1 else ""),
        curve_xlabel="number of evaluations",
        shaded=[NOISY],
        shaded_label="noisy",
        marker=(float(x[np.argmin(f)]), float(f.min()), "global minimum"),
    )
    P.save(fig, "bayesian_optimisation.png", args.out)


if __name__ == "__main__":
    main()
