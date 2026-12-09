#!/usr/bin/env python3
"""Active learning with Dec-ICL on a 1-D toy pool.

The pool (toy.synth1, a diagnostic problem from our research code, not one of
the paper's datasets) has a quiet centre and noisy edges (noise std 0.08 vs
0.63), and the initial labelled set leaves the middle of the input range empty.
At every step the model is conditioned on the labelled set, each unlabelled pool
point gets a score, and the point with the highest score is labelled.
Acquisitions (--acquisitions):

    epistemic     Dec-ICL epistemic variance
    tuned-total   Tuned-ICL total variance (single-head baseline)
    total         Dec-ICL total variance
    bald          Dec-ICL mutual information I(y; f)
    epig          Dec-ICL EPIG proxy towards the test inputs
    random        uniformly at random (predictions by Dec-ICL)

The test RMSE is measured against the noiseless function after every label.

    python examples/04_active_learning.py

About 11 minutes on one CPU core for the three default acquisitions. bald and
epig need the full predictive distributions and are best run on a GPU.

This is a toy illustration. The protocol of the paper, on its real datasets, is
in 05_paper_active_learning.py.
"""
from __future__ import annotations

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np

import _plotting as P
from decoupled_pfn import DecICL, TunedICL
from decoupled_pfn.acquisition import epig_proxy
from decoupled_pfn.toy import synth1

EPIG_TARGETS = 256  # test inputs used as EPIG targets (all of them if there are fewer)


def active_learning(pool, model, score, n_initial, n_queries, seed):
    """One run. ``score(model, X_candidates, X_targets, rng)`` returns one value per candidate;
    the highest is labelled next. Returns the test RMSE after each label and the queried inputs."""
    rng = np.random.default_rng(seed)
    labelled = list(pool.warm_start(n_initial, seed))
    n_targets = min(EPIG_TARGETS, len(pool.X_test))
    targets = pool.X_test[rng.choice(len(pool.X_test), n_targets, replace=False)]
    rmse = []
    for step in range(n_queries + 1):
        model.fit(pool.X_pool[labelled], pool.y_pool[labelled])  # re-condition: no training
        rmse.append(float(np.sqrt(np.mean((model.predict(pool.X_test) - pool.y_test) ** 2))))
        if step == n_queries:
            break
        remaining = np.setdiff1d(np.arange(len(pool.X_pool)), labelled)
        scores = score(model, pool.X_pool[remaining], targets, rng)
        labelled.append(int(remaining[int(np.argmax(scores))]))
    return np.asarray(rmse), pool.X_pool[labelled[n_initial:], 0]


def _epig(model, X, targets, rng):
    return epig_proxy(model.predict_uncertainty(X, full=True), model.predict_uncertainty(targets, full=True))


# name -> (label, model class, score function, colour); shown in this order
ACQUISITIONS = {
    "epistemic": ("Dec-ICL, epistemic", DecICL, lambda m, X, T, rng: m.predict_uncertainty(X).epistemic_var, P.EPISTEMIC),
    "tuned-total": ("Tuned-ICL, total", TunedICL, lambda m, X, T, rng: m.predict_uncertainty(X).total_var, P.TOTAL),
    "total": ("Dec-ICL, total", DecICL, lambda m, X, T, rng: m.predict_uncertainty(X).total_var, P.EXTRA[0]),
    "bald": ("Dec-ICL, BALD", DecICL, lambda m, X, T, rng: m.predict_uncertainty(X, full=True).mutual_information, P.EXTRA[1]),
    "epig": ("Dec-ICL, EPIG", DecICL, _epig, P.EXTRA[2]),
    "random": ("random", DecICL, lambda m, X, T, rng: rng.random(len(X)), P.MUTED),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    parser.add_argument("--acquisitions", nargs="+", default=["epistemic", "tuned-total", "random"], choices=list(ACQUISITIONS))
    parser.add_argument("--initial", type=int, default=16, help="size of the (biased) initial labelled set")
    parser.add_argument("--queries", type=int, default=40, help="labels acquired after the initial set")
    parser.add_argument("--seeds", type=int, default=5, help="number of repetitions")
    parser.add_argument("--out", default=None, help="output image path")
    args = parser.parse_args()

    pool = synth1()
    strategies, picked, curves = [], {}, {}
    for key in [k for k in ACQUISITIONS if k in args.acquisitions]:
        label, model_cls, score, color = ACQUISITIONS[key]
        model, start = model_cls(device=args.device), time.time()
        runs = [active_learning(pool, model, score, args.initial, args.queries, seed) for seed in range(args.seeds)]
        strategies.append((label, color))
        curves[label] = np.stack([rmse for rmse, _ in runs])
        picked[label] = np.concatenate([queried for _, queried in runs])
        print(f"{label}: {args.seeds} runs in {time.time() - start:.0f} s", flush=True)

    print(f"\n{args.seeds} seeds, {args.initial} initial labels + {args.queries} queries, pool of {len(pool.X_pool)}")
    marks = sorted({0, *(round(args.queries * k / 4) for k in (1, 2, 3, 4))})
    header = "test RMSE after " + " / ".join(str(m) for m in marks) + " queries"
    print(f"{'':22s}{header:<{max(len(header), 7 * len(marks)) + 3}s}{'queries at the noisy edges':>28s}")
    for label, _ in strategies:
        noisy = np.mean(np.abs(picked[label]) > 2.2)  # the noise std is 0.63 there, 0.08 in the centre
        mean = "  ".join(f"{curves[label][:, m].mean():.3f}" for m in marks)
        print(f"{label:22s}{mean:<{max(len(header), 7 * len(marks)) + 3}s}{noisy:28.0%}")
    print(f"share of the pool at the noisy edges: {np.mean(np.abs(pool.X_pool[:, 0]) > 2.2):.0%}")

    P.use_style()
    x = np.linspace(-4.0, 4.0, 600)
    fig = P.strategy_figure(
        x=x,
        f=pool.f(x),
        noise_std=pool.noise_std(x),
        strategies=strategies,
        picked=picked,
        curves=curves,
        steps=args.initial + np.arange(args.queries + 1),
        problem_title="The pool: quiet centre, noisy edges",
        curve_title="Test RMSE" + (f" (mean of {args.seeds} runs)" if args.seeds > 1 else ""),
        curve_xlabel="number of labels",
        shaded=[(-0.8, 2.8)],
        shaded_label="no labels at the start",
    )
    P.save(fig, "active_learning.png", args.out)


if __name__ == "__main__":
    main()
