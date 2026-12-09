#!/usr/bin/env python3
"""The active-learning protocol of the paper on its real datasets (Section 5.3 and Appendix G).

    python examples/05_paper_active_learning.py --dataset kin8nm --acquisition epistemic --seed 0

The defaults are the settings of the paper: a pool of 5000 and a test set of 3000
points, 1024 initial labels, 1024 acquisitions one at a time, 2028 EPIG targets.
One such run scores the pool 1024 times and the test set 1025 times, so it needs
a GPU. For a quick look on a CPU (about 20 seconds):

    python examples/05_paper_active_learning.py --dataset kin8nm --initial 64 --queries 10 --pool-size 500 --test-size 500

Acquisitions (--acquisition): epistemic, total, bald, epig and random with Dec-ICL
(the default model); total and random with Tuned-ICL (--model tuned-icl). bald
and epig need the full predictive distributions (several GB of memory per step).

With --out, one CSV row is written per step: the number of labels, the test RMSE,
MAE and Gaussian NLL at that point, and the pool index of the point labelled next.
The rows are written as the run goes, so a run that is stopped keeps its results.
"""
from __future__ import annotations

import argparse
import csv
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from decoupled_pfn import DecICL, TunedICL
from decoupled_pfn.acquisition import epig_proxy
from paper_datasets import DATASETS, pool_test_split

MODELS = {"dec-icl": DecICL, "tuned-icl": TunedICL}

# One score per candidate; the candidate with the highest score is labelled next.
SCORES = {
    "epistemic": lambda model, X, targets: model.predict_uncertainty(X).epistemic_var,
    "total": lambda model, X, targets: model.predict_uncertainty(X).total_var,
    "bald": lambda model, X, targets: model.predict_uncertainty(X, full=True).mutual_information,
    "epig": lambda model, X, targets: epig_proxy(
        model.predict_uncertainty(X, full=True), model.predict_uncertainty(targets, full=True)
    ),
}


def gaussian_nll(y, mean, var, eps=1e-8):
    """The NLL of the paper: a Gaussian with the predictive mean and the total variance."""
    var = np.maximum(var, eps)
    return float(0.5 * np.mean(np.log(2 * np.pi * var) + (y - mean) ** 2 / var))


def active_learning(
    model, X_pool, y_pool, X_test, y_test, acquisition, n_initial, n_queries, seed, n_targets=2028, log_every=0, on_step=None
):
    """One run. Returns one dict per step (0 .. n_queries) with the test metrics and the next label.

    ``on_step(row)``, if given, is called with each of these dicts as soon as its step is complete.
    """
    labelled = np.random.default_rng(seed).choice(len(y_pool), size=n_initial, replace=False).tolist()
    rng = np.random.default_rng(seed)  # the loop's own generator, started from the same seed
    if len(X_test) <= n_targets:
        targets = X_test
    else:
        targets = X_test[rng.choice(len(X_test), n_targets, replace=False)]

    rows = []
    for step in range(n_queries + 1):
        model.fit(X_pool[labelled], y_pool[labelled])  # re-condition on the labelled set: no training
        p = model.predict_uncertainty(X_test)
        error = p.mean - y_test
        row = {
            "step": step,
            "labels": len(labelled),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "mae": float(np.mean(np.abs(error))),
            "gaussian_nll": gaussian_nll(y_test, p.mean, p.total_var),
            "next": "",
        }
        rows.append(row)
        if log_every and (step % log_every == 0 or step == n_queries):
            print(f"  {row['labels']:5d} labels   RMSE {row['rmse']:.4f}   NLL {row['gaussian_nll']:.4f}", flush=True)

        remaining = np.setdiff1d(np.arange(len(y_pool)), labelled)  # sorted indices of the unlabelled points
        last = step == n_queries or len(remaining) == 0
        if not last:
            if acquisition == "random":
                chosen = int(rng.choice(remaining))
            else:
                chosen = int(remaining[int(np.argmax(SCORES[acquisition](model, X_pool[remaining], targets)))])
            row["next"] = chosen
            labelled.append(chosen)
        if on_step is not None:
            on_step(row)
        if last:
            break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=list(DATASETS))
    parser.add_argument("--model", default="dec-icl", choices=list(MODELS))
    parser.add_argument("--acquisition", default="epistemic", choices=[*SCORES, "random"])
    parser.add_argument("--seed", type=int, default=0, help="the paper uses seeds 0 to 19")
    parser.add_argument("--initial", type=int, default=1024, help="size of the initial labelled set")
    parser.add_argument("--queries", type=int, default=1024, help="labels acquired after the initial set")
    parser.add_argument("--pool-size", type=int, default=5000)
    parser.add_argument("--test-size", type=int, default=3000)
    parser.add_argument("--epig-targets", type=int, default=2028, help="test inputs used as EPIG targets")
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    parser.add_argument("--data-home", default=None, help="where the datasets are kept (default: ~/scikit_learn_data)")
    parser.add_argument("--log-every", type=int, default=64, help="print the test metrics every this many steps")
    parser.add_argument("--out", default=None, help="write the per-step results to this CSV file")
    args = parser.parse_args()
    if args.model == "tuned-icl" and args.acquisition not in ("total", "random"):
        parser.error("Tuned-ICL has one total uncertainty: use --acquisition total (or random)")

    X, y = DATASETS[args.dataset](data_home=args.data_home)
    X_pool, y_pool, X_test, y_test = pool_test_split(X, y, args.pool_size, args.test_size)
    if not 2 <= args.initial <= len(y_pool):
        parser.error(f"--initial must be between 2 and the pool size ({len(y_pool)}), got {args.initial}")
    print(
        f"{args.dataset}: pool {X_pool.shape}, test {X_test.shape} | {args.model}, {args.acquisition}, seed {args.seed} | "
        f"{args.initial} initial labels + {args.queries} acquisitions"
    )

    start = time.time()
    with ExitStack() as stack:
        save = None
        if args.out:  # one row per finished step, on disk at once: a run that is stopped keeps its results
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(open(args.out, "w", newline=""))
            writer = csv.DictWriter(handle, fieldnames=["step", "labels", "rmse", "mae", "gaussian_nll", "next"])
            writer.writeheader()

            def save(row):
                writer.writerow(row)
                handle.flush()

        rows = active_learning(
            MODELS[args.model](device=args.device),
            X_pool,
            y_pool,
            X_test,
            y_test,
            args.acquisition,
            args.initial,
            args.queries,
            args.seed,
            n_targets=args.epig_targets,
            log_every=args.log_every,
            on_step=save,
        )
    final = rows[-1]
    print(
        f"final, {final['labels']} labels: RMSE {final['rmse']:.4f}, MAE {final['mae']:.4f}, "
        f"Gaussian NLL {final['gaussian_nll']:.4f}  ({time.time() - start:.0f} s)"
    )
    if args.out:
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
