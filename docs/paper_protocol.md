# Reproducing the paper's active learning

This is the protocol of Section 5.3 and Appendix G.
[`examples/05_paper_active_learning.py`](../examples/05_paper_active_learning.py) runs
it, and its defaults are the settings of the paper:

```bash
python examples/05_paper_active_learning.py --dataset kin8nm --acquisition epistemic --seed 0 --out run.csv
```

One run is one dataset, one acquisition and one seed. It takes about a minute per step
on one CPU core, so use a GPU. The CSV is written row by row, so a run that is stopped
keeps its results. For a quick test on a CPU, add
`--initial 64 --queries 10 --pool-size 500 --test-size 500`.

## Settings

- **Data**: a pool of 5000 points and a test set of 3000, the same for every seed and
  method.
- **Start**: 1024 labelled pool points,
  `numpy.random.default_rng(seed).choice(5000, size=1024, replace=False)`.
- **Loop**: 1024 acquisitions, one point at a time. At each step the model is fitted on
  the labelled points, every unlabelled pool point is scored, and the one with the
  highest score gets labelled.
- **Metrics** on the test set at every step: RMSE and MAE of `p.mean`, and the Gaussian
  NLL `0.5 * np.mean(np.log(2 * np.pi * p.total_var) + (y - p.mean) ** 2 / p.total_var)`.
  This is not `p.log_density`, which is the density of the binned distribution.
- **Seeds**: 0 to 19. The tables report mean ± std (`numpy.std`) of the final values
  over 20 seeds for Kin8nm, Airlines and YearPredictionMSD, 19 for NYC Taxi (no seed 5)
  and 16 for California Housing (seeds 0 to 11, 14, 17, 18, 19).

| `--acquisition` | score, with `p = model.predict_uncertainty(X_pool)` |
|---|---|
| `epistemic` | `p.epistemic_var` |
| `total` | `p.total_var` (also with `--model tuned-icl`) |
| `bald` | `p.mutual_information` |
| `epig` | `epig_proxy(p, p_targets)`, with 2028 of the 3000 test inputs as targets |
| `random` | a random pool point |

Seeding: the loop uses `rng = numpy.random.default_rng(seed)`. Its first draw is the
EPIG target set, for every acquisition. `random` then draws from the same generator.

## Datasets

[`examples/paper_datasets.py`](../examples/paper_datasets.py) downloads and processes
the five datasets. It gives exactly the pool and test sets of our runs. Run
`python examples/paper_datasets.py` to check yours.

| dataset | source | processed table | target |
|---|---|---|---|
| California Housing | `sklearn.datasets.fetch_california_housing()` | 20,640 × 8 | median house value |
| Kin8nm | OpenML data id 189 | 8,192 × 8 | `y` |
| NYC Taxi | TLC trip records, `yellow_tripdata_2023-01.parquet` | 50,000 × 7 | trip duration in minutes |
| Airlines | OpenML data id 45047 (`Airlines_DepDelay_1M`, version 6) | 1,000,000 × 5 | `DepDelay`, as stored on OpenML |
| YearPredictionMSD | OpenML data id 44027 (`year`, version 1) | 515,345 × 90 | release year |

- Split: with `order = numpy.random.default_rng(42).permutation(n)`, the pool is rows
  `order[:5000]` and the test set rows `order[5000:8000]`. Everything is cast to float32.
- NYC Taxi is the only dataset we filter: trips of 1 to 120 minutes and at most 100
  miles, with positive distance, fare and passenger count. Then 50,000 trips are sampled
  with `random_state=42`. Features: trip distance, passenger count, pick-up and drop-off
  zone, pick-up hour, day of the week, fare.
- The other datasets are used as they are.

## Preprocessing

`DecICL` and `TunedICL` do the same preprocessing as our evaluation code:

- features are z-scored using the context and all query points of the call together
  (`x_norm="transductive"`, the default);
- targets are standardised with the mean and std of the context;
- query points go through the model 128 at a time (`chunk_size`);
- on a GPU, TabICL's embedding stages run in mixed precision (`use_amp=False` turns it
  off).

## How close you should get

We checked the script against the stored results of the paper runs. The initial labels,
the EPIG targets and the random-acquisition sequences are identical in every run.

For Kin8nm, seed 0, `epistemic`: on a CPU the script starts at RMSE 0.0871 and picks the
same first points as our GPU run (2044, 2569, 1593, 4963). CPU and GPU results differ
from about the fourth digit, which can change a later pick. So compare means over seeds,
not single runs. Our run ended at RMSE 0.0784; the mean over the 20 seeds is the 0.0796
of the paper.

## Bayesian optimisation

The BO and HPO results of the paper use a LogEI acquisition optimised with gradients
(Appendix C.3). That code is not in this release.
[`examples/03_bayesian_optimisation.py`](../examples/03_bayesian_optimisation.py) is a
1-D toy version of the candidate-set loop of Appendix C.2.
