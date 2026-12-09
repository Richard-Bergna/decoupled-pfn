# Decoupled PFNs

Pretrained **Dec-ICL** and **Tuned-ICL** models, with a small API, from

> **Decoupled PFNs: Identifiable Epistemic-Aleatoric Decomposition via Structured Synthetic Priors**<br>
> Richard Bergna, Stefan Depeweg, José Miguel Hernández-Lobato — [arXiv:2605.06413](https://arxiv.org/abs/2605.06413)

Dec-ICL is an in-context regressor. Give it a training set and some query points; one
forward pass returns a prediction with **two separate uncertainties**:

- **epistemic**: uncertainty about the function itself, which more data would reduce;
- **aleatoric**: the observation noise, which more data would not.

There is no training step and there are no hyperparameters.

![Dec-ICL separates epistemic from aleatoric uncertainty; Tuned-ICL reports one total](figures/uncertainty_decomposition.png)

*A 1-D problem with a hole in the data and noise that grows to the right. Dec-ICL's
epistemic uncertainty is large where there is no data, and its aleatoric uncertainty
follows the true noise level. Tuned-ICL, the single-head baseline of the paper, reports
one total uncertainty that mixes the two.
([examples/01_uncertainty_decomposition.py](examples/01_uncertainty_decomposition.py))*

## Install

```bash
pip install git+https://github.com/Richard-Bergna/decoupled-pfn.git
```

or, to run the examples and tests:

```bash
git clone https://github.com/Richard-Bergna/decoupled-pfn.git
cd decoupled-pfn
pip install -e ".[examples]"
```

Python ≥ 3.10 and PyTorch ≥ 2.6. The weights of both models are in this repository
(44 MB). On first use, the TabICL v2 checkpoint they were fine-tuned from (110 MB) is
downloaded once from the Hugging Face Hub; see [Weights](#weights).

## Quick start

The model needs no plotting library; the plot below needs matplotlib
(`pip install matplotlib`).

```python
import numpy as np
import matplotlib.pyplot as plt
from decoupled_pfn import DecICL
from decoupled_pfn.toy import gap_regression

toy = gap_regression()                       # 1-D data: a hole in the middle, noise that grows to the right
x = np.linspace(-5.5, 5.5, 300)

model = DecICL().fit(toy.X, toy.y)           # no training: the data become the model's context
p = model.predict_uncertainty(x[:, None])    # forward passes only

fig, (top, bottom) = plt.subplots(2, sharex=True, figsize=(8, 5))
top.scatter(toy.X[:, 0], toy.y, s=6, color="gray", label="training data")
top.plot(x, p.mean, color="black", label="prediction")
top.fill_between(x, p.mean - 2 * p.total_std, p.mean + 2 * p.total_std, color="#00b894", alpha=0.3, label="± 2 total std")
bottom.plot(x, p.epistemic_std, color="#257de0", label="epistemic std: what the model does not know")
bottom.plot(x, p.aleatoric_std, color="#f47230", label="aleatoric std: the noise in the data")
top.legend()
bottom.legend(loc="upper center")
bottom.set_xlabel("x")
plt.show()
```

![The figure produced by the code above](figures/quickstart.png)

This is the figure the code produces, in a few seconds on a CPU. The epistemic
uncertainty is high in the hole and outside the data. The aleatoric uncertainty follows
the noise level, which grows to the right.

![Animation: the same problem while the training points arrive](figures/quickstart.gif)

*The same problem while the training points arrive, and then with 30 more points in the
hole. Each frame is a new `fit` and prediction on the points shown. The epistemic
uncertainty falls wherever data arrive; the aleatoric uncertainty settles on the true
noise level where there are data.
([scripts/make_animation.py](scripts/make_animation.py))*

**New here? Start with the notebook [examples/tutorial.ipynb](examples/tutorial.ipynb).**
It goes through the same steps slowly, shows what changes when data are added, and why
the split matters when you choose where to measure next. It is stored with its outputs,
so you can read it on GitHub without running anything.

On your own data, `X` is an `(n, d)` array of numerical features and `y` an `(n,)` array:

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from decoupled_pfn import DecICL

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

model = DecICL().fit(X_train, y_train)      # no training: this stores the context set
p = model.predict_uncertainty(X_test)       # one forward pass

p.mean            # predictions, shape (n_test,)
p.epistemic_std   # uncertainty about the function itself: more data would reduce it
p.aleatoric_std   # observation noise: more data would not
p.total_std       # sqrt(epistemic_var + aleatoric_var)
```

`TunedICL` has the same interface and returns `mean` and `total_std` only. Both follow
the scikit-learn estimator conventions (`fit`, `predict`, `score`, `get_params`), run on
GPU when one is available (`DecICL(device="cpu")` to force the CPU), and take numerical
features without missing values.

`predict_uncertainty(X, full=True)` adds the full predictive distributions:

```python
p = model.predict_uncertainty(X_test, full=True)

p.log_density(y_test)        # log density of each target under the binned predictive distribution
p.quantile([0.05, 0.95])     # predictive quantiles, shape (n_test, 2)
p.mutual_information         # BALD score I(y; f) in nats
p.y_probs, p.f_probs         # bar distributions over y and over the noiseless f, on p.bin_edges
p.embedding                  # query representations (used by the EPIG proxy)
```

## Examples

Examples 1 to 4 use toy problems with known ground truth, each built to show one thing.
They are illustrations, not experiments of the paper; for those, see
[Evaluation protocol of the paper](#evaluation-protocol-of-the-paper). Each script
prints its numbers and writes one figure to `figures/`. The figures and numbers below are the
output of the scripts with their default arguments, on a CPU: under half a minute each
for the first two, about ten minutes each for the last two on a single core (much less
on a GPU).

### 1. Epistemic and aleatoric uncertainty

`python examples/01_uncertainty_decomposition.py` — the figure at the top. Standard
deviations averaged over the inputs with and without training data nearby:

| | where there is data | where there is none |
|---|---|---|
| Dec-ICL epistemic std | 0.08 | 0.75 |
| Dec-ICL aleatoric std | 0.23 | 0.16 |
| Tuned-ICL total std | 0.27 | 0.72 |
| true noise std | 0.25 | 0.21 |

Where there is data, Dec-ICL's aleatoric std is within 0.04 of the true noise std on
average (0.27 at worst, at the edge of the data).

### 2. Out-of-distribution detection

`python examples/02_ood_detection.py`

![Epistemic, aleatoric and total uncertainty over a 2-D input space](figures/ood_detection.png)

The training inputs form two clusters, one with quiet and one with noisy targets. A good
out-of-distribution score is low on both clusters and high everywhere else. Epistemic
uncertainty behaves like that. Total uncertainty is also raised inside the noisy
cluster, so it confuses noisy training regions with unfamiliar ones.

AUROC for separating 300 fresh in-distribution inputs from 300 far-away inputs:

| score | all inputs | in-distribution inputs from the noisy cluster only |
|---|---|---|
| Dec-ICL epistemic std | 0.995 | 0.993 |
| Dec-ICL total std | 0.942 | 0.889 |
| Tuned-ICL total std | 0.936 | 0.876 |

```python
model = DecICL(x_norm="context").fit(X_train, y_train)
ood_score = model.predict_uncertainty(X_new).epistemic_std
```

(`x_norm="context"` scales the features with training statistics only, so the score of
a point does not depend on which other points are scored with it.)

### 3. Bayesian optimisation

`python examples/03_bayesian_optimisation.py`

![Bayesian optimisation on a noisy 1-D objective](figures/bayesian_optimisation.png)

The objective has a quiet global minimum at the left edge and a region around x = 2
where the observations are very noisy. With Dec-ICL, the acquisition function can use
the epistemic uncertainty alone, which does not react to observation noise:

```python
p = DecICL().fit(X_evaluated, y_evaluated).predict_uncertainty(X_candidates)
acquisition = lower_confidence_bound(p.latent_mean, p.epistemic_var, beta=2.0)
x_next = X_candidates[acquisition.argmin()]
```

The script runs a candidate-set loop (1600 grid candidates, 10 random initial
evaluations, 30 steps, 5 runs) with this acquisition, with the total-uncertainty bound
of Tuned-ICL, and with random search:

| strategy | evaluations in the noisy region | final regret (mean) | runs ending at the minimum |
|---|---|---|---|
| Dec-ICL, epistemic LCB | 8% | 0.35 | 4 of 5 |
| Tuned-ICL, total LCB | 31% | 0.63 | 3 of 5 |
| random search | 23% | 1.12 | 1 of 5 |

Both model-based strategies concentrate on the minimum. In two of the five runs the
total-uncertainty bound moved most of its evaluations (63% and 77%) into the noisy
region; the epistemic bound stayed at 23% or less in every run. Regret is measured at
the evaluated point with the lowest *observed* value, so one very low noisy observation
can decide a run: in one of the five, such an observation is already in the initial
design shared by all three strategies, and none of them recovers. Five runs on a toy
problem are an illustration, not a benchmark.

### 4. Active learning

`python examples/04_active_learning.py`

![Active learning on a 1-D toy pool](figures/active_learning.png)

Pool-based active learning on a 1-D toy pool (`toy.synth1`, a diagnostic problem from
our research code, not one of the paper's datasets): 1000 unlabelled points
with a quiet centre and noisy edges, and 16 initial labels that leave the middle of the
input range empty. At each step the model is conditioned on the labelled set and the
pool point with the highest score is labelled:

```python
model = DecICL()
for _ in range(n_queries):
    model.fit(X_pool[labelled], y_pool[labelled])               # re-condition; no training
    scores = model.predict_uncertainty(X_pool[unlabelled]).epistemic_var
    labelled.append(unlabelled.pop(int(scores.argmax())))
```

Test RMSE against the noiseless function, mean of 5 runs (all start at 0.65):

| strategy | after 10 queries | 20 | 30 | 40 | queries at the noisy edges |
|---|---|---|---|---|---|
| Dec-ICL, epistemic variance | 0.395 | 0.290 | 0.261 | 0.262 | 74% |
| Tuned-ICL, total variance | 0.422 | 0.343 | 0.316 | 0.285 | 82% |
| random | 0.468 | 0.384 | 0.318 | 0.265 | 43% |

Epistemic sampling reaches a low error with fewer labels; by 40 queries random sampling
has caught up on this small pool. Single runs vary (thin lines in the figure). Both
uncertainty-based strategies put most of their queries at the noisy edges, which hold
45% of the pool. The other acquisitions of the paper are available with
`--acquisitions epistemic tuned-total total bald epig random`; BALD and EPIG need the
full predictive distributions and are best run on a GPU.

## API

| | |
|---|---|
| `DecICL(device=None, x_norm="transductive", chunk_size=128, use_amp=None)` | Dec-ICL regressor |
| `TunedICL(...)` | Tuned-ICL regressor, same arguments |
| `.fit(X, y)` | store the context set (`X`: `(n, d)` floats, `y`: `(n,)`) |
| `.predict(X)` | predictive mean |
| `.predict_uncertainty(X, full=False)` | a `Prediction` (below) |
| `load_model("dec-icl" \| "tuned-icl", device=None)` | the underlying `torch.nn.Module` |
| `decoupled_pfn.acquisition` | `lower_confidence_bound`, `expected_improvement`, `epig_proxy` |
| `decoupled_pfn.toy` | the toy problems of the examples |

Fields of `Prediction`, all NumPy arrays in the units of `y`:

| field | Dec-ICL | Tuned-ICL | meaning |
|---|---|---|---|
| `mean` | ✓ | ✓ | predictive mean of a noisy observation `y` |
| `total_var`, `total_std` | ✓ | ✓ | total predictive variance |
| `latent_mean` | ✓ | | posterior mean of the noiseless function value `f(x)` |
| `epistemic_var`, `epistemic_std` | ✓ | | variance of the posterior over `f(x)` |
| `aleatoric_var`, `aleatoric_std` | ✓ | | observation-noise variance `σ²(x)` |
| `mutual_information` | `full=True` | | BALD score `I(y; f)` in nats |
| `y_probs`, `bin_edges` | `full=True` | `full=True` | predictive bar distribution of `y` (999 bins) |
| `f_probs` | `full=True` | | bar distribution of `f(x)` |
| `embedding` | `full=True` | `full=True` | L2-normalised query representations |
| `log_density(y)`, `quantile(q)` | `full=True` | `full=True` | log predictive density, quantiles |

For Dec-ICL, `total_var = epistemic_var + aleatoric_var`. `full=True` builds a
999 × 999 noise transition matrix per query point (about 4 MB each). A chunk of 128
points needs about 2 GB of working memory, so lower `chunk_size` if memory is short. It
is slower and is best run on a GPU; the default path does not need it.

The raw networks take standardised inputs, with context rows first:

```python
net = load_model("dec-icl")                 # torch.nn.Module in eval mode
out = net(X, y_context)                     # X: (1, n_context + n_query, d), y_context: (1, n_context)
out["pi_f"], out["sigma2"], out["p_y"]      # (1, n_query, 999), (1, n_query), (1, n_query, 999)
```

## Evaluation protocol of the paper

`DecICL` and `TunedICL` apply the preprocessing of the paper's evaluation code, so that
results obtained with them are comparable with ours:

- features are z-scored with the mean and standard deviation of the context and all
  query points of one call taken together (`x_norm="transductive"`, the default);
- targets are standardised with the mean and standard deviation of the context;
- query points are processed 128 at a time (`chunk_size`);
- `mean` is the mean of the predictive distribution, `epistemic_var` the variance of the
  latent bar distribution, `aleatoric_var` the output of the noise head;
- on a GPU, TabICL's embedding stages run in mixed precision, as in our runs
  (`use_amp=False` turns it off).

On a CPU, the outputs agree with our research code to a relative difference below 1e-6
for float64 inputs, and to about 1e-5 for float32 inputs (round-off in the feature
scaling, which the research code does in float32).

### Active learning

Section 5.3 and Appendix G of the paper.
[examples/05_paper_active_learning.py](examples/05_paper_active_learning.py) runs the
protocol; its defaults are the settings of the paper:

```bash
python examples/05_paper_active_learning.py --dataset kin8nm --acquisition epistemic --seed 0 --out run.csv
```

One run is one dataset, acquisition and seed. It conditions the model 1025 times and
scores the pool 1024 times, which takes about a minute per step on a single CPU core, so
use a GPU. The CSV gets one row per step as the run goes, so a run that is stopped keeps
its results. For a quick look on a CPU, add
`--initial 64 --queries 10 --pool-size 500 --test-size 500`.

- **Pool and test set.** 5000 and 3000 points per dataset, the same for all seeds and
  methods (see the datasets below).
- **Initial labels.** 1024 pool points,
  `numpy.random.default_rng(seed).choice(5000, size=1024, replace=False)`, the same for
  all methods.
- **Loop.** 1024 acquisitions, one point at a time. At every step the model is
  conditioned on the labelled set, with the targets standardised by that set's mean and
  standard deviation. Every unlabelled pool point is scored and the one with the highest
  score is labelled.
- **Metrics**, on the test set after every step: the RMSE and MAE of `p.mean`, and the
  Gaussian negative log-likelihood
  `0.5 * np.mean(np.log(2 * np.pi * p.total_var) + (y - p.mean) ** 2 / p.total_var)`.
  `p.log_density` is a different quantity, the density of the binned predictive
  distribution.
- **Seeds.** 0 to 19. The paper's tables give the mean and standard deviation
  (`numpy.std`) of the final values over 20 seeds for Kin8nm, Airlines and
  YearPredictionMSD, 19 for NYC Taxi (all but seed 5) and 16 for California Housing
  (seeds 0 to 11, 14, 17, 18 and 19).

| `--acquisition` | score, with `p = model.predict_uncertainty(X_pool)` |
|---|---|
| `epistemic` | `p.epistemic_var` |
| `total` | `p.total_var` (Dec-ICL, or Tuned-ICL with `--model tuned-icl`) |
| `bald` | `p.mutual_information`, needs `full=True` |
| `epig` | `epig_proxy(p, p_targets)`, needs `full=True`; the targets are 2028 of the 3000 test inputs |
| `random` | a uniformly random pool point |

The loop has its own generator, `rng = numpy.random.default_rng(seed)`. Its first draw
is the EPIG target set, `rng.choice(3000, 2028, replace=False)`, made for every
acquisition; the random acquisition then uses `rng.choice(remaining)`, with `remaining`
the sorted indices of the unlabelled pool points.

**How the script was checked.** In the results stored by our paper runs, the initial
labels and EPIG targets of all 475 runs, and the complete acquisition sequences of the
95 random runs, are the ones this script produces. With a model in the loop it selects
the same points as our research code, step for step (all five acquisitions, on a reduced
problem, on a CPU). Our runs were made on a GPU with mixed precision; on a CPU the
results differ from them in about the fourth significant digit. For Kin8nm, seed 0,
`epistemic`: the script on a CPU starts at a test RMSE of 0.0871 and a Gaussian NLL of
-1.083, our GPU run at 0.0871 and -1.082, and the first four acquisitions are the same
pool points (2044, 2569, 1593, 4963). Differences of that size can change a later
acquisition, so compare means over seeds rather than single trajectories. Our run ended
at an RMSE of 0.0784; the mean over the 20 seeds is the 0.0796 of the paper.

**Datasets.** [examples/paper_datasets.py](examples/paper_datasets.py) downloads and
processes the five tables as in our runs. Run on today's sources, it reproduces our pool
and test sets exactly, and `python examples/paper_datasets.py` prints check values to
compare with.

| dataset | source | processed table | target |
|---|---|---|---|
| California Housing | `sklearn.datasets.fetch_california_housing()` | 20,640 × 8 | median house value |
| Kin8nm | OpenML data id 189 | 8,192 × 8 | `y` |
| NYC Taxi | TLC trip records, `yellow_tripdata_2023-01.parquet` | 50,000 × 7 | trip duration in minutes |
| Airlines | OpenML data id 45047 (`Airlines_DepDelay_1M`, version 6) | 1,000,000 × 5 | `DepDelay`, as stored on OpenML |
| YearPredictionMSD | OpenML data id 44027 (`year`, version 1) | 515,345 × 90 | release year |

- The pool is rows `order[:5000]` and the test set rows `order[5000:8000]` of
  `order = numpy.random.default_rng(42).permutation(n)`, where `n` is the number of rows
  of the processed table. Features and targets are cast to float32. (Checked with
  NumPy 1.26. If a NumPy version ever orders the rows differently, the check values
  will say so.)
- NYC Taxi is the only table we filter: trips of 1 to 120 minutes and at most 100 miles,
  with a positive distance, fare and passenger count. The features are trip distance,
  passenger count, pick-up and drop-off zone, pick-up hour, day of the week and fare.
  50,000 trips are sampled with `random_state=42`.
- The other tables are used as they come. Nothing is scaled before the model's own
  preprocessing (above).

### Bayesian optimisation

The BO and HPO results in the main text of the paper use a log-expected-improvement
acquisition that is optimised with gradients (Appendix C.3 of the paper). **That
optimiser is not part of this release.**

What is here is a one-dimensional version of the candidate-set loop of Appendix C.2,
which the paper uses for its Thompson-sampling and confidence-bound ablations:
[examples/03_bayesian_optimisation.py](examples/03_bayesian_optimisation.py). The
search runs over a fixed grid of candidates. After 10 random initial evaluations, each
step evaluates the not-yet-evaluated candidate with the lowest acquisition value, for
example `lower_confidence_bound(p.latent_mean, p.epistemic_var, beta=2)`. Regret is
measured at the evaluated point with the lowest observed value. The script runs 30 steps
on a toy objective by default (`--steps 100` gives the length of the paper's runs).
Candidate sets for more than one dimension (scrambled Sobol points in our runs) and the
Thompson-sampling score are not included.

## Weights

`decoupled_pfn/weights/dec_icl.pt` (21 MB) and `tuned_icl.pt` (23 MB) hold the tensors
that fine-tuning changed: the last two ICL transformer blocks and the new output heads.
All other weights are those of the public TabICL v2 regression checkpoint
(`tabicl-regressor-v2-20260212.ckpt` in the Hugging Face repository `jingang/TabICL`,
pinned to one revision), which is downloaded to the Hugging Face cache on first use.
The loader checks the SHA-256 of that file before reading it and a fingerprint of the
reused weights afterwards, and the assembled networks are bit-identical to our training
checkpoints
([scripts/make_release_weights.py](scripts/make_release_weights.py) builds the files
and checks this).

On a machine without internet access, either run this once where there is access and
the same home directory or cache:

```bash
python -c "from decoupled_pfn import load_model; load_model('dec-icl', 'cpu')"
```

or copy the TabICL checkpoint over and pass `base_checkpoint_path="/path/to/tabicl-regressor-v2-20260212.ckpt"`
to `DecICL`, `TunedICL` or `load_model`.

Tested with `tabicl` 2.0.3, 2.1.1, 2.2.0 and 2.2.1 (identical outputs). The TabPFN-based
models of the paper are not part of this release.

## Limitations

- Numerical features only, no missing values: encode categorical features and impute
  first.
- Targets are modelled on 999 bins spanning ±8 context standard deviations around the
  context mean.
- With the default `x_norm="transductive"`, predictions depend on which query points
  are passed together: slightly for queries that resemble the data, noticeably if the
  batch contains a far-away point, because one extreme row changes the feature scaling
  for all. Use `x_norm="context"` for point-wise predictions.
- Examples 1 to 4 use toy problems. Of the paper's experiments, this release covers the
  active-learning protocol. The Bayesian-optimisation and HPO experiments, the training
  code and the TabPFN-based models are not part of it.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Citation

```bibtex
@article{bergna2026decoupled,
  title   = {Decoupled PFNs: Identifiable Epistemic-Aleatoric Decomposition via Structured Synthetic Priors},
  author  = {Bergna, Richard and Depeweg, Stefan and Hern{\'a}ndez-Lobato, Jos{\'e} Miguel},
  journal = {arXiv preprint arXiv:2605.06413},
  year    = {2026}
}
```

## Licence and acknowledgements

BSD 3-Clause, see [LICENSE](LICENSE). Both models are fine-tuned from
[TabICL](https://github.com/soda-inria/tabicl) (Qu, Holzmüller, Varoquaux and Le Morvan;
BSD 3-Clause) and use its implementation; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). If you use these models, please cite
TabICL as well.
