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

Python ≥ 3.10 and PyTorch ≥ 2.2. The weights of both models are in this repository
(44 MB). On first use, the TabICL v2 checkpoint they were fine-tuned from (110 MB) is
downloaded once from the Hugging Face Hub; see [Weights](#weights).

## Quick start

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

p.log_density(y_test)        # log predictive density of each target (negative mean = NLL)
p.quantile([0.05, 0.95])     # predictive quantiles, shape (n_test, 2)
p.mutual_information         # BALD score I(y; f) in nats
p.y_probs, p.f_probs         # bar distributions over y and over the noiseless f, on p.bin_edges
p.embedding                  # query representations (used by the EPIG proxy)
```

## Examples

Each script prints its numbers and writes one figure to `figures/`. The figures and
numbers below are the output of the scripts with their default arguments, on a CPU:
a few seconds for the first two, about ten minutes each for the last two on a single
core (much less on a GPU).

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

The script runs the candidate-set loop of the paper (here 1600 grid candidates, 10
random initial evaluations, 30 steps, 5 runs) with this acquisition, with the
total-uncertainty bound of Tuned-ICL, and with random search:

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

![Active learning on the paper's Synth-1 pool](figures/active_learning.png)

The active-learning loop of the paper on its Synth-1 pool: 1000 unlabelled points with
a quiet centre and noisy edges, and 16 initial labels that leave the middle of the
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
999 × 999 noise transition matrix per query point (about 4 MB each, 128 points at a
time), so it is slower and is best run on a GPU; the default path does not need it.

The raw networks take standardised inputs, with context rows first:

```python
net = load_model("dec-icl")                 # torch.nn.Module in eval mode
out = net(X, y_context)                     # X: (1, n_context + n_query, d), y_context: (1, n_context)
out["pi_f"], out["sigma2"], out["p_y"]      # (1, n_query, 999), (1, n_query), (1, n_query, 999)
```

## Evaluation protocol of the paper

`DecICL` and `TunedICL` apply the preprocessing of the paper's evaluation code, so that
results obtained with them are comparable with ours:

- features are z-scored with the mean and standard deviation of the context and query
  points taken together (`x_norm="transductive"`, the default);
- targets are standardised with the mean and standard deviation of the context;
- query points are processed 128 at a time (`chunk_size`);
- `mean` is the mean of the predictive distribution, `epistemic_var` the variance of the
  latent bar distribution, `aleatoric_var` the output of the noise head;
- on a GPU, TabICL's embedding stages run in mixed precision, as in our runs
  (`use_amp=False` turns it off).

On a CPU, the outputs agree with our research code to a relative difference below 1e-6.

**Active learning** (the loop is in [examples/04_active_learning.py](examples/04_active_learning.py)).
At every step the model is conditioned on the labelled set, with the targets
standardised by that set's mean and standard deviation. Every unlabelled pool point is
scored, the one with the highest score is labelled, and the test RMSE of the predictive
mean is recorded.

| acquisition | score, with `p = model.predict_uncertainty(X_pool)` |
|---|---|
| epistemic | `p.epistemic_var` |
| total | `p.total_var` (Dec-ICL or Tuned-ICL) |
| BALD | `p.mutual_information`, needs `full=True` |
| EPIG | `epig_proxy(p, p_targets)`, needs `full=True`; the targets are a random subset of the test inputs |
| random | a uniformly random pool point |

In our runs on real datasets, the pool and the test set are the first 5000 and the next
3000 rows of one random permutation of the data (`numpy.random.default_rng(42).permutation(n)`).
A run starts from 1024 labels drawn uniformly from the pool with `default_rng(seed)` and
acquires 1024 more. Features go to the model as numbers, without any scaling of our
own; categorical columns (Airlines) are label-encoded.

**Bayesian optimisation** (the loop is in [examples/03_bayesian_optimisation.py](examples/03_bayesian_optimisation.py)).
The search runs over a fixed candidate set: a grid in one dimension, scrambled Sobol
points otherwise. After 10 random initial evaluations, each of 100 steps evaluates the
not-yet-evaluated candidate with the lowest acquisition value, for example
`lower_confidence_bound(p.latent_mean, p.epistemic_var, beta=2)`. Regret is measured at
the evaluated point with the lowest observed value.

## Weights

`decoupled_pfn/weights/dec_icl.pt` (21 MB) and `tuned_icl.pt` (23 MB) hold the tensors
that fine-tuning changed: the last two ICL transformer blocks and the new output heads.
All other weights are those of the public TabICL v2 regression checkpoint
(`tabicl-regressor-v2-20260212.ckpt` in the Hugging Face repository `jingang/TabICL`,
pinned to one revision), which is downloaded to the Hugging Face cache on first use.
The loader checks a SHA-256 fingerprint of the reused weights, and the assembled
networks are bit-identical to our training checkpoints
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
- With the default `x_norm="transductive"`, predictions depend slightly on which query
  points are passed together. Use `x_norm="context"` for point-wise predictions.
- The examples use toy problems. For the experiments of the paper, see the paper.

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
