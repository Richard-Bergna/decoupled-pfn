# Examples

Four small toy problems that show what the two uncertainties are good for. They are not
the experiments of the paper; for those see [paper_protocol.md](paper_protocol.md).

To run them, clone the repository and `pip install -e ".[examples]"`. Each script prints
its numbers and saves its figure to `figures/`. The first two take seconds on a CPU, the
last two about ten minutes each.

## 1. Epistemic vs aleatoric

`python examples/01_uncertainty_decomposition.py`

![Dec-ICL separates epistemic from aleatoric uncertainty; Tuned-ICL reports one total](../figures/uncertainty_decomposition.png)

1-D data with a hole in the middle and noise that grows to the right. Dec-ICL's
epistemic uncertainty is high where there is no data, and its aleatoric uncertainty
follows the true noise. Tuned-ICL gives one total uncertainty that mixes the two.

| average std | where there is data | where there is none |
|---|---|---|
| Dec-ICL epistemic | 0.08 | 0.75 |
| Dec-ICL aleatoric | 0.23 | 0.16 |
| Tuned-ICL total | 0.27 | 0.72 |
| true noise | 0.25 | 0.21 |

## 2. Out-of-distribution detection

`python examples/02_ood_detection.py`

![Epistemic, aleatoric and total uncertainty over a 2-D input space](../figures/ood_detection.png)

Two clusters of training inputs, one quiet and one noisy. Epistemic uncertainty is low
on both and high everywhere else, which is what you want from an OOD score. Total
uncertainty is also high inside the noisy cluster, so it mistakes noisy data for
unfamiliar data.

AUROC, 300 in-distribution against 300 far-away inputs:

| score | all inputs | in-distribution inputs from the noisy cluster only |
|---|---|---|
| Dec-ICL epistemic std | 0.995 | 0.993 |
| Dec-ICL total std | 0.942 | 0.889 |
| Tuned-ICL total std | 0.936 | 0.876 |

```python
model = DecICL(x_norm="context").fit(X_train, y_train)
ood_score = model.predict_uncertainty(X_new).epistemic_std
```

`x_norm="context"` makes the score of a point independent of the other points in the
batch.

## 3. Bayesian optimisation

`python examples/03_bayesian_optimisation.py`

![Bayesian optimisation on a noisy 1-D objective](../figures/bayesian_optimisation.png)

The objective has a quiet minimum at the left edge and a very noisy region around x = 2.
With Dec-ICL the acquisition can use the epistemic uncertainty alone, which ignores the
noise:

```python
p = DecICL().fit(X_evaluated, y_evaluated).predict_uncertainty(X_candidates)
acquisition = lower_confidence_bound(p.latent_mean, p.epistemic_var, beta=2.0)
x_next = X_candidates[acquisition.argmin()]
```

5 runs, each with 10 random initial points and 30 steps:

| strategy | evaluations in the noisy region | final regret (mean) | runs ending at the minimum |
|---|---|---|---|
| Dec-ICL, epistemic LCB | 8% | 0.35 | 4 of 5 |
| Tuned-ICL, total LCB | 31% | 0.63 | 3 of 5 |
| random search | 23% | 1.12 | 1 of 5 |

In two of the five runs Tuned-ICL spent most of its evaluations in the noisy region (63%
and 77%). Dec-ICL never spent more than 23% there. This is five runs on a toy problem,
not a benchmark.

## 4. Active learning

`python examples/04_active_learning.py`

![Active learning on a 1-D toy pool](../figures/active_learning.png)

A pool of 1000 unlabelled points with a quiet centre and noisy edges. The 16 initial
labels leave the middle of the input range empty. At each step the point with the
highest score gets labelled:

```python
model = DecICL()
for _ in range(n_queries):
    model.fit(X_pool[labelled], y_pool[labelled])               # no training
    scores = model.predict_uncertainty(X_pool[unlabelled]).epistemic_var
    labelled.append(unlabelled.pop(int(scores.argmax())))
```

Test RMSE against the noiseless function, mean of 5 runs. All start at 0.65. The noisy
edges hold 45% of the pool.

| strategy | after 10 queries | 20 | 30 | 40 | queries at the noisy edges |
|---|---|---|---|---|---|
| Dec-ICL, epistemic variance | 0.395 | 0.290 | 0.261 | 0.262 | 74% |
| Tuned-ICL, total variance | 0.422 | 0.343 | 0.316 | 0.285 | 82% |
| random | 0.468 | 0.384 | 0.318 | 0.265 | 43% |

Epistemic sampling gets to a low error with fewer labels. By 40 queries random sampling
has caught up on this small pool.

Other acquisitions: `--acquisitions epistemic tuned-total total bald epig random`. BALD
and EPIG are slow on a CPU.
