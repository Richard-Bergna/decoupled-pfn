# API

## Models

```python
from decoupled_pfn import DecICL, TunedICL

model = DecICL().fit(X_train, y_train)
p = model.predict_uncertainty(X_test)
```

Both models follow the scikit-learn conventions (`fit`, `predict`, `score`,
`get_params`) and use a GPU if there is one (`DecICL(device="cpu")` forces the CPU).

| | |
|---|---|
| `DecICL(device=None, x_norm="transductive", chunk_size=128, use_amp=None)` | Dec-ICL |
| `TunedICL(...)` | Tuned-ICL, same arguments |
| `.fit(X, y)` | store the training data (`X`: `(n, d)`, `y`: `(n,)`) |
| `.predict(X)` | mean prediction |
| `.predict_uncertainty(X, full=False)` | a `Prediction`, see below |
| `load_model("dec-icl" \| "tuned-icl", device=None)` | the underlying `torch.nn.Module` |
| `decoupled_pfn.acquisition` | `lower_confidence_bound`, `expected_improvement`, `epig_proxy` |
| `decoupled_pfn.toy` | the toy problems used in the examples |

## What a prediction contains

All fields are NumPy arrays in the units of `y`.

| field | Dec-ICL | Tuned-ICL | meaning |
|---|---|---|---|
| `mean` | ✓ | ✓ | predictive mean of a noisy observation `y` |
| `total_var`, `total_std` | ✓ | ✓ | total predictive variance |
| `latent_mean` | ✓ | | posterior mean of the noiseless function value `f(x)` |
| `epistemic_var`, `epistemic_std` | ✓ | | variance of the posterior over `f(x)` |
| `aleatoric_var`, `aleatoric_std` | ✓ | | observation-noise variance `σ²(x)` |
| `mutual_information` | `full=True` | | BALD score `I(y; f)` in nats |
| `y_probs`, `bin_edges` | `full=True` | `full=True` | predictive distribution of `y` on 999 bins |
| `f_probs` | `full=True` | | distribution of `f(x)` on the same bins |
| `embedding` | `full=True` | `full=True` | L2-normalised query representations |
| `log_density(y)`, `quantile(q)` | `full=True` | `full=True` | log predictive density, quantiles |

For Dec-ICL, `total_var = epistemic_var + aleatoric_var`.

`full=True` gives the whole predictive distribution:

```python
p = model.predict_uncertainty(X_test, full=True)

p.quantile([0.05, 0.95])     # shape (n_test, 2)
p.log_density(y_test)        # log density of each target
p.mutual_information         # BALD score
p.y_probs, p.f_probs         # distributions over y and over the noiseless f, on p.bin_edges
p.embedding                  # query representations (used by the EPIG proxy)
```

It is slower and needs about 2 GB of memory per chunk of 128 points. Lower `chunk_size`
if that is too much.

## Raw models

```python
net = load_model("dec-icl")                 # torch.nn.Module in eval mode
out = net(X, y_context)                     # X: (1, n_context + n_query, d), y_context: (1, n_context)
out["pi_f"], out["sigma2"], out["p_y"]      # (1, n_query, 999), (1, n_query), (1, n_query, 999)
```

Inputs must be standardised, with the context rows first.

## Weights

`decoupled_pfn/weights/` holds the weights that fine-tuning changed: the last two
transformer blocks and the output heads, about 20 MB per model. The rest comes from the
public TabICL v2 checkpoint (`tabicl-regressor-v2-20260212.ckpt` from `jingang/TabICL`
on Hugging Face). It is downloaded on first use and checked against its SHA-256.
[`scripts/make_release_weights.py`](../scripts/make_release_weights.py) shows how the
weight files were made.

No internet on the machine? Either run this once on a machine that shares its cache:

```bash
python -c "from decoupled_pfn import load_model; load_model('dec-icl', 'cpu')"
```

or copy the TabICL checkpoint over and pass
`base_checkpoint_path="/path/to/tabicl-regressor-v2-20260212.ckpt"` to `DecICL`,
`TunedICL` or `load_model`.

Tested with `tabicl` 2.0.3, 2.1.1, 2.2.0 and 2.2.1.

## Limitations

- Numerical features only, no missing values. Encode categories and impute first.
- Targets are modelled on 999 bins covering ±8 standard deviations around the mean of
  the training targets.
- By default the features are scaled using training and query points together. So a
  prediction depends a little on what else is in the batch, and noticeably if the batch
  contains an extreme outlier. Use `x_norm="context"` to avoid this.
- Not included: the TabPFN-based models, the BO/HPO experiments and the training code.

## Tests

```bash
pip install -e ".[dev]"
pytest
```
