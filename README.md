# Decoupled PFNs

Weights and code for **Dec-ICL** and **Tuned-ICL**, the models from

> **Decoupled PFNs: Identifiable Epistemic-Aleatoric Decomposition via Structured Synthetic Priors**<br>
> Richard Bergna, Stefan Depeweg, José Miguel Hernández-Lobato. [arXiv:2605.06413](https://arxiv.org/abs/2605.06413)

Dec-ICL is a pretrained regressor. Give it training data and test points, and it returns
a prediction with two uncertainties:

- **epistemic**: what the model doesn't know. More data reduces it.
- **aleatoric**: noise in the data. More data doesn't.

No training, no hyperparameters.

![Dec-ICL's two uncertainties as training points arrive](figures/quickstart.gif)

## Install

```bash
pip install git+https://github.com/Richard-Bergna/decoupled-pfn.git
```

Needs Python 3.10+ and PyTorch 2.6+. The first call downloads the TabICL checkpoint the
models are built on (110 MB).

## Quick start

```python
from decoupled_pfn import DecICL

model = DecICL().fit(X_train, y_train)    # no training, this just stores the data
p = model.predict_uncertainty(X_test)

p.mean             # prediction
p.epistemic_std    # what the model doesn't know
p.aleatoric_std    # noise in the data
p.total_std        # both combined
```

`X` is an `(n, d)` array of numerical features and `y` an `(n,)` array. `TunedICL` is the
baseline from the paper: same interface, total uncertainty only.

A complete example on toy data (the plot needs matplotlib):

```python
import numpy as np
import matplotlib.pyplot as plt
from decoupled_pfn import DecICL
from decoupled_pfn.toy import gap_regression

toy = gap_regression()               # 1-D toy data: a hole in the middle, more noise on the right
x = np.linspace(-5.5, 5.5, 300)
p = DecICL().fit(toy.X, toy.y).predict_uncertainty(x[:, None])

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

![Output of the code above](figures/quickstart.png)

## Example: epistemic vs aleatoric uncertainty

The same toy data, with Dec-ICL next to the Tuned-ICL baseline:

![Dec-ICL separates epistemic from aleatoric uncertainty; Tuned-ICL reports one total](figures/uncertainty_decomposition.png)

Dec-ICL's epistemic uncertainty is high where there is no data, and its aleatoric
uncertainty follows the true noise. Tuned-ICL has one total uncertainty that mixes the
two.

```python
import numpy as np
from decoupled_pfn import DecICL, TunedICL
from decoupled_pfn.toy import gap_regression

toy = gap_regression()
x = np.linspace(-5.5, 5.5, 331)[:, None]

dec = DecICL().fit(toy.X, toy.y).predict_uncertainty(x)
tuned = TunedICL().fit(toy.X, toy.y).predict_uncertainty(x)

dec.epistemic_std, dec.aleatoric_std    # Dec-ICL: two separate uncertainties (bottom left)
tuned.total_std                         # Tuned-ICL: one total uncertainty (bottom right)
```

The full plotting code is in
[examples/01_uncertainty_decomposition.py](examples/01_uncertainty_decomposition.py).

## More

- [Tutorial notebook](examples/tutorial.ipynb): start here.
- [Examples](docs/examples.md): out-of-distribution detection, Bayesian optimisation, active learning.
- [API](docs/api.md): all outputs, the raw models, offline use, limitations.
- [Reproducing the paper](docs/paper_protocol.md): the active-learning protocol and its datasets.

## Citation

```bibtex
@article{bergna2026decoupled,
  title   = {Decoupled PFNs: Identifiable Epistemic-Aleatoric Decomposition via Structured Synthetic Priors},
  author  = {Bergna, Richard and Depeweg, Stefan and Hern{\'a}ndez-Lobato, Jos{\'e} Miguel},
  journal = {arXiv preprint arXiv:2605.06413},
  year    = {2026}
}
```

## Licence

BSD 3-Clause, see [LICENSE](LICENSE). The models are fine-tuned from
[TabICL](https://github.com/soda-inria/tabicl) and use its code, so please cite TabICL
too. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
