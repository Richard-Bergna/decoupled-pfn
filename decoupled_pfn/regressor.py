"""scikit-learn style interface to Dec-ICL and Tuned-ICL.

These are in-context learners: ``fit`` only stores the training set (the
"context"); every ``predict*`` call is a forward pass of the pretrained network
on context + query points. No gradient steps, no hyperparameters.

Preprocessing follows the paper's evaluation code:

* features are z-scored with the statistics of *context and query points
  together* (``x_norm="transductive"``, as in the synthetic tasks the models
  were fine-tuned on), or of the context only (``x_norm="context"``);
* targets are standardised with the context mean and standard deviation;
* queries are processed in chunks of ``chunk_size`` (128 in the paper).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin

from .loading import load_model

__all__ = ["DecICL", "TunedICL", "Prediction"]


@dataclass(frozen=True)
class Prediction:
    """Predictive summary for ``n`` query points, in the units of ``y``.

    Variances add up: ``total_var = epistemic_var + aleatoric_var`` for Dec-ICL.
    Tuned-ICL has a single predictive distribution, so only ``mean`` and
    ``total_var`` are set and the decomposition fields are ``None``.

    The fields in the second group are filled only by ``predict_uncertainty(X, full=True)``.
    """

    #: Predictive mean of a noisy observation ``y``, shape (n,).
    mean: np.ndarray
    #: Total predictive variance, shape (n,).
    total_var: np.ndarray
    #: Posterior mean of the noiseless function value ``f(x)`` (Dec-ICL).
    latent_mean: Optional[np.ndarray] = None
    #: Variance of the posterior over ``f(x)``: what more data would reduce (Dec-ICL).
    epistemic_var: Optional[np.ndarray] = None
    #: Observation-noise variance ``sigma^2(x)``: irreducible (Dec-ICL).
    aleatoric_var: Optional[np.ndarray] = None

    #: Mutual information I(y; f | x, data) in nats, the BALD score (Dec-ICL).
    mutual_information: Optional[np.ndarray] = None
    #: Predictive probability of each bin for ``y``, shape (n, n_bins).
    y_probs: Optional[np.ndarray] = None
    #: Posterior probability of each bin for ``f``, shape (n, n_bins) (Dec-ICL).
    f_probs: Optional[np.ndarray] = None
    #: Bin edges in the units of ``y``, shape (n_bins + 1,).
    bin_edges: Optional[np.ndarray] = None
    #: L2-normalised query representations, shape (n, d_model).
    embedding: Optional[np.ndarray] = None

    @property
    def total_std(self) -> np.ndarray:
        return np.sqrt(self.total_var)

    @property
    def epistemic_std(self) -> Optional[np.ndarray]:
        return None if self.epistemic_var is None else np.sqrt(self.epistemic_var)

    @property
    def aleatoric_std(self) -> Optional[np.ndarray]:
        return None if self.aleatoric_var is None else np.sqrt(self.aleatoric_var)

    def _need_distribution(self) -> None:
        if self.y_probs is None:
            raise ValueError("This needs the full predictive distribution: use predict_uncertainty(X, full=True).")

    def log_density(self, y) -> np.ndarray:
        """Log predictive density of observed targets ``y`` (shape (n,)) under the bar distribution.

        The density is piecewise constant (bin probability / bin width); targets
        beyond the outermost edges are scored with the outermost bin.
        ``-log_density(y).mean()`` is the binned negative log-likelihood.
        """
        self._need_distribution()
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if y.shape[0] != self.y_probs.shape[0]:
            raise ValueError(f"y has {y.shape[0]} entries, expected {self.y_probs.shape[0]}.")
        idx = np.clip(np.searchsorted(self.bin_edges, y, side="right") - 1, 0, self.y_probs.shape[1] - 1)
        prob = self.y_probs[np.arange(y.shape[0]), idx].astype(np.float64)
        return np.log(np.maximum(prob, 1e-300)) - np.log(np.diff(self.bin_edges)[idx])

    def quantile(self, q) -> np.ndarray:
        """Predictive quantiles of ``y``; ``q`` scalar or (m,) in (0, 1). Returns (n,) or (n, m).

        Uses the bar distribution with probability spread uniformly inside each bin.
        """
        self._need_distribution()
        levels = np.atleast_1d(np.asarray(q, dtype=np.float64))
        if np.any((levels <= 0) | (levels >= 1)):
            raise ValueError("Quantile levels must lie strictly between 0 and 1.")
        probs = self.y_probs.astype(np.float64)
        cdf = np.concatenate([np.zeros((probs.shape[0], 1)), np.cumsum(probs, axis=1)], axis=1)
        cdf /= cdf[:, -1:]
        out = np.stack([np.interp(levels, row, self.bin_edges) for row in cdf])
        return out[:, 0] if np.ndim(q) == 0 else out


class _ICLRegressor(RegressorMixin, BaseEstimator):
    """Shared fit / predict machinery."""

    _model_name: str = ""

    def __init__(
        self,
        device=None,
        x_norm: str = "transductive",
        chunk_size: int = 128,
        use_amp: Optional[bool] = None,
        checkpoint_path=None,
        base_checkpoint_path=None,
    ):
        self.device = device
        self.x_norm = x_norm
        self.chunk_size = chunk_size
        self.use_amp = use_amp
        self.checkpoint_path = checkpoint_path
        self.base_checkpoint_path = base_checkpoint_path

    # ------------------------------------------------------------------ data
    @staticmethod
    def _as_2d(X, name: str) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)  # a 1-D array is one feature
        if X.ndim != 2:
            raise ValueError(f"{name} must be 2-D (n_samples, n_features); got shape {X.shape}.")
        if not np.isfinite(X).all():
            raise ValueError(
                f"{name} contains NaN or infinite values. The models take numerical features only: "
                "impute missing values and encode categorical features first."
            )
        return X

    def fit(self, X, y):
        """Store the context set ``(X, y)``. No training happens.

        X : (n, d) numerical features (a 1-D array is treated as a single feature).
        y : (n,) real-valued targets.
        """
        if self.x_norm not in ("transductive", "context"):
            raise ValueError(f"x_norm must be 'transductive' or 'context', got {self.x_norm!r}.")
        X = self._as_2d(X, "X")
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]} entries.")
        if X.shape[0] < 2:
            raise ValueError("Need at least 2 context points.")
        if not np.isfinite(y).all():
            raise ValueError("y contains NaN or infinite values.")
        self.model_ = load_model(
            self._model_name,
            self.device,
            use_amp=self.use_amp,
            checkpoint_path=self.checkpoint_path,
            base_checkpoint_path=self.base_checkpoint_path,
        )
        self.X_ = X
        self.y_ = y
        self.y_mean_ = float(y.mean())
        self.y_std_ = max(float(y.std()), 1e-6)
        self.n_features_in_ = X.shape[1]
        return self

    def _prepare(self, X):
        if not hasattr(self, "model_"):
            raise RuntimeError(f"Call {type(self).__name__}.fit(X, y) before predicting.")
        Xq = self._as_2d(X, "X")
        if Xq.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {Xq.shape[1]} features, but the model was fitted with {self.n_features_in_}.")
        ref = np.concatenate([self.X_, Xq], axis=0) if self.x_norm == "transductive" else self.X_
        x_mean = ref.mean(axis=0, keepdims=True)
        x_std = ref.std(axis=0, keepdims=True).clip(1e-6)
        device = next(self.model_.parameters()).device
        to_tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device).unsqueeze(0)  # noqa: E731
        x_ctx = to_tensor((self.X_ - x_mean) / x_std)
        x_query = to_tensor((Xq - x_mean) / x_std)
        y_ctx = to_tensor((self.y_ - self.y_mean_) / self.y_std_)
        return x_ctx, x_query, y_ctx

    def _chunks(self, x_ctx, x_query):
        for start in range(0, x_query.shape[1], int(self.chunk_size)):
            yield torch.cat([x_ctx, x_query[:, start : start + int(self.chunk_size)]], dim=1)

    def _edges(self, borders: torch.Tensor) -> np.ndarray:
        return borders.double().cpu().numpy() * self.y_std_ + self.y_mean_

    def predict(self, X) -> np.ndarray:
        """Predictive mean, shape (n,)."""
        return self.predict_uncertainty(X).mean

    def predict_uncertainty(self, X, full: bool = False) -> Prediction:  # pragma: no cover - overridden
        raise NotImplementedError


def _cat(parts) -> np.ndarray:
    return torch.cat(parts, dim=1).squeeze(0).double().cpu().numpy()


class DecICL(_ICLRegressor):
    """Dec-ICL: in-context regression with separate epistemic and aleatoric uncertainty.

    >>> model = DecICL().fit(X_train, y_train)
    >>> p = model.predict_uncertainty(X_test)
    >>> p.mean, p.epistemic_std, p.aleatoric_std, p.total_std

    Parameters
    ----------
    device : torch device, default CUDA if available, else CPU.
    x_norm : ``"transductive"`` (default; z-score features with context + query
        statistics, as in the paper) or ``"context"`` (context statistics only, so
        a prediction does not depend on which other query points are passed).
    chunk_size : query points per forward pass (128 in the paper). A memory knob:
        with ``full=True`` each query point needs a 4 MB noise transition matrix,
        and a chunk of 128 points about 2 GB of working memory.
    use_amp : mixed precision in TabICL's embedding stages. ``None`` = on for CUDA.
    checkpoint_path, base_checkpoint_path : optional local weight files, see
        :func:`decoupled_pfn.load_model`.
    """

    _model_name = "dec-icl"

    @torch.no_grad()
    def predict_uncertainty(self, X, full: bool = False) -> Prediction:
        """Mean and uncertainty decomposition for query points ``X`` (n, d).

        With ``full=True`` the result also carries the BALD score
        (``mutual_information``), the bar distributions (``y_probs``, ``f_probs``,
        ``bin_edges``) and the query ``embedding``.
        """
        x_ctx, x_query, y_ctx = self._prepare(X)
        model = self.model_
        f_centers = model.f_bin_centers
        keys = ("mu", "mu_f", "epi", "alea") + (("bald", "p_y", "pi_f", "repr") if full else ())
        parts = {k: [] for k in keys}
        for x_all in self._chunks(x_ctx, x_query):
            # The (K x K) noise transition matrix is only needed for the extras of full=True.
            out = model(x_all, y_ctx, predictive=full)
            pi_f, sigma2 = out["pi_f"], out["sigma2"]
            mean_f = (pi_f * f_centers).sum(-1)
            parts["mu"].append(model.predictive_mean(pi_f, sigma2))
            parts["mu_f"].append(mean_f)
            parts["epi"].append(((pi_f * f_centers**2).sum(-1) - mean_f**2).clamp_min(0.0))
            parts["alea"].append(sigma2)
            if full:
                p_y, T = out["p_y"], out["T"]
                # I(y; f) = H[p(y)] - E_f H[p(y | f)], on the bins
                h_y = -(p_y.clamp_min(1e-12) * p_y.clamp_min(1e-12).log()).sum(-1)
                h_y_given_f = -(T.clamp_min(1e-12) * T.clamp_min(1e-12).log()).sum(-1)
                parts["bald"].append((h_y - (pi_f * h_y_given_f).sum(-1)).clamp_min(0.0))
                parts["p_y"].append(p_y)
                parts["pi_f"].append(pi_f)
                parts["repr"].append(torch.nn.functional.normalize(out["repr"].float(), dim=-1))
                del p_y, T
            del out
        if not parts["mu"]:  # no query points
            empty = np.zeros(0)
            return Prediction(empty, empty, empty, empty, empty)

        scale, shift = self.y_std_, self.y_mean_
        epi, alea = _cat(parts["epi"]) * scale**2, _cat(parts["alea"]) * scale**2
        extra = {}
        if full:
            extra = dict(
                mutual_information=_cat(parts["bald"]),
                y_probs=_cat(parts["p_y"]),
                f_probs=_cat(parts["pi_f"]),
                bin_edges=self._edges(model.y_bin_borders),
                embedding=_cat(parts["repr"]),
            )
        return Prediction(
            mean=_cat(parts["mu"]) * scale + shift,
            total_var=epi + alea,
            latent_mean=_cat(parts["mu_f"]) * scale + shift,
            epistemic_var=epi,
            aleatoric_var=alea,
            **extra,
        )


class TunedICL(_ICLRegressor):
    """Tuned-ICL: the matched single-head baseline. Total predictive uncertainty only.

    Same interface as :class:`DecICL`; ``predict_uncertainty`` returns ``mean`` and
    ``total_var`` (the variance of its bar distribution), with the epistemic /
    aleatoric fields left as ``None``.
    """

    _model_name = "tuned-icl"

    @torch.no_grad()
    def predict_uncertainty(self, X, full: bool = False) -> Prediction:
        """Mean and total variance for query points ``X`` (n, d).

        With ``full=True`` the result also carries ``y_probs``, ``bin_edges`` and ``embedding``.
        """
        x_ctx, x_query, y_ctx = self._prepare(X)
        model = self.model_
        centers = model.y_bin_centers
        parts = {k: [] for k in ("mu", "var") + (("p_y", "repr") if full else ())}
        for x_all in self._chunks(x_ctx, x_query):
            out = model(x_all, y_ctx)
            probs = out["y_probs"]
            mu = (probs * centers).sum(-1)
            parts["mu"].append(mu)
            parts["var"].append(((probs * centers**2).sum(-1) - mu**2).clamp_min(0.0))
            if full:
                parts["p_y"].append(probs)
                parts["repr"].append(torch.nn.functional.normalize(out["repr"].float(), dim=-1))
        if not parts["mu"]:
            empty = np.zeros(0)
            return Prediction(empty, empty)

        extra = {}
        if full:
            extra = dict(
                y_probs=_cat(parts["p_y"]),
                bin_edges=self._edges(model.y_bin_borders),
                embedding=_cat(parts["repr"]),
            )
        return Prediction(
            mean=_cat(parts["mu"]) * self.y_std_ + self.y_mean_,
            total_var=_cat(parts["var"]) * self.y_std_**2,
            **extra,
        )
