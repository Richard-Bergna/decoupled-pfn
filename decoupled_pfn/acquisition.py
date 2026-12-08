"""Acquisition functions used with the models (plain NumPy).

Active learning scores are "higher = query next"; given a
:class:`~decoupled_pfn.Prediction` ``p`` for the candidate pool the paper uses

==============  ==========================================
``epistemic``   ``p.epistemic_var``
``total``       ``p.total_var``
``bald``        ``p.mutual_information``  (needs ``full=True``)
``epig``        ``epig_proxy(p, p_targets)`` (needs ``full=True``)
==============  ==========================================

Bayesian-optimisation helpers below are written for *minimisation*.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

__all__ = ["lower_confidence_bound", "expected_improvement", "epig_proxy"]


def lower_confidence_bound(mean, var, beta: float = 2.0) -> np.ndarray:
    """``mean - beta * std``; evaluate the candidate with the smallest value next.

    Epistemic LCB (Dec-ICL): ``lower_confidence_bound(p.latent_mean, p.epistemic_var)``.
    Total LCB (any model):   ``lower_confidence_bound(p.mean, p.total_var)``.
    """
    return np.asarray(mean) - beta * np.sqrt(np.maximum(var, 1e-10))


def expected_improvement(mean, var, best: float) -> np.ndarray:
    """Expected improvement below the incumbent value ``best``; larger is better."""
    std = np.sqrt(np.maximum(var, 1e-10))
    z = (best - np.asarray(mean)) / std
    return np.maximum((best - mean) * norm.cdf(z) + std * norm.pdf(z), 0.0)


def epig_proxy(candidates, targets, eps: float = 1e-8) -> np.ndarray:
    """Proxy for the expected predictive information gain of each candidate about the targets.

    Treats candidate and target predictions as jointly Gaussian with correlation
    ``similarity(embeddings) * sqrt(epistemic fraction of each)``, and averages
    ``-0.5 * log(1 - rho^2)`` over the targets. Both arguments are Dec-ICL
    predictions made with ``full=True``; returns one score per candidate.
    """
    if candidates.embedding is None or targets.embedding is None:
        raise ValueError("epig_proxy needs embeddings: use predict_uncertainty(X, full=True).")
    sim = np.clip(candidates.embedding @ targets.embedding.T, -1.0, 1.0)
    frac_c = candidates.epistemic_var / np.maximum(candidates.total_var, eps)
    frac_t = targets.epistemic_var / np.maximum(targets.total_var, eps)
    rho2 = np.clip(sim**2 * frac_c[:, None] * frac_t[None, :], 0.0, 1.0 - 1e-6)
    return (-0.5 * np.log(1.0 - rho2)).mean(axis=1)
