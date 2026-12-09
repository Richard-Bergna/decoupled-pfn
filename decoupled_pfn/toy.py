"""Small synthetic problems with known ground truth, used by the examples.

Regression sets return the noiseless function and the noise level alongside the
data, so the predicted epistemic / aleatoric split can be checked against truth.
The active-learning pools (``synth1``, ``synth2``) and the optimisation
objectives (``noisy_sine``, ``two_basin``, ``branin_noisy``) are diagnostic
problems from our research code. They are not among the benchmarks reported in
the paper, which evaluates on real datasets and on standard test functions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

__all__ = [
    "gap_regression",
    "two_cluster_regression",
    "synth1",
    "synth2",
    "Objective",
    "noisy_sine",
    "two_basin",
    "branin_noisy",
]


# --------------------------------------------------------------------------- regression
@dataclass(frozen=True)
class RegressionToy:
    X: np.ndarray  # (n, d) inputs
    y: np.ndarray  # (n,) noisy observations
    f: Callable[[np.ndarray], np.ndarray]  # noiseless function, (m, d) -> (m,)
    noise_std: Callable[[np.ndarray], np.ndarray]  # observation-noise std, (m, d) -> (m,)


def gap_regression(n: int = 200, seed: int = 0) -> RegressionToy:
    """1-D regression with a hole in the data and input-dependent noise.

    Inputs lie in ``[-4, -1.2]`` and ``[0.2, 4]``; nothing is observed in between
    or beyond +-4. The noise is small on the left (std 0.05) and ten times larger
    on the right. So epistemic uncertainty should peak where there is no data,
    and aleatoric uncertainty should follow the noise level where there is.
    """
    rng = np.random.default_rng(seed)

    def f(X):
        x = np.asarray(X, dtype=np.float64).reshape(-1)
        return np.sin(1.5 * x) + 0.3 * x

    def noise_std(X):
        x = np.asarray(X, dtype=np.float64).reshape(-1)
        return 0.05 + 0.45 / (1.0 + np.exp(-2.0 * (x - 1.0)))

    n_left = n * 2 // 5
    x = np.concatenate([rng.uniform(-4.0, -1.2, n_left), rng.uniform(0.2, 4.0, n - n_left)])
    x = np.sort(x)
    y = f(x) + noise_std(x) * rng.standard_normal(n)
    return RegressionToy(x.reshape(-1, 1), y, f, noise_std)


def two_cluster_regression(n: int = 300, seed: int = 0) -> RegressionToy:
    """2-D regression whose inputs form two clusters, one with quiet and one with noisy targets.

    In-distribution inputs come from Gaussians centred at ``(-2, -2)`` (noise std
    0.05) and ``(2, 2)`` (noise std 0.6); everything else in the plane is
    out-of-distribution. A noisy in-distribution region is exactly where total
    uncertainty and epistemic uncertainty disagree.
    """
    rng = np.random.default_rng(seed)
    centres = np.array([[-2.0, -2.0], [2.0, 2.0]])

    def f(X):
        X = np.asarray(X, dtype=np.float64)
        return np.sin(X[:, 0]) + 0.5 * np.cos(1.5 * X[:, 1])

    def noise_std(X):
        X = np.asarray(X, dtype=np.float64)
        return 0.05 + 0.55 * np.exp(-0.5 * ((X - centres[1]) ** 2).sum(axis=1) / 1.5**2)

    which = rng.integers(0, 2, size=n)
    X = centres[which] + 0.7 * rng.standard_normal((n, 2))
    y = f(X) + noise_std(X) * rng.standard_normal(n)
    return RegressionToy(X, y, f, noise_std)


# --------------------------------------------------------------------------- active learning
@dataclass(frozen=True)
class PoolToy:
    X_pool: np.ndarray  # (n_pool, 1) unlabelled candidates
    y_pool: np.ndarray  # (n_pool,) their noisy labels, revealed when queried
    X_test: np.ndarray  # (n_test, 1)
    y_test: np.ndarray  # (n_test,) noiseless targets f(x): use RMSE, not NLL
    f: Callable[[np.ndarray], np.ndarray]
    noise_std: Callable[[np.ndarray], np.ndarray]
    warm_start: Callable[..., np.ndarray]  # (n_initial, seed) -> pool indices of a biased initial set


def _region_sample(x, intervals, counts, seed) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen = []
    for (lo, hi), count in zip(intervals, counts):
        if count > 0:
            chosen.extend(rng.choice(np.where((x >= lo) & (x <= hi))[0], size=count, replace=False).tolist())
    return np.array(chosen, dtype=np.int64)


def synth1() -> PoolToy:
    """Synth-1, "edge-noise gap": quiet centre, noisy edges (noise std 0.08 vs 0.63 for |x| > 2.2).

    1000 pool points and 300 test points on ``[-4, 4]``. The initial labelled set
    (``warm_start``) is biased: 3/4 from ``[-4, -0.8]``, 1/4 from ``[2.8, 4]``,
    none in between.
    """
    rng = np.random.default_rng(42)

    def f(X):
        x = np.asarray(X, dtype=np.float64).reshape(-1)
        return np.sin(2.0 * x) + 0.3 * x

    def noise_std(X):
        x = np.asarray(X, dtype=np.float64).reshape(-1)
        return 0.08 + 0.55 * (np.abs(x) > 2.2)

    x_pool = np.linspace(-4, 4, 1000).reshape(-1, 1).astype(np.float32)
    f_pool = np.sin(2 * x_pool[:, 0]) + 0.3 * x_pool[:, 0]
    s_pool = (0.08 + 0.55 * (np.abs(x_pool[:, 0]) > 2.2)).astype(np.float32)
    y_pool = (f_pool + s_pool * rng.standard_normal(1000)).astype(np.float32)
    x_test = np.linspace(-4, 4, 300).reshape(-1, 1).astype(np.float32)
    y_test = (np.sin(2 * x_test[:, 0]) + 0.3 * x_test[:, 0]).astype(np.float32)

    def warm_start(n_initial: int = 16, seed: int = 0) -> np.ndarray:
        n_right = 4 if n_initial == 16 else max(1, round(0.25 * n_initial))
        return _region_sample(x_pool[:, 0], [(-4.0, -0.8), (2.8, 4.0)], [n_initial - n_right, n_right], seed)

    return PoolToy(x_pool, y_pool, x_test, y_test, f, noise_std, warm_start)


def synth2() -> PoolToy:
    """Synth-2, "noise trap": a noisy region around x = -2.2 and a narrow bump at x = 1.2.

    1200 pool points on ``[-5, 5]``; 400 test points, 80 % of them drawn from
    N(1.2, 0.6) around the bump. The initial labelled set (``warm_start``) is
    biased: mostly from ``[-5, -1]`` and ``[2.5, 5]``, a few around 0.
    """
    rng = np.random.default_rng(123)

    def f(X):
        x = np.asarray(X, dtype=np.float64).reshape(-1)
        return 0.6 * np.sin(1.5 * x) + 0.15 * x + 1.2 * np.exp(-((x - 1.2) ** 2) / 0.18)

    def noise_std(X):
        x = np.asarray(X, dtype=np.float64).reshape(-1)
        return 0.06 + 0.75 * np.exp(-((x + 2.2) ** 2) / 0.5)

    x_pool = np.linspace(-5, 5, 1200).reshape(-1, 1).astype(np.float32)
    f_pool = 0.6 * np.sin(1.5 * x_pool[:, 0]) + 0.15 * x_pool[:, 0] + 1.2 * np.exp(-((x_pool[:, 0] - 1.2) ** 2) / 0.18)
    s_pool = 0.06 + 0.75 * np.exp(-((x_pool[:, 0] + 2.2) ** 2) / 0.5)
    y_pool = (f_pool + s_pool * rng.standard_normal(1200)).astype(np.float32)
    mix = rng.uniform(size=400)
    x_test = np.empty((400, 1), dtype=np.float32)
    near_bump = mix < 0.8
    x_test[near_bump, 0] = rng.normal(1.2, 0.6, size=near_bump.sum())
    x_test[~near_bump, 0] = rng.uniform(-5, 5, size=(~near_bump).sum())
    x_test[:, 0] = np.clip(x_test[:, 0], -5, 5)
    y_test = (
        0.6 * np.sin(1.5 * x_test[:, 0]) + 0.15 * x_test[:, 0] + 1.2 * np.exp(-((x_test[:, 0] - 1.2) ** 2) / 0.18)
    ).astype(np.float32)

    def warm_start(n_initial: int = 18, seed: int = 0) -> np.ndarray:
        if n_initial == 18:
            counts = [10, 6, 2]
        else:
            n_left, n_right = max(1, round(0.56 * n_initial)), max(1, round(0.33 * n_initial))
            counts = [n_left, n_right, max(0, n_initial - n_left - n_right)]
        return _region_sample(x_pool[:, 0], [(-5.0, -1.0), (2.5, 5.0), (-0.2, 0.2)], counts, seed)

    return PoolToy(x_pool, y_pool, x_test, y_test, f, noise_std, warm_start)


# --------------------------------------------------------------------------- optimisation
@dataclass(frozen=True)
class Objective:
    """A noisy black-box function to *minimise*: ``y = f(x) + noise_std(x) * eps``."""

    name: str
    bounds: np.ndarray  # (d, 2)
    f: Callable[[np.ndarray], np.ndarray]  # (m, d) -> (m,)
    noise_std: Callable[[np.ndarray], np.ndarray]  # (m, d) -> (m,)
    f_opt: float  # global minimum of f

    @property
    def dim(self) -> int:
        return int(self.bounds.shape[0])

    def observe(self, X, rng: np.random.Generator) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return self.f(X) + self.noise_std(X) * rng.standard_normal(X.shape[0])


def noisy_sine() -> Objective:
    """1-D objective with a high-noise region around x = 2 and a quiet global minimum at x = -3.98."""

    def f(X):
        x = np.atleast_2d(X)[:, 0]
        return np.sin(2.0 * x) + 0.2 * x

    def noise_std(X):
        x = np.atleast_2d(X)[:, 0]
        return 0.05 + 1.5 * np.exp(-0.5 * ((x - 2.0) / 0.6) ** 2)

    grid = np.linspace(-4.0, 4.0, 5000).reshape(-1, 1)
    return Objective("noisy_sine", np.array([[-4.0, 4.0]]), f, noise_std, float(f(grid).min()))


def two_basin(noise_level: float = 2.0) -> Objective:
    """2-D objective: a clean global basin at (3, 3) and a noisy, shallower basin at (-3, -3)."""

    def f(X):
        X = np.atleast_2d(X)
        d_opt = (X[:, 0] - 3.0) ** 2 + (X[:, 1] - 3.0) ** 2
        d_trap = (X[:, 0] + 3.0) ** 2 + (X[:, 1] + 3.0) ** 2
        return 1.0 - np.exp(-0.3 * d_opt) - 0.5 * np.exp(-0.3 * d_trap)

    def noise_std(X):
        X = np.atleast_2d(X)
        d_trap = (X[:, 0] + 3.0) ** 2 + (X[:, 1] + 3.0) ** 2
        return 0.05 + noise_level * np.exp(-d_trap / (2.0 * 0.8**2))

    bounds = np.array([[-6.0, 6.0], [-6.0, 6.0]])
    return Objective(f"two_basin_A{noise_level:g}", bounds, f, noise_std, float(f(np.array([[3.0, 3.0]]))[0]))


def branin_noisy(noise_level: float = 2.0) -> Objective:
    """Branin with two of its three global minima turned into noisy traps; (pi, 2.275) stays clean."""
    traps = np.array([[-np.pi, 12.275], [9.42, 2.475]])

    def f(X):
        X = np.atleast_2d(X)
        x1, x2 = X[:, 0], X[:, 1]
        b, c = 5.1 / (4.0 * np.pi**2), 5.0 / np.pi
        return (x2 - b * x1**2 + c * x1 - 6.0) ** 2 + 10.0 * (1.0 - 1.0 / (8.0 * np.pi)) * np.cos(x1) + 10.0

    def noise_std(X):
        X = np.atleast_2d(X)
        d2 = ((X[:, None, :] - traps[None, :, :]) ** 2).sum(axis=-1)
        return 0.05 + noise_level * np.exp(-d2 / (2.0 * 0.8**2)).sum(axis=1)

    bounds = np.array([[-5.0, 10.0], [0.0, 15.0]])
    return Objective(f"branin_noisy_A{noise_level:g}", bounds, f, noise_std, 0.397887)
