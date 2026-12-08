"""Tests for the public API. The model tests need the TabICL base checkpoint
(downloaded from the Hugging Face Hub on first use) and are skipped without it."""
import numpy as np
import pytest
import torch
from sklearn.base import clone

from decoupled_pfn import DecICL, Prediction, TunedICL, available_models, load_model, toy
from decoupled_pfn.acquisition import epig_proxy, expected_improvement, lower_confidence_bound
from decoupled_pfn.loading import BaseCheckpointUnavailable

N_BINS = 999


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def data():
    problem = toy.gap_regression(n=60, seed=0)
    return problem.X, problem.y, np.linspace(-5.0, 5.0, 37).reshape(-1, 1)


def _fitted(cls, data, **kwargs):
    X, y, _ = data
    try:
        return cls(device="cpu", **kwargs).fit(X, y)
    except BaseCheckpointUnavailable as err:
        pytest.skip(str(err))


@pytest.fixture(scope="session")
def dec(data):
    return _fitted(DecICL, data)


@pytest.fixture(scope="session")
def tuned(data):
    return _fitted(TunedICL, data)


# --------------------------------------------------------------------------- models
def test_available_models():
    assert available_models() == ["dec-icl", "tuned-icl"]
    with pytest.raises(ValueError, match="Unknown model"):
        load_model("tabpfn")


def test_decomposition(dec, data):
    p = dec.predict_uncertainty(data[2])
    assert isinstance(p, Prediction)
    n = len(data[2])
    for field in (p.mean, p.latent_mean, p.total_var, p.epistemic_var, p.aleatoric_var):
        assert field.shape == (n,) and field.dtype == np.float64 and np.isfinite(field).all()
    assert (p.epistemic_var >= 0).all() and (p.aleatoric_var > 0).all()
    np.testing.assert_allclose(p.total_var, p.epistemic_var + p.aleatoric_var)
    np.testing.assert_allclose(p.total_std**2, p.total_var)
    np.testing.assert_allclose(dec.predict(data[2]), p.mean)
    assert p.y_probs is None and p.mutual_information is None


def test_epistemic_grows_away_from_data(dec, data):
    """The toy has data on [-4, -1.2] and [0.2, 4]; the gap and the outside are unobserved."""
    x = data[2][:, 0]
    p = dec.predict_uncertainty(data[2])
    seen = ((x >= -4) & (x <= -1.2)) | ((x >= 0.2) & (x <= 4))
    assert p.epistemic_std[~seen].mean() > 3 * p.epistemic_std[seen].mean()


def test_full_prediction(dec, data):
    Xq = data[2]
    p, full = dec.predict_uncertainty(Xq), dec.predict_uncertainty(Xq, full=True)
    n = len(Xq)
    assert full.y_probs.shape == (n, N_BINS) and full.f_probs.shape == (n, N_BINS)
    assert full.bin_edges.shape == (N_BINS + 1,) and np.all(np.diff(full.bin_edges) > 0)
    np.testing.assert_allclose(full.y_probs.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(full.f_probs.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(full.embedding, axis=1), 1.0, atol=1e-5)
    assert full.mutual_information.shape == (n,) and (full.mutual_information >= 0).all()
    # The fast mean of the default path is the mean of the bar distribution.
    centres = 0.5 * (full.bin_edges[:-1] + full.bin_edges[1:])
    np.testing.assert_allclose(p.mean, (full.y_probs * centres).sum(axis=1), atol=1e-4 * dec.y_std_)
    np.testing.assert_allclose(p.mean, full.mean)
    np.testing.assert_allclose(p.epistemic_var, full.epistemic_var)
    np.testing.assert_allclose(p.latent_mean, (full.f_probs * centres).sum(axis=1), atol=1e-4 * dec.y_std_)


def test_tuned_has_total_only(tuned, data):
    p = tuned.predict_uncertainty(data[2], full=True)
    assert p.mean.shape == (len(data[2]),) and (p.total_var > 0).all()
    assert p.epistemic_var is None and p.aleatoric_var is None and p.latent_mean is None
    assert p.epistemic_std is None and p.aleatoric_std is None and p.mutual_information is None
    assert p.y_probs.shape == (len(data[2]), N_BINS) and p.f_probs is None


@pytest.mark.parametrize("model_name", ["dec", "tuned"])
def test_chunk_size_does_not_matter(model_name, data, request):
    model = request.getfixturevalue(model_name)
    small = clone(model).set_params(chunk_size=5).fit(model.X_, model.y_)
    a, b = model.predict_uncertainty(data[2]), small.predict_uncertainty(data[2])
    np.testing.assert_allclose(a.mean, b.mean, atol=1e-4)
    np.testing.assert_allclose(a.total_var, b.total_var, rtol=1e-3, atol=1e-6)


def test_context_normalisation_is_pointwise(data):
    """With x_norm="context" a prediction does not depend on the other query points."""
    model = _fitted(DecICL, data, x_norm="context")
    whole, part = model.predict_uncertainty(data[2]), model.predict_uncertainty(data[2][5:9])
    np.testing.assert_allclose(whole.mean[5:9], part.mean, atol=1e-4)
    np.testing.assert_allclose(whole.epistemic_var[5:9], part.epistemic_var, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("cls", [DecICL, TunedICL])
def test_target_units(cls, data):
    """Targets are standardised internally, so predictions follow an affine change of units."""
    X, y, Xq = data
    a, b = cls(device="cpu").fit(X, y).predict_uncertainty(Xq), cls(device="cpu").fit(X, 50.0 * y - 7.0).predict_uncertainty(Xq)
    np.testing.assert_allclose(b.mean, 50.0 * a.mean - 7.0, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(b.total_var, 2500.0 * a.total_var, rtol=1e-3)


def test_density_and_quantiles(dec, data):
    X, y, Xq = data
    p = dec.predict_uncertainty(Xq, full=True)
    median = p.quantile(0.5)
    assert median.shape == (len(Xq),)
    bands = p.quantile([0.05, 0.5, 0.95])
    assert bands.shape == (len(Xq), 3) and np.all(np.diff(bands, axis=1) > 0)
    np.testing.assert_allclose(bands[:, 1], median)
    assert np.all(np.abs(median - p.mean) < 3 * p.total_std)
    # density: piecewise constant and normalised
    widths = np.diff(p.bin_edges)
    centres = 0.5 * (p.bin_edges[:-1] + p.bin_edges[1:])
    density_first = np.exp([p.log_density(np.full(len(Xq), c))[0] for c in centres])
    np.testing.assert_allclose((density_first * widths).sum(), 1.0, atol=1e-4)
    assert p.log_density(p.mean).mean() > p.log_density(p.mean + 5 * p.total_std).mean()
    with pytest.raises(ValueError, match="full=True"):
        dec.predict_uncertainty(Xq).quantile(0.5)
    with pytest.raises(ValueError, match="strictly between"):
        p.quantile(1.0)


def test_input_handling(dec, data):
    X, y, Xq = data
    np.testing.assert_allclose(dec.predict(Xq[:, 0]), dec.predict(Xq))  # 1-D array = one feature
    assert dec.predict_uncertainty(np.zeros((0, 1))).mean.shape == (0,)
    with pytest.raises(ValueError, match="features"):
        dec.predict(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="NaN"):
        dec.predict(np.array([[np.nan]]))
    with pytest.raises(RuntimeError, match="fit"):
        DecICL().predict(Xq)
    with pytest.raises(ValueError, match="at least 2"):
        DecICL(device="cpu").fit(X[:1], y[:1])
    with pytest.raises(ValueError, match="rows"):
        DecICL(device="cpu").fit(X, y[:-1])
    with pytest.raises(ValueError, match="x_norm"):
        DecICL(device="cpu", x_norm="batch").fit(X, y)


def test_sklearn_interface(dec, data):
    X, y, _ = data
    assert set(dec.get_params()) == {"device", "x_norm", "chunk_size", "use_amp", "checkpoint_path", "base_checkpoint_path"}
    assert isinstance(dec.score(X, y), float) and dec.score(X, y) > 0.5
    assert dec.n_features_in_ == 1


def test_models_are_frozen_and_cached(dec):
    net = load_model("dec-icl", "cpu")
    assert net is dec.model_ and not net.training
    assert not any(p.requires_grad for p in net.parameters())


def test_wrong_weight_file_is_rejected(dec, tmp_path):
    from decoupled_pfn.loading import WEIGHTS_DIR

    with pytest.raises(ValueError, match="not a 'dec-icl' weight file"):
        load_model("dec-icl", "cpu", checkpoint_path=WEIGHTS_DIR / "tuned_icl.pt", cache=False)
    with pytest.raises(FileNotFoundError, match="Weight file not found"):
        load_model("dec-icl", "cpu", checkpoint_path=tmp_path / "missing.pt", cache=False)
    with pytest.raises(BaseCheckpointUnavailable, match="not found"):
        load_model("dec-icl", "cpu", base_checkpoint_path=tmp_path / "missing.ckpt", cache=False)


def test_fast_mean_matches_transition_matrix(dec):
    net = dec.model_
    generator = torch.Generator().manual_seed(0)
    pi_f = torch.softmax(3.0 * torch.randn(1, 6, N_BINS, generator=generator), dim=-1)
    sigma2 = torch.tensor([[1e-4, 1e-2, 0.3, 1.0, 4.0, 9.0]])
    p_y = torch.einsum("bqk,bqky->bqy", pi_f, net.gaussian_transition(sigma2))
    brute = (p_y / p_y.sum(-1, keepdim=True) * net.y_bin_centers).sum(-1)
    torch.testing.assert_close(net.predictive_mean(pi_f, sigma2), brute, atol=1e-5, rtol=0)


# --------------------------------------------------------------------------- acquisition
def test_confidence_bound_and_improvement():
    mean, var = np.array([0.0, 1.0, -1.0]), np.array([1.0, 4.0, 0.0])
    np.testing.assert_allclose(lower_confidence_bound(mean, var, beta=2.0), [-2.0, -3.0, -1.0], atol=1e-4)
    ei = expected_improvement(mean, var, best=0.0)
    assert ei.shape == (3,) and (ei >= 0).all()
    np.testing.assert_allclose(ei[0], 1.0 / np.sqrt(2 * np.pi), rtol=1e-6)  # E[max(-z, 0)], z ~ N(0, 1)
    np.testing.assert_allclose(ei[2], 1.0, rtol=1e-4)  # certain improvement of 1


def test_epig_proxy(dec, data):
    Xq = data[2]
    candidates, targets = dec.predict_uncertainty(Xq, full=True), dec.predict_uncertainty(Xq[::4], full=True)
    score = epig_proxy(candidates, targets)
    assert score.shape == (len(Xq),) and (score >= 0).all() and np.isfinite(score).all()
    with pytest.raises(ValueError, match="full=True"):
        epig_proxy(dec.predict_uncertainty(Xq), targets)


# --------------------------------------------------------------------------- toys
def test_regression_toys():
    for make, dim in [(toy.gap_regression, 1), (toy.two_cluster_regression, 2)]:
        a, b, c = make(seed=0), make(seed=0), make(seed=1)
        assert a.X.shape == (len(a.y), dim)
        np.testing.assert_array_equal(a.y, b.y)
        assert not np.array_equal(a.y, c.y)
        assert a.f(a.X).shape == a.y.shape and (a.noise_std(a.X) > 0).all()
    gap = toy.gap_regression(n=500).X[:, 0]
    assert not np.any((gap > -1.2) & (gap < 0.2)) and np.abs(gap).max() <= 4


def test_active_learning_pools_are_the_papers():
    s1, s2 = toy.synth1(), toy.synth2()
    assert s1.X_pool.shape == (1000, 1) and s1.X_test.shape == (300, 1)
    assert s2.X_pool.shape == (1200, 1) and s2.X_test.shape == (400, 1)
    # pinned values: the pools are generated with fixed seeds (42 and 123)
    np.testing.assert_allclose(s1.y_pool[:3], [-1.997386, -2.844349, -1.715922], atol=1e-5)
    np.testing.assert_allclose(s2.y_pool[:3], [-1.372147, -1.330970, -1.227643], atol=1e-5)
    np.testing.assert_allclose(s1.f(s1.X_test), s1.y_test, atol=1e-6)  # noiseless test targets
    start = s1.warm_start(16, seed=0)
    assert len(set(start)) == 16
    x0 = s1.X_pool[start, 0]
    assert np.sum(x0 <= -0.8) == 12 and np.sum(x0 >= 2.8) == 4
    assert len(s2.warm_start(18, seed=3)) == 18


def test_objectives():
    rng = np.random.default_rng(0)
    for objective in (toy.noisy_sine(), toy.two_basin(), toy.branin_noisy()):
        lo, hi = objective.bounds[:, 0], objective.bounds[:, 1]
        X = lo + (hi - lo) * rng.random((2000, objective.dim))
        assert objective.f(X).shape == (2000,) and objective.observe(X, rng).shape == (2000,)
        assert objective.f(X).min() >= objective.f_opt - 1e-3  # f_opt is the global minimum
        assert (objective.noise_std(X) >= 0.05 - 1e-12).all()
