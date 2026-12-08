"""Network definitions for Dec-ICL and Tuned-ICL.

Both models are a pretrained TabICL (v2) regression backbone with new output
heads, fine-tuned on synthetic tasks (last two ICL transformer blocks + heads):

* :class:`DecoupledICLModel` (Dec-ICL) has two heads:

  - a *latent-signal* head that outputs a categorical ("bar") distribution over
    the noiseless function value ``f(x)``; its spread is the **epistemic**
    uncertainty;
  - an *observation-noise* head that outputs the noise variance ``sigma^2(x)``,
    the **aleatoric** uncertainty.

  The predictive distribution over a noisy observation ``y`` is the latent bar
  distribution convolved with the Gaussian noise.

* :class:`TunedICLModel` (Tuned-ICL) is the matched baseline: one head that
  outputs a bar distribution over ``y`` directly, so only the *total*
  predictive uncertainty is available.

All tensors live in the model's standardised space: features are z-scored and
targets are standardised with the context mean / std before they reach these
modules (see :mod:`decoupled_pfn.regressor`). The bins cover ``[-8, 8]``.

State-dict keys match the training checkpoints of the paper.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # tabicl >= 2.1 keeps the raw modules in a private subpackage
    from tabicl._model.inference_config import InferenceConfig
    from tabicl._model.tabicl import TabICL
except ImportError:  # tabicl 2.0.x
    from tabicl.model.inference_config import InferenceConfig
    from tabicl.model.tabicl import TabICL

NUM_BINS = 999
BIN_MIN = -8.0
BIN_MAX = 8.0

__all__ = ["DecoupledICLModel", "TunedICLModel", "TabICL", "NUM_BINS", "BIN_MIN", "BIN_MAX"]


def _normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


class _TabICLWrapper(nn.Module):
    """Shared encoder path: TabICL column embedding -> row interaction -> ICL transformer."""

    base: nn.Module
    #: Mixed precision in TabICL's column/row stages. ``None`` = on for CUDA, off otherwise
    #: (the setting of the paper's GPU runs). ``False`` gives pure float32.
    use_amp: Optional[bool] = None

    def _inference_configs(self):
        """Tell TabICL's inference manager where the model lives.

        Its default is "CUDA if available", which breaks a CPU model on a CUDA
        machine, and recent versions autocast on CPU unless told otherwise.
        """
        device = next(self.base.parameters()).device
        use_amp = (device.type == "cuda") if self.use_amp is None else bool(self.use_amp)
        cfg = InferenceConfig()
        for stage in (cfg.COL_CONFIG, cfg.ROW_CONFIG):
            stage.update({"device": device, "use_amp": use_amp, "verbose": False})
        return cfg.COL_CONFIG, cfg.ROW_CONFIG

    def encode(self, X: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """Representations of the query rows.

        Parameters
        ----------
        X : (B, n_train + n_query, d) standardised features, context rows first.
        y_train : (B, n_train) standardised context targets.

        Returns
        -------
        (B, n_query, d_model) tensor.
        """
        train_size = y_train.shape[1]
        icl = self.base.icl_predictor
        col_cfg, row_cfg = self._inference_configs()
        emb = self.base.col_embedder(X, y_train=y_train, d=None, embed_with_test=False, mgr_config=col_cfg)
        reps = self.base.row_interactor(emb, d=None, mgr_config=row_cfg)
        src = reps.clone()
        src[:, :train_size] = src[:, :train_size] + icl.y_encoder(y_train.unsqueeze(-1))
        src = icl.tf_icl(src, train_size=train_size)
        if getattr(icl, "norm_first", False):
            src = icl.ln(src)
        return src[:, train_size:]


class DecoupledICLModel(_TabICLWrapper):
    """Dec-ICL: latent-signal bar head + Gaussian observation-noise head on TabICL."""

    def __init__(
        self,
        base_tabicl: nn.Module,
        num_bins: int = NUM_BINS,
        bin_min: float = BIN_MIN,
        bin_max: float = BIN_MAX,
    ) -> None:
        super().__init__()
        self.base = base_tabicl
        d_model = self.base.icl_predictor.decoder[0].in_features
        borders = torch.linspace(bin_min, bin_max, num_bins + 1)
        centers = 0.5 * (borders[:-1] + borders[1:])
        self.register_buffer("f_bin_borders", borders.clone())
        self.register_buffer("y_bin_borders", borders.clone())
        self.register_buffer("f_bin_centers", centers.clone())
        self.f_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, num_bins))
        self.sigma2_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

    @property
    def y_bin_centers(self) -> torch.Tensor:
        return 0.5 * (self.y_bin_borders[:-1] + self.y_bin_borders[1:])

    def gaussian_transition(self, sigma2: torch.Tensor) -> torch.Tensor:
        """``T[b, q, k, j] = P(y in bin j | f = centre of bin k, sigma2[b, q])``.

        Shape (B, Q, K, K): about 4 MB per query point, so call this on chunks.
        """
        sigma = sigma2.clamp_min(1e-4).sqrt()[:, :, None, None]
        centers = self.f_bin_centers[None, None, :, None]
        cdf = _normal_cdf((self.y_bin_borders[None, None, None, :] - centers) / sigma)  # (B, Q, K, K + 1)
        T = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-12)
        return T / T.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def predictive_mean(self, pi_f: torch.Tensor, sigma2: torch.Tensor) -> torch.Tensor:
        """Mean of the predictive bar distribution ``p_y``, shape (B, Q), without building ``T``.

        Row ``k`` of ``T`` is a Gaussian centred on bin centre ``c_k``, discretised on the
        bins and renormalised over ``[bin_min, bin_max]``. The bins are uniform, so the
        Gaussian cdf at ``border_j - c_k`` depends on ``j - k`` only: one table of ``2K``
        cdf values per query point, and its prefix sums, give the mass and the first
        moment of every row. Agrees with ``(p_y * y_bin_centers).sum(-1)`` to float32
        precision at a tiny fraction of the cost.
        """
        K = self.f_bin_centers.numel()
        device = pi_f.device if pi_f.device.type != "mps" else torch.device("cpu")  # float64 is needed
        borders = self.y_bin_borders.to(device, torch.float64)
        width = (borders[-1] - borders[0]) / K
        sigma = sigma2.to(device, torch.float64).clamp_min(1e-4).sqrt().unsqueeze(-1)
        offsets = torch.arange(-(K - 1), K + 1, device=device, dtype=torch.float64)  # j - k
        cdf = _normal_cdf((offsets - 0.5) * width / sigma)  # (B, Q, 2K), entry j - k + K - 1
        prefix = cdf.cumsum(dim=-1)
        k = torch.arange(K, device=device)
        upper, lower = cdf[..., 2 * K - 1 - k], cdf[..., K - 1 - k]  # cdf at the last / first border, seen from c_k
        mass = upper - lower
        interior = prefix[..., 2 * K - 2 - k] - prefix[..., K - 1 - k]  # cdf summed over the K - 1 interior borders
        first_moment = 0.5 * (borders[0] + borders[1]) * mass + width * ((K - 1) * upper - interior)
        mean = (pi_f.to(device, torch.float64) * first_moment / mass).sum(dim=-1)
        return mean.to(pi_f.device, pi_f.dtype)

    def forward(self, X: torch.Tensor, y_train: torch.Tensor, predictive: bool = True) -> dict:
        """
        Returns a dict with

        * ``pi_f``   (B, Q, K): posterior over the latent function value (bar distribution),
        * ``sigma2`` (B, Q): observation-noise variance,
        * ``repr``   (B, Q, d_model): query representations,
        * ``f_logits`` (B, Q, K),

        and, if ``predictive`` is true,

        * ``T``   (B, Q, K, K): Gaussian noise transition matrix,
        * ``p_y`` (B, Q, K): predictive bar distribution over a noisy observation.
        """
        h = self.encode(X, y_train)
        f_logits = self.f_head(h)
        pi_f = torch.softmax(f_logits, dim=-1)
        # The noise head reads a detached copy: in training it does not shape the backbone.
        sigma2 = F.softplus(self.sigma2_head(h.detach()).squeeze(-1)) + 1e-4
        out = {"f_logits": f_logits, "pi_f": pi_f, "sigma2": sigma2, "repr": h}
        if predictive:
            T = self.gaussian_transition(sigma2)
            p_y = torch.einsum("bqk,bqky->bqy", pi_f, T).clamp_min(1e-12)
            out["T"] = T
            out["p_y"] = p_y / p_y.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return out


class TunedICLModel(_TabICLWrapper):
    """Tuned-ICL: the matched single-head baseline (bar distribution over ``y``)."""

    def __init__(
        self,
        base_tabicl: nn.Module,
        num_bins: int = NUM_BINS,
        bin_min: float = BIN_MIN,
        bin_max: float = BIN_MAX,
    ) -> None:
        super().__init__()
        self.base = base_tabicl
        d_model = self.base.icl_predictor.decoder[0].in_features
        borders = torch.linspace(bin_min, bin_max, num_bins + 1)
        centers = 0.5 * (borders[:-1] + borders[1:])
        self.register_buffer("y_bin_borders", borders.clone())
        self.register_buffer("y_bin_centers", centers.clone())
        # TabICL's quantile decoder is replaced by a fresh bar head.
        self.base.icl_predictor.decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, num_bins)
        )
        self.y_head = self.base.icl_predictor.decoder

    def forward(self, X: torch.Tensor, y_train: torch.Tensor) -> dict:
        """Returns ``y_logits`` and ``y_probs`` (B, Q, K), and ``repr`` (B, Q, d_model)."""
        h = self.encode(X, y_train)
        y_logits = self.y_head(h)
        return {"y_logits": y_logits, "y_probs": torch.softmax(y_logits, dim=-1), "repr": h}
