"""Computed CMA-ES warm start: a search distribution from the handed-over points.

A CMA-ES search distribution can be estimated directly from the points the
source optimizer already evaluated: the mean is CMA-ES's own weighted
recombination of the best points, and the covariance has the form of its rank-mu
update, ``sum w_i (x_i - m_all)(x_i - m_all)^T``, so it stretches along the
direction of improvement. A swarm's personal bests are the preferred points
(its memory of good positions); any other source uses its current population.
Evolution paths start at zero, as on any fresh CMA-ES run; the decoder can
set them (see ``cmaes_specific``), and a zero action leaves them at zero.

When the source keeps a search covariance of its own (AMaLGaM, or CMA-ES itself;
``prior/source.py``), the prior is the source's distribution instead: its mean
and covariance, blended only ``SOURCE_BLEND`` with the isotropic part, since an
adapted covariance is full-rank already.

This state is both the ``relative`` reward's baseline for switches into CMA-ES
and the point the CMA-ES decoder head predicts residuals around, so a zero action
reproduces the baseline exactly.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior.residual import (
    EigenFrame,
    apply_factor,
    apply_spectral,
    factor_step,
)
from algorithm_translation.models.prior.source import source_distribution
from algorithm_translation.state.canonical import CanonicalState

# Share of the covariance replaced by its isotropic part: a small set of parents
# gives a rank-deficient estimate, which CMA-ES could never search out of.
PRIOR_BLEND = 0.1
# The same blend for a covariance taken from the source. Kept above 0 so the
# blend-logit action can still move it.
SOURCE_BLEND = 0.01
# Smallest search std, relative to the population's spread (for coincident points).
_MIN_STD = 1e-4
_MAX_LOG_SIGMA = 6.0
# Size of a unit action coordinate. Exploration noise lands directly on these,
# so they keep a std-1 action within a plausible range of the prior.
_MEAN_STEP = 0.5
_LOG_SIGMA_STEP = 0.5
# Evolution paths: a unit action coordinate is half the per-coordinate std of
# each path's stationary distribution (p_s ~ N(0, I), p_c ~ N(0, C)).
_PATH_STEP = 0.5


def _n_parents(n: int, d: int) -> int:
    """CMA-ES's default parent count for dimension ``d``, capped at half the points."""
    return max(1, min(n // 2, (4 + int(3 * math.log(d))) // 2))


def _search_points(state: CanonicalState) -> tuple[Tensor, Tensor]:
    """The ranked points to estimate from: personal bests when known."""
    if "pbest_y" in state.aux:
        return state.specific["pbest_x"], state.aux["pbest_y"]
    return state.positions, state.values


def prior_distribution(state: CanonicalState) -> tuple[Tensor, Tensor]:
    """Mean (B, D) and raw rank-mu covariance (B, D, D) of a batched state."""
    points, values = _search_points(state)
    B, N, D = points.shape
    mu = _n_parents(N, D)
    weights = math.log(mu + 0.5) - torch.arange(1, mu + 1, device=points.device).log()
    weights = (weights / weights.sum()).to(points.dtype)

    idx = values.argsort(dim=1)[:, :mu]
    elites = points.gather(1, idx.unsqueeze(-1).expand(B, mu, D))  # (B, mu, D)
    mean = (weights[None, :, None] * elites).sum(dim=1)
    diff = elites - points.mean(dim=1, keepdim=True)
    cov = (diff.transpose(1, 2) * weights[None, None, :]) @ diff
    return mean, cov


def _base_distribution(state: CanonicalState) -> tuple[Tensor, Tensor, float]:
    """Mean, covariance and isotropic blend the prior starts from: the source's own
    distribution when it has one, else the estimate from the points."""
    src = source_distribution(state, "CMAES")
    if src is None:
        return *prior_distribution(state), PRIOR_BLEND
    src_mean, cov = src
    mean = src_mean if src_mean is not None else prior_distribution(state)[0]
    return mean.to(state.positions.dtype), cov.to(state.positions.dtype), SOURCE_BLEND


def cmaes_frame(state: CanonicalState) -> EigenFrame:
    """Principal axes of the prior's covariance (the blend does not change them)."""
    return EigenFrame.of(_base_distribution(state)[1])


def cmaes_specific(
    state: CanonicalState,
    ctx: NormContext,
    mean_shift: Tensor | None = None,
    factor: Tensor | None = None,
    log_sigma: Tensor | None = None,
    blend_logit: Tensor | None = None,
    p_c: Tensor | None = None,
    p_s: Tensor | None = None,
    cov_residual: str = "widen",
) -> dict[str, Tensor]:
    """CMA-ES's specific fields from the computed prior, plus optional residuals.

    Residuals are relative to the prior's own scale ``tau`` (its RMS std per
    dimension), so they mean the same whether the swarm is wide or converged:

    * ``mean_shift`` (B, D): added to the mean, in units of ``tau``;
    * ``factor`` (B, D, R): adds ``tau**2 * factor factor^T`` to the covariance,
      or stretches and narrows it with ``cov_residual="reshape"``; with
      ``"spectral"`` it is that residual's (B, D, 2) action (``prior/residual.py``);
    * ``log_sigma`` (B,): multiplies the covariance by ``exp(2 * log_sigma)``;
    * ``blend_logit`` (B,): shifts the isotropic blend (``PRIOR_BLEND``, or
      ``SOURCE_BLEND`` for a source covariance) in logit space;
    * ``p_s`` (B, D): the conjugate evolution path, in CMA-ES's whitened units
      (its stationary law is N(0, I)), so it is used as given;
    * ``p_c`` (B, D): the covariance path, in units of each coordinate's std
      under ``C``, the covariance with the step size factored out
      (``C = sigma_cov / sigma^2`` with ``det(C) = 1``, as ``from_canonical``
      splits it), since its stationary law is N(0, C).

    Leaving them all out gives the prior itself, whose paths are zero.
    """
    mean, cov, base_blend = _base_distribution(state)
    B, D = mean.shape
    tau2 = torch.diagonal(cov, dim1=-2, dim2=-1).mean(dim=-1)  # (B,)
    eye = torch.eye(D, device=cov.device, dtype=cov.dtype)

    logit = math.log(base_blend / (1.0 - base_blend))
    if blend_logit is not None:
        logit = logit + blend_logit
    blend = torch.sigmoid(torch.as_tensor(logit, device=cov.device, dtype=cov.dtype))
    blend = blend.reshape(-1, 1, 1)
    sigma_cov = (1.0 - blend) * cov + blend * tau2.reshape(B, 1, 1) * eye

    if factor is not None and cov_residual == "spectral":
        sigma_cov = apply_spectral(sigma_cov, factor, EigenFrame.of(cov))
    elif factor is not None:
        sigma_cov = apply_factor(sigma_cov, factor, tau2, cov_residual)
    if log_sigma is not None:
        scale2 = torch.exp(2.0 * log_sigma.clamp(-_MAX_LOG_SIGMA, _MAX_LOG_SIGMA))
        sigma_cov = sigma_cov * scale2.reshape(B, 1, 1)
    sigma_cov = sigma_cov + (_MIN_STD * ctx.scale).pow(2).reshape(B, 1, 1) * eye

    if mean_shift is not None:
        mean = mean + tau2.sqrt().unsqueeze(-1) * mean_shift
    path_c = torch.zeros_like(mean) if p_c is None else p_c * _c_std(sigma_cov)
    path_s = torch.zeros_like(mean) if p_s is None else p_s.to(mean.dtype)
    return {"mean": mean, "sigma_cov": sigma_cov, "p_c": path_c, "p_s": path_s}


def _c_std(sigma_cov: Tensor) -> Tensor:
    """Per-coordinate std (B, D) of ``C = sigma_cov / sigma^2``, ``det(C) = 1``:
    the scale CMA-ES's ``p_c`` lives in. Clamped like ``from_canonical``."""
    eig = torch.linalg.eigvalsh(sigma_cov.detach()).clamp_min(1e-20)
    sigma2 = eig.log().mean(dim=-1).exp().clamp(1e-16, 1e16)  # (B,)
    diag = torch.diagonal(sigma_cov, dim1=-2, dim2=-1)
    return (diag / sigma2.unsqueeze(-1)).clamp_min(0.0).sqrt()


def cmaes_from_action(
    state: CanonicalState,
    ctx: NormContext,
    shift: Tensor | None,
    factor: Tensor | None,
    scalars: Tensor | None,
    cov_residual: str = "widen",
) -> dict[str, Tensor]:
    """``cmaes_specific`` from the decoder's action blocks: ``shift`` (B, D, 3)
    moves the mean (column 0) and sets the evolution paths ``p_c`` and ``p_s``
    (columns 1 and 2; a plain (B, D) shift moves only the mean), ``factor``
    (B, D, R) changes the covariance (``cov_residual``), ``scalars`` (B, 2) are the log step-size
    and blend-logit shifts. ``None`` blocks leave the prior."""
    paths = None
    if shift is not None and shift.dim() == 3:
        shift, paths = shift[..., 0], shift[..., 1:]
    return cmaes_specific(
        state,
        ctx,
        mean_shift=None if shift is None else _MEAN_STEP * shift,
        factor=None if factor is None else factor_step(cov_residual) * factor,
        log_sigma=None if scalars is None else _LOG_SIGMA_STEP * scalars[:, 0],
        blend_logit=None if scalars is None else scalars[:, 1],
        p_c=None if paths is None else _PATH_STEP * paths[..., 0],
        p_s=None if paths is None else _PATH_STEP * paths[..., 1],
        cov_residual=cov_residual,
    )
