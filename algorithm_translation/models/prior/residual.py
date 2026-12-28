"""How the action changes a computed search covariance (CMA-ES, AMaLGaM).

* ``widen`` (default): ``C + scale^2 F F^T``. It only adds variance, so a factor of
  rank R cannot narrow one direction relative to all others once ``D > R + 1``.
* ``reshape``: ``C^(1/2) exp(S) C^(1/2)`` with ``S = F diag(+1, -1, ...) F^T``. It
  stretches along the positive columns and narrows along the negative ones, in
  units of the prior's own spread, and stays positive definite. Rank >= 2 is
  needed to narrow. The symmetric square root (not a Cholesky factor) keeps it
  equivariant to the order of the coordinates.

* ``spectral``: the same ``C^(1/2) exp(S) C^(1/2)``, with
  ``S = U diag(a) U^T + diag(m)`` and ``U`` the eigenvectors of the prior's
  covariance (``EigenFrame``): ``a`` changes the variance along each principal axis,
  ``m`` along each coordinate, which also rotates the axes. ``2 D`` numbers at any
  ``--cov-rank``.

``widen`` and ``reshape`` are even in ``F`` (``F`` and ``-F`` give the same matrix), so
at ``F = 0``, where ``--zero-mean-init`` starts, the expected policy gradient on the
mean of ``F`` is zero. ``S`` is linear in the ``spectral`` action, so its is not.

A zero action leaves the covariance exactly unchanged in all of them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from algorithm_translation.models.prior.bobyqa import curvature_signs

COV_RESIDUALS = ("widen", "reshape", "spectral")
# Bound on each eigenvalue of S: a variance changes at most by e^(+-6) per axis.
_MAX_LOG_VAR = 6.0
# Eigenvalues closer than this, relative to the largest, count as equal: far above
# rounding error, so every device and batch size finds the same ties.
_TIE_TOL = {torch.float64: 1e-11, torch.float32: 1e-5}
# Added to the relative eigenvalues before their log is read by the network.
_LOG_FLOOR = 0.01


def factor_step(kind: str) -> float:
    """Size of a unit action coordinate. For ``spectral`` it is a log-variance, on the
    scale of the global step-size action (half a log-std)."""
    return 1.0 if kind == "spectral" else 0.3


@dataclass
class EigenFrame:
    """Principal axes of a batch of covariances, in ascending order of variance.

    An eigenvector's sign is arbitrary, and so is the whole basis of a tied eigenvalue
    (an estimate from few points has rank < D, and all its empty directions tie).
    Everything read from a frame is therefore even in each vector and shared within a
    tie, so the policy sees the same thing whichever basis ``eigh`` returns."""

    vectors: Tensor  # (B, D, D), one axis per column
    log_var: Tensor  # (B, D) log of the variance relative to the mean variance
    share: Tensor  # (B, D, D) averages a per-axis quantity within each tie
    size: Tensor  # (B, D) number of axes in each axis's tie

    @classmethod
    @torch.no_grad()
    def of(cls, cov: Tensor) -> EigenFrame:
        val, vec = torch.linalg.eigh(cov.double())
        val = val.clamp_min(0.0)
        tol = _TIE_TOL[cov.dtype] * val[:, -1:]
        new_tie = (val[:, 1:] - val[:, :-1]) > tol
        tie = torch.cat([torch.zeros_like(new_tie[:, :1]), new_tie], dim=1).cumsum(dim=1)
        same = (tie.unsqueeze(2) == tie.unsqueeze(1)).double()
        size = same.sum(dim=-1)
        share = same / size.unsqueeze(-1)
        rel = val / val.mean(dim=-1, keepdim=True).clamp_min(torch.finfo(val.dtype).tiny)
        log_var = (share @ rel.unsqueeze(-1)).squeeze(-1).add(_LOG_FLOOR).log()
        return cls(vec, log_var, share, size)

    def tokens(self, dim_tokens: Tensor) -> Tensor:
        """Per-axis tokens (B, D, H): the coordinates' tokens averaged with weights
        ``U_jk^2``, how much of axis ``k`` lies along coordinate ``j``."""
        weights = self.share @ self.vectors.pow(2).transpose(-2, -1)
        return weights.to(dim_tokens.dtype) @ dim_tokens

    def features(self) -> Tensor:
        """What the tokens leave out (B, D, 2): each axis's variance and tie size."""
        return torch.stack([self.log_var, self.size.log()], dim=-1)

    def symmetric(self, along: Tensor) -> Tensor:
        """``U diag(a) U^T`` for per-axis numbers ``along`` (B, D). Tied axes all get
        their sum / sqrt(size): one number, with the noise of a single coordinate."""
        a = self.size.sqrt() * (self.share @ along.double().unsqueeze(-1)).squeeze(-1)
        return (self.vectors * a.unsqueeze(-2)) @ self.vectors.transpose(-2, -1)


def _reshape(cov: Tensor, s: Tensor) -> Tensor:
    """``C^(1/2) exp(S) C^(1/2)`` for a symmetric ``s`` (B, D, D)."""
    c = cov.double()
    s_val, s_vec = torch.linalg.eigh(s)
    c_val, c_vec = torch.linalg.eigh(c)
    root = (c_vec * c_val.clamp_min(0.0).sqrt().unsqueeze(-2)) @ c_vec.transpose(-2, -1)
    # exp(S) - I, so a zero S adds exactly nothing.
    change = torch.expm1(s_val.clamp(-_MAX_LOG_VAR, _MAX_LOG_VAR)).unsqueeze(-2)
    delta = root @ ((s_vec * change) @ s_vec.transpose(-2, -1)) @ root
    return (c + 0.5 * (delta + delta.transpose(-2, -1))).to(cov.dtype)


def apply_spectral(cov: Tensor, action: Tensor, frame: EigenFrame) -> Tensor:
    """``cov`` (B, D, D) changed by ``action`` (B, D, 2): column 0 is ``a``, in the order
    of ``frame``'s axes, column 1 is ``m``. ``frame`` is that of the prior's covariance."""
    along, per_coordinate = action.double().unbind(-1)
    return _reshape(cov, frame.symmetric(along) + torch.diag_embed(per_coordinate))


def apply_factor(cov: Tensor, factor: Tensor, scale2: Tensor, kind: str = "widen") -> Tensor:
    """``cov`` (B, D, D) changed by ``factor`` (B, D, R); ``scale2`` (B,) is the
    prior's mean variance, the unit of ``widen``."""
    if kind == "widen":
        return cov + scale2.reshape(-1, 1, 1) * factor @ factor.transpose(-2, -1)
    if kind != "reshape":
        raise ValueError(f"not a factor residual: {kind!r}")
    signs = curvature_signs(factor.shape[-1], torch.float64, factor.device)
    f = factor.double()
    return _reshape(cov, (f * signs) @ f.transpose(-2, -1))
