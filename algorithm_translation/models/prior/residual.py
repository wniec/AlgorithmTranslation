"""How a low-rank factor changes a computed search covariance (CMA-ES, AMaLGaM).

* ``widen`` (default): ``C + scale^2 F F^T``. It only adds variance, so a factor of
  rank R cannot narrow one direction relative to all others once ``D > R + 1``.
* ``reshape``: ``C^(1/2) exp(S) C^(1/2)`` with ``S = F diag(+1, -1, ...) F^T``. It
  stretches along the positive columns and narrows along the negative ones, in
  units of the prior's own spread, and stays positive definite. Rank >= 2 is
  needed to narrow. The symmetric square root (not a Cholesky factor) keeps it
  equivariant to the order of the coordinates.

A zero factor leaves the covariance exactly unchanged in both.
"""

from __future__ import annotations

import torch
from torch import Tensor

COV_RESIDUALS = ("widen", "reshape")
# Bound on each eigenvalue of S: a variance changes at most by e^(+-6) per axis.
_MAX_LOG_VAR = 6.0


def curvature_signs(rank: int, dtype=None, device=None) -> Tensor:
    """Fixed signs of the factor columns, alternating ``+1, -1, +1, ...``: ``F diag(s) F^T``
    stretches along the even columns and narrows along the odd ones, at no extra action
    coordinates. Rank 1 can only stretch."""
    s = torch.ones(rank, dtype=dtype, device=device)
    s[1::2] = -1.0
    return s


def apply_factor(cov: Tensor, factor: Tensor, scale2: Tensor, kind: str = "widen") -> Tensor:
    """``cov`` (B, D, D) changed by ``factor`` (B, D, R); ``scale2`` (B,) is the
    prior's mean variance, the unit of ``widen``."""
    if kind == "widen":
        return cov + scale2.reshape(-1, 1, 1) * factor @ factor.transpose(-2, -1)
    if kind != "reshape":
        raise ValueError(f"unknown covariance residual {kind!r}; known: {COV_RESIDUALS}")
    signs = curvature_signs(factor.shape[-1], torch.float64, factor.device)
    f, c = factor.double(), cov.double()
    s_val, s_vec = torch.linalg.eigh((f * signs) @ f.transpose(-2, -1))
    c_val, c_vec = torch.linalg.eigh(c)
    root = (c_vec * c_val.clamp_min(0.0).sqrt().unsqueeze(-2)) @ c_vec.transpose(-2, -1)
    # exp(S) - I, so a zero factor adds exactly nothing.
    change = torch.expm1(s_val.clamp(-_MAX_LOG_VAR, _MAX_LOG_VAR)).unsqueeze(-2)
    delta = root @ ((s_vec * change) @ s_vec.transpose(-2, -1)) @ root
    return (c + 0.5 * (delta + delta.transpose(-2, -1))).to(cov.dtype)
