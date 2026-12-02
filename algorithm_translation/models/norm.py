"""Per-sample normalization derived from the shared population.

All state fields live in problem coordinates (BBOB domain, often [-5, 5]) with
objective values spanning many orders of magnitude. The model works in a
normalized frame instead: positions are centred on the population mean and
scaled by a single robust scale; displacements (velocities, evolution paths)
are scaled; the covariance scales by ``scale**2``.

Crucially the normalization context is computed from the **shared** fields
(``positions`` / ``values``), which are held fixed through a translation, so
the same context normalizes the A-state and the translated B-state. The
context is per-dim for the centre (permutes with coordinate axes) and a single
scalar for the scale (permutation-invariant), which keeps the whole pipeline
equivariant to coordinate permutations.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from algorithm_translation.state.schema import Struct

_EPS = 1e-6
# BBOB lives in [-5, 5]; floor the population scale well above zero so a
# degenerate (collapsed-to-a-point) population can't make normalized quantities
# explode. Clip normalized values to a sane band for the same reason — this
# bounds the encoder inputs and the critic without
# touching the raw states fed to the optimizers (denormalize is left exact).
_SCALE_FLOOR = 1e-2
_CLIP = 50.0


@dataclass
class NormContext:
    center: Tensor  # (B, D) per-dim population centre
    scale: Tensor  # (B,)   single robust scale
    val_mean: Tensor  # (B,) value mean (for standardizing objective features)
    val_std: Tensor  # (B,)

    @classmethod
    def from_shared(cls, positions: Tensor, values: Tensor) -> NormContext:
        # positions (B, N, D), values (B, N)
        center = positions.mean(dim=-2)  # (B, D)
        centered = positions - center.unsqueeze(-2)
        scale = centered.pow(2).mean(dim=(-2, -1)).sqrt().clamp_min(_SCALE_FLOOR)  # (B,)
        # Value statistics over the finite values only: an unevaluated point
        # (inf, e.g. a budget-truncated BOBYQA cold start) carries no value and
        # must not turn the whole context into NaN. Its normalized value then
        # clips to the top of the band, i.e. "worse than everything seen".
        # Same unbiased std as ``Tensor.std`` when every value is finite; a row
        # with fewer than two finite values gets std _EPS (and mean 0 if none).
        finite = torch.isfinite(values)
        n = finite.sum(dim=-1)
        v = torch.where(finite, values, torch.zeros_like(values))
        val_mean = v.sum(dim=-1) / n.clamp_min(1)
        dev = torch.where(finite, values - val_mean.unsqueeze(-1), torch.zeros_like(values))
        var = dev.pow(2).sum(dim=-1) / (n - 1).clamp_min(1)
        val_std = var.sqrt().clamp_min(_EPS)
        return cls(center, scale, val_mean, val_std)

    # -- broadcasting helpers -------------------------------------------- #

    def _c(self, ndim: int) -> Tensor:
        # center reshaped to broadcast against a (..., D) tensor with `ndim` dims
        if ndim == 2:  # (B, D)
            return self.center
        if ndim == 3:  # (B, N, D)
            return self.center.unsqueeze(-2)
        raise ValueError(ndim)

    def _s(self, ndim: int) -> Tensor:
        return self.scale.reshape((-1,) + (1,) * (ndim - 1))

    # -- field (de)normalization ----------------------------------------- #

    def normalize(self, t: Tensor, struct: Struct, position_like: bool) -> Tensor:
        if struct is Struct.MATRIX:  # (B, D, D)
            out = t / self.scale.reshape(-1, 1, 1).pow(2)
        elif struct is Struct.SCALAR:  # (B,) e.g. sigma -> log(sigma / scale)
            out = torch.log((t / self.scale).clamp_min(_EPS))
        elif struct is Struct.PER_PARTICLE:  # value-like feature
            out = (t - self.val_mean.unsqueeze(-1)) / self.val_std.unsqueeze(-1)
        elif position_like:  # PER_DIM (B,D) or PER_PARTICLE_PER_DIM (B,N,D)
            out = (t - self._c(t.dim())) / self._s(t.dim())
        else:  # displacement
            out = t / self._s(t.dim())
        return out.clamp(-_CLIP, _CLIP)

    def _derivative_unit(self, order: int, ndim: int) -> Tensor:
        unit = self.val_std / self.scale.pow(order)
        return unit.reshape((-1,) + (1,) * (ndim - 1))

    def normalize_field(self, t: Tensor, field) -> Tensor:
        """``normalize`` for a schema ``Field``, in the right units for objective
        derivatives (``DERIVATIVE_ORDER``)."""
        order = DERIVATIVE_ORDER.get(field.name)
        if order is not None:
            return (t / self._derivative_unit(order, t.dim())).clamp(-_CLIP, _CLIP)
        if field.name in DIMENSIONLESS:
            return torch.log(t.clamp_min(_EPS)).clamp(-_CLIP, _CLIP)
        return self.normalize(t, field.struct, field.name in POSITION_LIKE)

    def denormalize_field(self, t: Tensor, field) -> Tensor:
        """Inverse of ``normalize_field`` (without the clip)."""
        order = DERIVATIVE_ORDER.get(field.name)
        if order is not None:
            return t * self._derivative_unit(order, t.dim())
        if field.name in DIMENSIONLESS:
            return torch.exp(t)
        return self.denormalize(t, field.struct, field.name in POSITION_LIKE)

    def denormalize(self, t: Tensor, struct: Struct, position_like: bool) -> Tensor:
        if struct is Struct.MATRIX:
            return t * self.scale.reshape(-1, 1, 1).pow(2)
        if struct is Struct.SCALAR:
            return torch.exp(t) * self.scale
        if struct is Struct.PER_PARTICLE:
            return t * self.val_std.unsqueeze(-1) + self.val_mean.unsqueeze(-1)
        if position_like:
            return t * self._s(t.dim()) + self._c(t.dim())
        return t * self._s(t.dim())


# Position-like canonical fields (centre + scale); everything else is a
# displacement (scale only), a matrix, or a scalar.
POSITION_LIKE = {"positions", "best_x", "pbest_x", "nbest_x", "mean", "archive"}
# Derivatives of the objective (field -> order): a gradient is value/position,
# a Hessian value/position^2, so they are scaled by the value spread and the
# population's spread rather than treated as a displacement or a covariance.
DERIVATIVE_ORDER = {"grad": 1, "hessian": 2}
# Positive scalars without a unit (AMaLGaM's distribution multiplier): encoded
# as a plain log, not relative to the population's spread like a step size.
DIMENSIONLESS = {"c_mult"}
