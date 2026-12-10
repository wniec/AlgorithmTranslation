"""The source's own search distribution, when it can serve as a target's prior.

An optimizer that keeps a full search covariance declares it in its
``StateSpec`` (``Role.COVARIANCE``, with ``Role.MEAN`` for its centre and an
optional ``Role.COV_SCALE`` multiplier). When both the source and the target
declare one, the target's prior takes the source's distribution as it is,
instead of re-estimating one from the handed-over points: the source has
already adapted it, and a few points (CMA-ES hands over 6-12) cannot recover
it. A zero action then reproduces the source's distribution.

Everything else (sources or targets without a covariance) keeps the estimate
from the points.
"""

from __future__ import annotations

from torch import Tensor

from algorithm_translation.state.canonical import CanonicalState
from algorithm_translation.state.schema import Role, get_spec, has_covariance


def source_distribution(
    state: CanonicalState, target_algo: str
) -> tuple[Tensor | None, Tensor] | None:
    """``(mean, cov)`` of the source's search distribution, batched (B, D) and
    (B, D, D), when both ``state.algo`` and ``target_algo`` keep a covariance
    and ``state`` carries it; else None. ``cov`` includes the ``COV_SCALE``
    multiplier, so it is the covariance the source would sample from next.
    ``mean`` is None when the source declares no ``Role.MEAN`` field."""
    if not (has_covariance(state.algo) and has_covariance(target_algo)):
        return None
    spec = get_spec(state.algo)
    cov_field = spec.with_role(Role.COVARIANCE)
    if cov_field.name not in state.specific:
        return None  # e.g. a shared-only state (``target_population``)
    cov = state.specific[cov_field.name]
    cov = 0.5 * (cov + cov.transpose(-2, -1))

    scale_field = spec.with_role(Role.COV_SCALE)
    if scale_field is not None and scale_field.name in state.specific:
        cov = cov * state.specific[scale_field.name].reshape(-1, 1, 1)

    mean_field = spec.with_role(Role.MEAN)
    mean = None
    if mean_field is not None and mean_field.name in state.specific:
        mean = state.specific[mean_field.name]
    return mean, cov


__all__ = ["source_distribution"]
