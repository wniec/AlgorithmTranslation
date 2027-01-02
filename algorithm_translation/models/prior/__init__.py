"""Computed warm starts: the target state a switch can derive without a network.

Some targets can build a sensible state from the handed-over population alone:
a CMA-ES search distribution (``cmaes``), an EDA's own estimate (``eda``), MadDE's
archive (``madde``).
When both the source and the target keep a search covariance (a
``Role.COVARIANCE`` field: CMA-ES, AMaLGaM), the prior takes the source's own
distribution instead of an estimate from the points (``source``); a target
with a diagonal distribution (a ``Role.STD`` field: UMDA) takes that
covariance's per-coordinate marginals.
For those, the decoder head predicts only a residual around the computed prior,
and a zero action reproduces it exactly. That makes the prior both the starting
point of training and the ``relative`` reward's baseline.

Every prior has the same action layout, so the decoder handles all of them the
same way:

* ``shift`` (D, ``n_shift``): per-coordinate shifts (CMA-ES uses three columns,
  mean and the evolution paths ``p_c`` / ``p_s``, see ``prior/cmaes.py``; the EDAs and
  MadDE two, see ``prior/eda.py`` and ``prior/madde.py``); None with ``cov_only``;
* ``factor`` (D, R): a low-rank term ``F F^T`` added to the covariance (CMA-ES,
  AMaLGaM); omitted when the rank is 0 or the prior has none (``uses_factor=False``).
  With ``cov_residual="reshape"`` a covariance is stretched and narrowed instead
  (``prior/residual.py``);
* ``scalars`` (``n_scalar``,): global log-scale shifts; omitted when there are none
  (MadDE).

A translated state is decoded on the source's population and resized to the target's
afterwards.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from torch import Tensor

from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior.cmaes import (
    PRIOR_BLEND,
    cmaes_from_action,
    cmaes_specific,
    prior_distribution,
)
from algorithm_translation.models.prior.eda import amalgam_from_action, umda_from_action
from algorithm_translation.models.prior.madde import madde_from_action
from algorithm_translation.models.prior.residual import COV_RESIDUALS
from algorithm_translation.models.prior.source import source_distribution, source_marginals
from algorithm_translation.state.canonical import (
    CanonicalState,
    collate,
    from_canonical,
    native_pool,
    resample_population,
    to_canonical,
)

__all__ = [
    "COV_RESIDUALS",
    "PRIORS",
    "PRIOR_BLEND",
    "Prior",
    "cmaes_specific",
    "computed_specific",
    "has_prior",
    "prior_distribution",
    "prior_native",
    "source_distribution",
    "source_marginals",
]

# build(state, ctx, shift, factor, scalars) -> raw specific fields; any block
# may be None (no residual). Targets with a full search covariance also take
# ``cov_residual``.
Build = Callable[..., dict[str, Tensor]]


@dataclass(frozen=True)
class Prior:
    n_scalar: int
    build: Build
    n_shift: int
    uses_factor: bool = True


PRIORS: dict[str, Prior] = {
    "CMAES": Prior(n_scalar=2, build=cmaes_from_action, n_shift=3),
    "UMDA": Prior(n_scalar=1, build=umda_from_action, n_shift=2, uses_factor=False),
    "AMALGAM": Prior(n_scalar=2, build=amalgam_from_action, n_shift=2),
    "MADDE": Prior(n_scalar=0, build=madde_from_action, n_shift=2, uses_factor=False),
}


def has_prior(algo: str) -> bool:
    return algo in PRIORS


def computed_specific(
    target_algo: str, state: CanonicalState, ctx: NormContext
) -> dict[str, Tensor]:
    """The prior's specific fields for ``target_algo`` from a batched state."""
    return PRIORS[target_algo].build(state, ctx, None, None, None)


def prior_native(
    source_algo: str,
    native: dict,
    target_algo: str,
    n_target: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict:
    """Native warm-start dict for ``target_algo`` computed from a source
    optimizer's native state, resized to the target's population like a
    translated action."""
    rng = rng or np.random.default_rng(0)
    batch = collate([to_canonical(source_algo, native)])
    ctx = NormContext.from_state(batch)
    state = CanonicalState(
        target_algo,
        batch.positions,
        batch.values,
        batch.best_x,
        batch.best_y,
        computed_specific(target_algo, batch, ctx),
    ).index(0)
    if n_target is not None and n_target != state.n:
        state = resample_population(state, n_target, rng, native_pool(native))
    return from_canonical(state)
