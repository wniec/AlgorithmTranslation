"""Computed warm starts: the target state a switch can derive without a network.

Some targets can build a sensible state from the handed-over population alone:
a CMA-ES search distribution (``cmaes``), BOBYQA's own quadratic model fit
(``bobyqa``, also used for L-BFGS, whose memory represents the same model).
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

* ``shift`` (D, ``n_shift``): per-coordinate shifts (BOBYQA gradient; CMA-ES
  uses three columns, mean and the evolution paths ``p_c`` / ``p_s``, see
  ``prior/cmaes.py``; the EDAs and MadDE two, see ``prior/eda.py`` and
  ``prior/madde.py``), passed to
  ``build`` as (B, D) when there is one column, (B, D, n_shift) when there are
  more, and None when ``n_shift`` is 0 (L-BFGS);
* ``factor`` (D, R): a low-rank term added to the matrix: PSD ``F F^T`` for a
  covariance (CMA-ES, AMaLGaM), signed ``F diag(+1, -1, ...) F^T`` for BOBYQA's
  Hessian, which may be indefinite; omitted when the rank is 0 or the prior has no
  matrix (``uses_factor=False``);
  With ``cov_residual="reshape"`` a covariance is stretched and narrowed instead, and
  with ``"spectral"`` the block is (D, 2): log-variance changes along the prior's
  principal axes and along the coordinates (``prior/residual.py``);
* ``scalars`` (``n_scalar``,): global log-scale shifts; omitted when there are none
  (MadDE).

A translated state is normally decoded on the source's population and resized
to the target's afterwards. A prior with ``fit_target_population`` (BOBYQA)
is instead built on the population the target will receive
(``target_population``): BOBYQA's model is fitted to, and its residual
projected against, exactly the points BOBYQA starts from. Its action has no
per-particle part, so its size does not depend on the population either way.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from torch import Tensor

from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior.bobyqa import (
    bobyqa_from_action,
    bobyqa_specific,
    lbfgs_from_action,
)
from algorithm_translation.models.prior.cmaes import (
    PRIOR_BLEND,
    cmaes_frame,
    cmaes_from_action,
    cmaes_specific,
    prior_distribution,
)
from algorithm_translation.models.prior.eda import (
    amalgam_frame,
    amalgam_from_action,
    umda_from_action,
)
from algorithm_translation.models.prior.madde import madde_from_action
from algorithm_translation.models.prior.residual import COV_RESIDUALS, EigenFrame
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
    "bobyqa_specific",
    "cmaes_specific",
    "computed_specific",
    "has_prior",
    "prior_distribution",
    "prior_native",
    "source_distribution",
    "source_marginals",
    "target_population",
]

# build(state, ctx, shift, factor, scalars) -> raw specific fields; any block
# may be None (no residual). Targets with a full search covariance also take
# ``cov_residual``.
Build = Callable[..., dict[str, Tensor]]


@dataclass(frozen=True)
class Prior:
    n_scalar: int
    build: Build
    n_shift: int = 1
    uses_factor: bool = True
    fit_target_population: bool = False
    # Principal axes of the prior's covariance, for targets with a full one.
    frame: Callable[[CanonicalState], EigenFrame] | None = None


PRIORS: dict[str, Prior] = {
    "CMAES": Prior(n_scalar=2, build=cmaes_from_action, n_shift=3, frame=cmaes_frame),
    "BOBYQA": Prior(n_scalar=2, build=bobyqa_from_action, fit_target_population=True),
    "UMDA": Prior(n_scalar=1, build=umda_from_action, n_shift=2, uses_factor=False),
    "AMALGAM": Prior(n_scalar=2, build=amalgam_from_action, n_shift=2, frame=amalgam_frame),
    "MADDE": Prior(n_scalar=0, build=madde_from_action, n_shift=2, uses_factor=False),
    # L-BFGS shares BOBYQA's model prior, but its action is only the two global
    # log-scales (curvature, step cap): it soon replaces a translated gradient
    # and Hessian with its own measurements, so per-coordinate residuals would
    # barely reach the reward.
    "LBFGS": Prior(n_scalar=2, build=lbfgs_from_action, n_shift=0, uses_factor=False),
}



def has_prior(algo: str) -> bool:
    return algo in PRIORS


def computed_specific(
    target_algo: str, state: CanonicalState, ctx: NormContext
) -> dict[str, Tensor]:
    """The prior's specific fields for ``target_algo`` from a batched state."""
    return PRIORS[target_algo].build(state, ctx, None, None, None)


def target_population(
    target_algo: str,
    batch: CanonicalState,
    n_target: int | None,
    rng: np.random.Generator,
    pool=None,
) -> CanonicalState:
    """The shared population a single-sample ``batch`` hands to ``target_algo``:
    resized to ``n_target`` (a larger one filled from the source's hand-off
    ``pool``, ``resample_population``) when the target's prior is fitted on the
    target's own population (``Prior.fit_target_population``), else ``batch``
    itself.
    Only the shared fields are kept; the source's specific fields are not
    needed to build such a prior."""
    prior = PRIORS.get(target_algo)
    if prior is None or not prior.fit_target_population or n_target in (None, batch.n):
        return batch
    shared = CanonicalState(
        target_algo, batch.positions, batch.values, batch.best_x, batch.best_y, {}
    ).index(0)
    return collate([resample_population(shared, n_target, rng, pool)])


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
    ctx = NormContext.from_shared(batch.positions, batch.values)
    pool = native_pool(native)
    batch = target_population(target_algo, batch, n_target, rng, pool)
    state = CanonicalState(
        target_algo,
        batch.positions,
        batch.values,
        batch.best_x,
        batch.best_y,
        computed_specific(target_algo, batch, ctx),
    ).index(0)
    if n_target is not None and n_target != state.n:
        state = resample_population(state, n_target, rng, pool)
    return from_canonical(state)
