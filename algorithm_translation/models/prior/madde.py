"""MadDE's computed warm start: an external archive filled with the population.

A target that receives only the population starts with an empty archive. No action on
points decodes to "no points", so the prior is the nearest archive that has some: its
slots cycle through the source's population. MadDE draws its difference vectors from the
population and the archive together, so copies of the population leave that pool almost
as it was.

The action is one shift and one log-scale per coordinate, shared by every slot (2 D
numbers, whatever the population size): the copied cloud is moved, and stretched about
the population mean. MadDE subtracts archive points in its mutations, so the shift gives
them a common direction and the scale their step length. A zero action is the prior.
"""

from __future__ import annotations

import torch
from torch import Tensor

from algorithm_translation.models.norm import NormContext
from algorithm_translation.optimizers.DE import ARATE
from algorithm_translation.state.canonical import CanonicalState

# Size of a unit action coordinate (as in the EDA priors), and the largest log-scale.
_SHIFT_STEP = 0.5
_LOG_STEP = 0.5
_MAX_LOG = 3.0


def population_archive(positions: Tensor) -> Tensor:
    """The archive (B, M, D) of a batched population (B, N, D), at MadDE's capacity:
    slot i is individual i mod N."""
    n = positions.shape[1]
    m = max(1, int(round(ARATE * n)))
    return positions[:, torch.arange(m, device=positions.device) % n]


def madde_from_action(
    state: CanonicalState,
    ctx: NormContext,
    shift: Tensor | None,
    factor: Tensor | None,
    scalars: Tensor | None,
) -> dict[str, Tensor]:
    archive = population_archive(state.positions)
    if shift is not None:
        move = _SHIFT_STEP * ctx.scale[:, None] * shift[..., 0]
        # expm1: exactly the prior at 0.
        stretch = torch.expm1((_LOG_STEP * shift[..., 1]).clamp(-_MAX_LOG, _MAX_LOG))
        offset = archive - ctx.center.unsqueeze(1)
        archive = archive + stretch.unsqueeze(1) * offset + move.unsqueeze(1)
    return {"archive": archive}
