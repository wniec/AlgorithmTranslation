"""Translator from one optimizer's state to another's.

An encoder for the source and a decoder head for the target. The produced target
state *reuses the source's population* (positions / values / best), since those
are the fixed "circumstances" of the switch: only the target's specific fields
are decoded.
"""

from __future__ import annotations

import numpy as np
from torch import Tensor, nn

from algorithm_translation.models.encoder import Latent, StateEncoder
from algorithm_translation.models.heads import StateDecoder
from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior import target_population
from algorithm_translation.state.canonical import CanonicalState, resample_population


class Translator(nn.Module):
    def __init__(
        self,
        algo_a: str,
        algo_b: str,
        hidden: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        cov_rank: int = 4,
        use_history: bool = False,
        cov_residual: str = "widen",
        cov_only: bool = False,
    ):
        """Translates ``algo_a`` (the source) into ``algo_b`` (the target)."""
        super().__init__()
        self.algo_a = algo_a
        self.algo_b = algo_b
        self.use_history = use_history
        self.cov_residual = cov_residual
        self.cov_only = cov_only
        self.encoder = StateEncoder(algo_a, hidden, n_layers, n_heads, use_history=use_history)
        self.decoder = StateDecoder(algo_b, hidden, cov_rank, cov_residual, cov_only)

    def encode(self, state: CanonicalState, ctx: NormContext) -> Latent:
        if state.algo != self.algo_a:
            raise ValueError(f"translates {self.algo_a} states, got a {state.algo} state")
        z = self.encoder(state, ctx)
        z.frame = self.decoder.frame(state)
        return z

    def build(self, coords: Tensor, state: CanonicalState, ctx: NormContext) -> CanonicalState:
        """The target state for action ``coords``, on ``state``'s population."""
        return CanonicalState(
            algo=self.algo_b,
            positions=state.positions,
            values=state.values,
            best_x=state.best_x,
            best_y=state.best_y,
            specific=self.decoder.build_state(coords, ctx, state),
        )

    def translate(self, state: CanonicalState, ctx: NormContext) -> CanonicalState:
        coords = self.decoder.action_mean(self.encode(state, ctx), state.positions, ctx)
        return self.build(coords, state, ctx)

    def hand_off(
        self,
        coords: Tensor,
        batch: CanonicalState,
        ctx: NormContext,
        n_target: int | None,
        rng: np.random.Generator,
        pool=None,
    ) -> CanonicalState:
        """The un-batched state handed to the target for one action ``coords``
        (1, A), decoded from the single-sample ``batch``, with a population of
        ``n_target`` points (None: the source's).

        A target whose prior is fitted on its own population (BOBYQA) is decoded on
        the resized one, every other target on the source's and resized after. A
        larger population is filled from the source's hand-off ``pool``
        (``native_pool``)."""
        batch = target_population(self.algo_b, batch, n_target, rng, pool)
        out = self.build(coords, batch, ctx).index(0)
        if n_target is not None and n_target != out.n:
            out = resample_population(out, n_target, rng, pool)
        return out
