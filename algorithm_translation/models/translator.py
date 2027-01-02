"""Translator from one optimizer's state to another's.

An encoder for the source and a decoder head for the target. The produced target
state *reuses the source's population* (positions / values / best), since those
are the fixed "circumstances" of the switch: only the target's specific fields
are decoded.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from algorithm_translation.models.encoder import Latent, StateEncoder
from algorithm_translation.models.heads import StateDecoder
from algorithm_translation.models.norm import NormContext
from algorithm_translation.state.canonical import CanonicalState, collate, resample_population


class Translator(nn.Module):
    def __init__(
        self,
        algo_a: str,
        algo_b: str,
        hidden: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        cov_rank: int = 4,
        cov_residual: str = "widen",
        cov_only: bool = False,
    ):
        """Translates ``algo_a`` (the source) into ``algo_b`` (the target)."""
        super().__init__()
        self.algo_a = algo_a
        self.algo_b = algo_b
        self.encoder = StateEncoder(algo_a, hidden, n_layers, n_heads)
        self.decoder = StateDecoder(algo_b, hidden, cov_rank, cov_residual, cov_only)

    def encode(self, state: CanonicalState, ctx: NormContext) -> Latent:
        if state.algo != self.algo_a:
            raise ValueError(f"translates {self.algo_a} states, got a {state.algo} state")
        return self.encoder(state, ctx)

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

    def mean_action(self, batch: CanonicalState, ctx: NormContext) -> Tensor:
        """The deterministic action (B, A) for a batched source state."""
        return self.decoder.action_mean(self.encode(batch, ctx), batch.positions, ctx)

    def translate(self, batch: CanonicalState, ctx: NormContext) -> CanonicalState:
        """The batched target state of the mean action, on the source's population."""
        return self.build(self.mean_action(batch, ctx), batch, ctx)

    @torch.no_grad()
    def hand_off_mean(
        self,
        state: CanonicalState,
        n_target: int | None = None,
        rng: np.random.Generator | None = None,
        pool=None,
    ) -> tuple[CanonicalState, Tensor]:
        """The un-batched hand-off of the mean action for an un-batched source
        ``state`` (``hand_off``), and that action (A,): the flat normalized
        coordinates, for a target with a computed prior the residual around it."""
        batch = collate([state])
        ctx = NormContext.from_state(batch)
        coords = self.mean_action(batch, ctx)
        rng = rng if rng is not None else np.random.default_rng(0)
        return self.hand_off(coords, batch, ctx, n_target, rng, pool), coords[0]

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
        ``n_target`` points (None: the source's): decoded on the source's population
        and resized after, a larger one filled from the source's hand-off ``pool``
        (``native_pool``)."""
        out = self.build(coords, batch, ctx).index(0)
        if n_target is not None and n_target != out.n:
            out = resample_population(out, n_target, rng, pool)
        return out
