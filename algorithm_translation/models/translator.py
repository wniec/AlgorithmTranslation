"""Bidirectional translator between two optimizers.

Holds an encoder and a decoder head per algorithm. Translating A->B means
``Encoder_A`` then ``Head_B``; the produced B-state *reuses A's shared
population* (positions / values / best), since those are the fixed
"circumstances" of the switch — only the algorithm-specific fields are decoded.
"""

from __future__ import annotations

from torch import nn

from algorithm_translation.models.encoder import Latent, StateEncoder
from algorithm_translation.models.heads import StateDecoder
from algorithm_translation.models.norm import NormContext
from algorithm_translation.state.canonical import CanonicalState


def _with_specific(src: CanonicalState, algo: str, specific: dict) -> CanonicalState:
    """A new state: src's shared fields + freshly decoded specific fields."""
    return CanonicalState(
        algo=algo,
        positions=src.positions,
        values=src.values,
        best_x=src.best_x,
        best_y=src.best_y,
        specific=specific,
    )


class TranslatorPair(nn.Module):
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
        super().__init__()
        self.algo_a = algo_a
        self.algo_b = algo_b
        self.use_history = use_history
        self.cov_residual = cov_residual
        self.cov_only = cov_only
        self.encoders = nn.ModuleDict(
            {
                a: StateEncoder(a, hidden, n_layers, n_heads, use_history=use_history)
                for a in (algo_a, algo_b)
            }
        )
        self.decoders = nn.ModuleDict(
            {a: StateDecoder(a, hidden, cov_rank, cov_residual, cov_only) for a in (algo_a, algo_b)}
        )

    def zero_mean_init(self):
        """Make every decoder's mean action exactly 0 (``StateDecoder.zero_mean_init``)."""
        for dec in self.decoders.values():
            dec.zero_mean_init()

    # -- primitives ------------------------------------------------------- #

    def encode(self, state: CanonicalState, ctx: NormContext) -> Latent:
        return self.encoders[state.algo](state, ctx)

    def decode(
        self, z: Latent, target_algo: str, shared: CanonicalState, ctx: NormContext
    ) -> CanonicalState:
        specific = self.decoders[target_algo](z, shared, ctx)
        return _with_specific(shared, target_algo, specific)

    def translate(
        self, state: CanonicalState, target_algo: str, ctx: NormContext
    ) -> CanonicalState:
        z = self.encode(state, ctx)
        return self.decode(z, target_algo, state, ctx)

    def reconstruct(self, state: CanonicalState, ctx: NormContext) -> CanonicalState:
        return self.translate(state, state.algo, ctx)

    def other(self, algo: str) -> str:
        return self.algo_b if algo == self.algo_a else self.algo_a
