"""Per-algorithm decoder head.

Consumes the shared latent ``z`` and the shared population being handed over
(positions + normalization context) and emits that algorithm's specific fields in
raw units, in one of two ways:

* **with a computed prior** (``algorithm_translation/models/prior``: every target with
  a distribution or a model) the state is computed from the handed-over points and
  the head only predicts a residual around it: per-coordinate shifts
  (``pd``: D x n_shift; CMA-ES: mean and both evolution paths), a low-rank matrix
  factor (``cov_L``: D x rank) and a few global log-scale shifts (``scalar``). A zero
  action reproduces the computed state exactly.
* **per particle** (SPSO's velocities and personal bests, ``ppd``: N x D x fields):
  a per-cell MLP whose query for particle *i*, dimension *j* is
  ``concat(dim_token_j, normalized position x_ij)``, so the decoded fields are
  grounded in the actual swarm and the head stays equivariant over both particles
  and coordinates.

The head exposes an **action interface** for the RL trainer: ``action_mean``
returns the flat normalized coordinates an RL policy puts a Gaussian over, and
``build_state`` rebuilds the raw fields from (possibly noised) coordinates. The
deterministic translation is ``build_state`` of the mean.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from algorithm_translation.models.encoder import Latent
from algorithm_translation.models.layers import MLP
from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior import COV_RESIDUALS, PRIORS
from algorithm_translation.state.canonical import CanonicalState
from algorithm_translation.state.schema import Struct, get_spec, has_covariance


class StateDecoder(nn.Module):
    def __init__(
        self,
        algo: str,
        hidden: int = 64,
        cov_rank: int = 4,
        cov_residual: str = "widen",
        cov_only: bool = False,
    ):
        """``cov_residual`` (``prior/residual.py``) and ``cov_only`` (the action is the
        covariance factor alone; mean, paths and scales stay at the prior) apply to
        targets with a full search covariance and are ignored for the others."""
        super().__init__()
        if cov_residual not in COV_RESIDUALS:
            raise ValueError(f"cov_residual must be one of {COV_RESIDUALS}, got {cov_residual!r}")
        self.algo = algo
        self.hidden = hidden
        self.cov_rank = cov_rank
        self.prior = PRIORS.get(algo)
        spec = get_spec(algo)
        self.ppd_fields = [f for f in spec.specific if f.struct is Struct.PER_PARTICLE_PER_DIM]

        keeps_cov = self.prior is not None and has_covariance(algo)
        self.cov_residual = cov_residual if keeps_cov else "widen"
        self.cov_only = bool(cov_only) and keeps_cov
        if self.cov_only and cov_rank < 1:
            raise ValueError("cov_only needs cov_rank >= 1: there is nothing else to decode")

        if self.prior is None:
            undecoded = set(spec.specific) - set(self.ppd_fields)
            if undecoded:
                names = sorted(f.name for f in undecoded)
                raise NotImplementedError(f"{algo}: {names} need a computed prior (models/prior)")
            self.n_shift = self.n_scalar = 0
            self.uses_factor = False
            if self.ppd_fields:
                # input: dim-token (H) + normalized position scalar (1)
                self.ppd_head = MLP([hidden + 1, hidden, len(self.ppd_fields)])
        else:
            self.n_shift = 0 if self.cov_only else self.prior.n_shift
            self.n_scalar = 0 if self.cov_only else self.prior.n_scalar
            self.uses_factor = self.prior.uses_factor and cov_rank > 0
            if self.n_shift:
                self.pd_head = nn.Linear(hidden, self.n_shift)
            if self.uses_factor:
                self.factor_head = nn.Linear(hidden, cov_rank)
            if self.n_scalar:
                self.scalar_head = nn.Linear(hidden, self.n_scalar)
        self._small_init()

    def _last_layers(self) -> list[nn.Linear]:
        """The output layer of each head."""
        return [m if isinstance(m, nn.Linear) else m.net[-1] for m in self.children()]

    def _small_init(self):
        """Start near zero so initial decoded fields (in normalized space) are
        small — keeps the first training steps stable."""
        for last in self._last_layers():
            nn.init.zeros_(last.bias)
            last.weight.data.mul_(0.01)

    @torch.no_grad()
    def zero_action(self):
        """Zero every output layer, so the mean action is exactly 0 for every state:
        the computed prior, for a target that has one. A reference for probes and
        tests; training starts from ``_small_init``."""
        for last in self._last_layers():
            last.weight.zero_()
            last.bias.zero_()

    # ------------------------------------------------------------------ #
    # action coordinate layout                                            #
    # ------------------------------------------------------------------ #

    def layout(self, D: int, N: int) -> list[tuple[str, tuple[int, ...]]]:
        """Ordered (segment-name, per-sample shape) of the flat action vector."""
        if self.prior is None:
            return [("ppd", (N, D, len(self.ppd_fields)))] if self.ppd_fields else []
        segs: list[tuple[str, tuple[int, ...]]] = []
        if self.n_shift:
            segs.append(("pd", (D, self.n_shift)))
        if self.uses_factor:
            segs.append(("cov_L", (D, self.cov_rank)))
        if self.n_scalar:
            segs.append(("scalar", (self.n_scalar,)))
        return segs

    def action_dim(self, D: int, N: int) -> int:
        return sum(math.prod(shape) for _, shape in self.layout(D, N))

    def segment_names(self) -> list[str]:
        """Ordered segment names of the flat action. Which segments exist depends
        only on the algorithm's schema — D and N change their *sizes*, not their
        presence — so this is a fixed, small per-algorithm list. The RL policy
        uses it to give each field kind its own exploration std."""
        return [name for name, _ in self.layout(1, 1)]

    def split(self, coords: Tensor, D: int, N: int) -> dict[str, Tensor]:
        """Flat action ``coords`` (B, A) cut into its segments, each (B, *shape)."""
        out, off = {}, 0
        for name, shape in self.layout(D, N):
            size = math.prod(shape)
            out[name] = coords[:, off : off + size].reshape(-1, *shape)
            off += size
        return out

    # ------------------------------------------------------------------ #
    # decoding                                                            #
    # ------------------------------------------------------------------ #

    def action_mean(self, z: Latent, positions: Tensor, ctx: NormContext) -> Tensor:
        """Flat normalized action-mean coordinates, shape (B, action_dim)."""
        tokens = z.dim_tokens  # (B, D, H)
        B, D, _ = tokens.shape
        if self.prior is None:
            if not self.ppd_fields:
                return tokens.new_zeros(B, 0)
            N = positions.shape[1]
            pos_n = ctx.normalize(positions, Struct.PER_PARTICLE_PER_DIM, True)
            cells = torch.cat(
                [tokens.unsqueeze(1).expand(B, N, D, self.hidden), pos_n.unsqueeze(-1)], dim=-1
            )
            return self.ppd_head(cells).reshape(B, -1)  # (B, N*D*n_ppd)
        parts = []
        if self.n_shift:
            parts.append(self.pd_head(tokens).reshape(B, -1))  # (B, D*n_shift)
        if self.uses_factor:
            parts.append(self.factor_head(tokens).reshape(B, -1))  # (B, D*rank)
        if self.n_scalar:
            parts.append(self.scalar_head(z.global_vec))  # (B, n_scalar)
        return torch.cat(parts, dim=-1)

    def build_state(
        self, coords: Tensor, ctx: NormContext, shared: CanonicalState
    ) -> dict[str, Tensor]:
        """Rebuild raw specific fields from flat (possibly noised) action coords.
        ``shared`` is the source state the action was decoded for."""
        coords = coords.to(shared.positions.dtype)
        seg = self.split(coords, ctx.center.shape[-1], shared.n)
        if self.prior is None:
            if not self.ppd_fields:
                return {}
            return {
                f.name: ctx.denormalize_field(seg["ppd"][..., i], f)
                for i, f in enumerate(self.ppd_fields)
            }
        kwargs = {"cov_residual": self.cov_residual} if has_covariance(self.algo) else {}
        blocks = (seg.get(name) for name in ("pd", "cov_L", "scalar"))
        return self.prior.build(shared, ctx, *blocks, **kwargs)
