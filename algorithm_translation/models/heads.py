"""Per-algorithm decoder head.

Consumes the shared latent ``z`` and the shared population being handed over
(positions + normalization context) and emits that algorithm's specific fields in raw units:

* PER_PARTICLE_PER_DIM (velocity, personal-best positions): a per-cell MLP whose
  query for particle *i*, dimension *j* is ``concat(dim_token_j, normalized
  position x_ij)`` — so generated velocities are grounded in the actual swarm
  and the head stays equivariant over both particles and coordinates.

Targets with a computed prior (``algorithm_translation/models/prior``: every target
with a distribution or a model) are the exception: the state is computed from the
handed-over points and the head only predicts a residual
around it — per-coordinate shifts (D x n_shift; CMA-ES: mean and both evolution
paths), a low-rank matrix factor (D x rank) and a few global log-scale shifts.
The action is therefore ``(n_shift + rank) * D + n_scalar`` numbers (with the
``spectral`` covariance residual, 2 in place of the rank) and a zero
action reproduces the computed state exactly.

The head also exposes an **action interface** for the RL trainer:
``action_mean`` returns the flat normalized coordinates an RL policy puts a
Gaussian over, and ``build_state`` rebuilds the raw fields from (possibly
noised) coordinates. The deterministic translation is ``build_state`` of the mean.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from algorithm_translation.models.encoder import Latent
from algorithm_translation.models.layers import MLP
from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior import COV_RESIDUALS, PRIORS
from algorithm_translation.models.prior.residual import EigenFrame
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
        targets with a full search covariance and are ignored for the others.
        ``spectral`` has no rank: any ``cov_rank`` >= 1 gives the same decoder."""
        super().__init__()
        self.algo = algo
        self.hidden = hidden
        self.cov_rank = cov_rank
        spec = get_spec(algo)
        self.ppd_fields = [f for f in spec.specific if f.struct is Struct.PER_PARTICLE_PER_DIM]

        self.prior = PRIORS.get(algo)
        if cov_residual not in COV_RESIDUALS:
            raise ValueError(f"cov_residual must be one of {COV_RESIDUALS}, got {cov_residual!r}")
        keeps_cov = self.prior is not None and has_covariance(algo)
        self.cov_only = bool(cov_only) and keeps_cov
        if self.cov_only and cov_rank < 1:
            raise ValueError("cov_only needs cov_rank >= 1: there is nothing else to decode")
        self._build_kwargs = {"cov_residual": cov_residual} if keeps_cov else {}
        self.spectral = keeps_cov and cov_residual == "spectral" and cov_rank > 0
        if self.prior is not None:
            if self._n_shift > 0:
                self.pd_head = nn.Linear(hidden, self._n_shift)  # per-coordinate shifts
            if self._n_scalar > 0:
                self.scalar_head = nn.Linear(hidden, self._n_scalar)
            if self.spectral:
                # input: axis token (H) + its variance and tie size (2)
                self.eig_head = MLP([hidden + 2, hidden, 1])
                self.diag_head = nn.Linear(hidden, 1)
            elif self._uses_factor:
                self.factor_head = nn.Linear(hidden, cov_rank)
            self._small_init()
            return

        undecoded = set(spec.specific) - set(self.ppd_fields)
        if undecoded:
            names = sorted(f.name for f in undecoded)
            raise NotImplementedError(f"{algo}: {names} need a computed prior (models/prior)")
        if self.ppd_fields:
            # input: dim-token (H) + normalized position scalar (1)
            self.ppd_head = MLP([hidden + 1, hidden, len(self.ppd_fields)])
        self._small_init()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Load a checkpoint whose prior head had fewer shift columns (CMA-ES
        before its evolution paths were decoded): the missing columns get zero
        weights, so the old model still decodes them as zero."""
        if self.prior is not None and self._n_shift > 0:
            for name in ("weight", "bias"):
                key = f"{prefix}pd_head.{name}"
                old = state_dict.get(key)
                if old is not None and old.shape[0] < self.prior.n_shift:
                    pad = old.new_zeros((self.prior.n_shift - old.shape[0], *old.shape[1:]))
                    state_dict[key] = torch.cat([old, pad])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @property
    def _n_shift(self) -> int:
        """Shift columns in the action of a target with a prior."""
        return 0 if self.cov_only else self.prior.n_shift

    @property
    def _n_scalar(self) -> int:
        """Global scalars in the action of a target with a prior."""
        return 0 if self.cov_only else self.prior.n_scalar

    @property
    def _uses_factor(self) -> bool:
        """Whether the prior's action carries a covariance factor block."""
        return self.prior is not None and self.prior.uses_factor and self.cov_rank > 0

    @property
    def _factor_width(self) -> int:
        """Numbers per dimension in the action's covariance (or Hessian) block."""
        return 2 if self.spectral else self.cov_rank

    def frame(self, state: CanonicalState) -> EigenFrame | None:
        """The principal axes the action is expressed in, if it uses them."""
        return self.prior.frame(state) if self.spectral else None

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
    def zero_mean_init(self):
        """Zero the output layer of every action-mean head, so the mean action
        is exactly 0 for every state. For a target with a computed prior that
        is the prior itself; for one without, it is whatever an all-zero action
        decodes to (e.g. PSO: zero velocity, personal bests at the population
        centre). The output layers still get gradients, so training proceeds
        as usual; the layers before them start learning one step later."""
        for last in self._last_layers():
            last.weight.zero_()
            last.bias.zero_()

    # ------------------------------------------------------------------ #
    # action coordinate layout                                            #
    # ------------------------------------------------------------------ #

    def layout(self, D: int, N: int) -> list[tuple[str, tuple[int, ...]]]:
        """Ordered (segment-name, per-sample shape) of the flat action vector."""
        segs: list[tuple[str, tuple[int, ...]]] = []
        if self.prior is not None:
            if self._n_shift > 0:
                segs.append(("pd", (D, self._n_shift)))
            if self.spectral:
                # Along the prior's principal axes, then along the coordinates.
                segs += [("cov_eig", (D, 1)), ("cov_diag", (D, 1))]
            elif self._uses_factor:
                segs.append(("cov_L", (D, self.cov_rank)))
            if self._n_scalar > 0:
                segs.append(("scalar", (self._n_scalar,)))
            return segs
        if self.ppd_fields:
            segs.append(("ppd", (N, D, len(self.ppd_fields))))
        return segs

    def action_dim(self, D: int, N: int) -> int:
        return sum(math.prod(shape) for _, shape in self.layout(D, N))

    def segment_names(self) -> list[str]:
        """Ordered segment names of the flat action. Which segments exist depends
        only on the algorithm's schema — D and N change their *sizes*, not their
        presence — so this is a fixed, small per-algorithm list. The RL policy
        uses it to give each field kind its own exploration std."""
        return [name for name, _ in self.layout(1, 1)]

    def action_mean(self, z: Latent, positions: Tensor, ctx: NormContext) -> Tensor:
        """Flat normalized action-mean coordinates, shape (B, action_dim)."""
        tokens = z.dim_tokens  # (B, D, H)
        B, D, _ = tokens.shape
        parts: list[Tensor] = []

        if self.prior is not None:
            if self._n_shift > 0:
                parts.append(self.pd_head(tokens).reshape(B, -1))  # (B, D*n_shift)
            if self.spectral:
                axes = z.frame.tokens(tokens)
                axes = torch.cat([axes, z.frame.features().to(axes.dtype)], dim=-1)
                parts.append(self.eig_head(axes).reshape(B, -1))  # (B, D)
                parts.append(self.diag_head(tokens).reshape(B, -1))  # (B, D)
            elif self._uses_factor:
                parts.append(self.factor_head(tokens).reshape(B, -1))  # (B, D*rank)
            if self._n_scalar > 0:
                parts.append(self.scalar_head(z.global_vec))  # (B, n_scalar)
            return torch.cat(parts, dim=-1)

        if self.ppd_fields:
            N = positions.shape[1]
            pos_n = ctx.normalize(positions, Struct.PER_PARTICLE_PER_DIM, True)
            tok = tokens.unsqueeze(1).expand(B, N, D, self.hidden)
            cell_in = torch.cat([tok, pos_n.unsqueeze(-1)], dim=-1)
            parts.append(self.ppd_head(cell_in).reshape(B, -1))  # (B, N*D*n_ppd)


        return torch.cat(parts, dim=-1)

    def build_state(
        self, coords: Tensor, ctx: NormContext, shared: CanonicalState
    ) -> dict[str, Tensor]:
        """Rebuild raw specific fields from flat (possibly noised) action coords.
        ``shared`` is the source state the action was decoded for."""
        coords = coords.to(shared.positions.dtype)
        B = coords.shape[0]
        D = ctx.center.shape[-1]
        n = shared.n
        if self.prior is not None:
            k = self._n_shift
            shift = coords[:, : D * k]
            shift = None if k == 0 else shift if k == 1 else shift.reshape(B, D, k)
            width = self._factor_width if self._uses_factor else 0
            factor_end = D * (k + width)
            factor = coords[:, D * k : factor_end] if width else None
            if self.spectral:  # two segments of D numbers -> two columns
                factor = factor.reshape(B, 2, D).transpose(1, 2)
            elif width:
                factor = factor.reshape(B, D, width)
            scalars = coords[:, factor_end:] if self._n_scalar > 0 else None
            return self.prior.build(shared, ctx, shift, factor, scalars, **self._build_kwargs)
        out: dict[str, Tensor] = {}
        off = 0
        for _, shape in self.layout(D, n):
            size = math.prod(shape)
            chunk = coords[:, off : off + size].reshape(B, *shape)
            off += size
            for i, f in enumerate(self.ppd_fields):
                out[f.name] = ctx.denormalize_field(chunk[..., i], f)
        return out
