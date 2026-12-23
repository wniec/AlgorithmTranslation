"""Actor-critic policy for PPO.

The **actor** is the existing set-equivariant ``TranslatorPair``: it encodes the
source optimizer's state and decodes the *mean* action (the target's specific
fields, in normalized coordinates). A diagonal Gaussian with a learnable
per-segment log-std (see ``ActorCritic.log_std``) turns that mean into a
stochastic policy, its std modulated per dimension by a bounded,
population-conditioned residual (``ActorCritic.action_std``); the covariance
action is sampled in factor space so it stays PSD. The **critic** has its own
per-algorithm encoders (decoupled from the actor's) and an MLP over their
global latent plus the env context vector.

The same network thus serves deterministic translation (the mean, used at
evaluation) and RL (sampled actions), with the heads' ``action_mean`` /
``build_state`` interface (algorithm_translation/models/heads.py) doing the packing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Normal

from algorithm_translation.models.encoder import Latent, StateEncoder
from algorithm_translation.models.layers import MLP
from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior import target_population
from algorithm_translation.models.translator import TranslatorPair
from algorithm_translation.state.canonical import (
    HISTORY_KEYS,
    CanonicalState,
    collate,
    from_canonical,
    native_pool,
    resample_population,
    to_canonical,
)

PROGRESS_DIM = 2
# Size of the critic's side-input: the 2 progress scalars (``env.context_dim``).
# Only the critic sees these; the actor/translator stays a function of the
# optimizer state alone.
CONTEXT_DIM = PROGRESS_DIM


@dataclass
class Step:
    """Everything produced for one acted transition (PPO buffer / GRPO group)."""

    src_state: CanonicalState  # un-batched, on cpu
    target_algo: str
    action: Tensor  # (A,) sampled normalized action coords
    log_prob: float
    value: float
    native: dict  # target warm-start dict to pass to env.step


def _ctx(state: CanonicalState) -> NormContext:
    return NormContext.from_shared(state.positions, state.values)


class ActorCritic(nn.Module):
    def __init__(
        self,
        algo_a: str,
        algo_b: str,
        hidden: int = 64,
        n_layers: int = 2,
        cov_rank: int = 4,
        log_std_init: float = -1.0,
        resample_seed: int | None = None,
        context_dim: int = CONTEXT_DIM,
        zero_mean_init: bool = False,
        use_history: bool = False,
        cov_residual: str = "widen",
        cov_only: bool = False,
    ):
        super().__init__()
        self.context_dim = context_dim
        # Drives the (independent of torch's RNG) population-resizing jitter in
        # _assemble_native, so it's reproducible across runs given a seed.
        self._resample_rng = np.random.default_rng(resample_seed)
        self.translator = TranslatorPair(
            algo_a,
            algo_b,
            hidden=hidden,
            n_layers=n_layers,
            cov_rank=cov_rank,
            use_history=use_history,
            cov_residual=cov_residual,
            cov_only=cov_only,
        )
        if zero_mean_init:  # start exactly at the zero action (the prior, if any)
            self.translator.zero_mean_init()
        # The critic has its OWN encoder per source algorithm. Sharing the
        # actor's encoder makes the critic chase a representation that the
        # policy loss constantly reshapes (a moving target) and lets a
        # diverging value loss corrupt the actor; a separate encoder decouples
        # the two and keeps the value gradient off the actor.
        self.critic_encoders = nn.ModuleDict(
            {
                a: StateEncoder(a, hidden, n_layers, use_history=use_history)
                for a in (algo_a, algo_b)
            }
        )
        self.critic = MLP([hidden + context_dim, hidden, 1])
        # Exploration std = a per-segment *base* (below) plus a per-dimension,
        # population-conditioned residual (the std heads that follow). The base
        # is one log-std per action segment per target algorithm: a single
        # scalar would force one exploration scale onto fields of very different
        # natural magnitude (CMA-ES's sigma vs. its covariance factor vs. PSO's
        # velocities); per-*element* static params are impossible (the action
        # dim varies with D and N), so the segment is the finest shape-invariant
        # static granularity.
        self.log_std = nn.ParameterDict(
            {
                a: nn.Parameter(
                    torch.full(
                        (len(self.translator.decoders[a].segment_names()),),
                        float(log_std_init),
                    )
                )
                for a in (algo_a, algo_b)
            }
        )
        # Per-dimension, coordinate-equivariant std residual. Each D-indexed
        # segment (grad / velocities / archive / covariance factor+diagonal)
        # gets its *own* log-std per dimension-token, read from the encoder
        # latent — so the exploration scale actually adapts to the population
        # (and permutes with the coordinate axes, keeping the policy
        # equivariant). Scalar segments (e.g. BOBYQA's radius) read one residual
        # from the global vector. Zero-initialised, so training starts exactly
        # at the per-segment base (``exp(log_std)``) and *learns* the modulation.
        self.std_token_head = nn.ModuleDict()
        self.std_global_head = nn.ModuleDict()
        for a in (algo_a, algo_b):
            names = self.translator.decoders[a].segment_names()
            n_dim_seg = sum(1 for nm in names if nm != "scalar")
            if n_dim_seg:  # none for a scalar-only action (L-BFGS)
                head = nn.Linear(hidden, n_dim_seg)
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
                self.std_token_head[a] = head
            if any(nm == "scalar" for nm in names):
                g = nn.Linear(hidden, 1)
                nn.init.zeros_(g.weight)
                nn.init.zeros_(g.bias)
                self.std_global_head[a] = g
        self.algo_a = algo_a
        self.algo_b = algo_b

    # Where the ``D`` (dimension-token) axis sits inside each segment's
    # per-sample shape, so a per-dimension std broadcasts onto it and over the
    # remaining (particle / rank / field) axes.
    _D_AXIS: ClassVar[dict] = {"pd": 0, "cov_L": 0, "cov_d": 0, "ppd": 1, "set": 1}
    _STD_DELTA = 1.0  # residual half-range in log-space: std in (e^-1, e^1)*base

    @staticmethod
    def _broadcast_dim(v: Tensor, shape: tuple[int, ...], d_axis: int) -> Tensor:
        """Place a per-dimension vector ``v`` (B, D) onto axis ``d_axis`` of a
        segment shaped ``(B, *shape)`` and broadcast over the other axes."""
        B, D = v.shape
        view = [1] * len(shape)
        view[d_axis] = D
        return v.reshape(B, *view).expand(B, *shape)

    def action_std(self, target_algo: str, z: Latent, n: int) -> Tensor:
        """Per-coordinate std, shape ``(B, action_dim(D, n))``.

        Each segment's std is its learnable base plus a bounded, population-
        conditioned residual: per dimension-token for the D-indexed segments
        (read from ``z.dim_tokens``), one global residual for scalar segments
        (from ``z.global_vec``). Following the decoder's own segment layout and
        flattening keeps the ordering aligned with ``action_mean``."""
        dec = self.translator.decoders[target_algo]
        B, D, _ = z.dim_tokens.shape
        base = self.log_std[target_algo]
        names = dec.segment_names()
        base_idx = {nm: i for i, nm in enumerate(names)}
        dim_col = {nm: k for k, nm in enumerate(nm for nm in names if nm != "scalar")}

        tok_delta = (  # (B, D, n_dim_seg)
            self.std_token_head[target_algo](z.dim_tokens)
            if target_algo in self.std_token_head
            else None
        )

        parts: list[Tensor] = []
        for name, shape in dec._layout(D, n):
            size = 1
            for s in shape:
                size *= s
            if name == "scalar":
                g = self.std_global_head[target_algo](z.global_vec)[:, 0]  # (B,)
                val = base[base_idx[name]] + self._STD_DELTA * torch.tanh(g)
                chunk = val.reshape(B, 1).expand(B, size)
            else:
                per_dim = base[base_idx[name]] + self._STD_DELTA * torch.tanh(
                    tok_delta[:, :, dim_col[name]]
                )  # (B, D)
                chunk = self._broadcast_dim(per_dim, shape, self._D_AXIS[name])
                chunk = chunk.reshape(B, size)
            parts.append(chunk)
        return torch.cat(parts, dim=-1).exp()  # (B, action_dim)

    def _value(self, source_algo: str, batch, ctx, context: Tensor) -> Tensor:
        zc = self.critic_encoders[source_algo](batch, ctx)
        return self.critic(torch.cat([zc.global_vec, context], dim=-1)).squeeze(-1)

    # ------------------------------------------------------------------ #
    # rollout                                                             #
    # ------------------------------------------------------------------ #

    def obs_to_state(self, obs: dict, device="cpu") -> CanonicalState:
        state = to_canonical(obs["source_algo"], obs["native"], device=device)
        if not self.translator.use_history:  # not read: don't carry it in rollouts
            for key in HISTORY_KEYS:
                state.aux.pop(key, None)
        return state

    @torch.no_grad()
    def act(self, obs: dict, device="cpu", deterministic: bool = False, context=None) -> Step:
        src = self.obs_to_state(obs, device)
        target = obs["target_algo"]
        batch = collate([src])
        ctx = _ctx(batch)
        # The critic side-input is the progress context. `context` (when given
        # by the PPO loop) is the running-normalized version; otherwise raw.
        if context is None:
            context = obs["context"]
        context = torch.as_tensor(context, dtype=torch.float32, device=device)

        z = self.translator.encode(batch, ctx)
        mean = self.translator.decoders[target].action_mean(z, batch.positions, ctx)
        std = self.action_std(target, z, batch.n)
        dist = Normal(mean, std)
        action = mean if deterministic else dist.rsample()
        log_prob = dist.log_prob(action).sum(-1)
        value = self._value(obs["source_algo"], batch, ctx, context.unsqueeze(0))

        native = self._assemble_native(
            action, target, batch, ctx, obs.get("target_n"), native_pool(obs["native"])
        )
        return Step(
            # Keep the buffered state on CPU so a long rollout doesn't accumulate
            # GPU tensors; it is moved back to the device during the update.
            src_state=src.to("cpu"),
            target_algo=target,
            action=action.squeeze(0).cpu(),
            log_prob=float(log_prob.item()),
            value=float(value.item()),
            native=native,
        )

    @torch.no_grad()
    def act_group(self, obs: dict, k: int, device="cpu") -> list[Step]:
        """Sample ``k`` candidate actions for the same state (for GRPO).

        Encodes the state once and draws ``k`` i.i.d. Gaussian actions around
        the shared mean. The critic is not evaluated (``Step.value`` is 0):
        GRPO's baseline is the group itself."""
        src = self.obs_to_state(obs, device)
        target = obs["target_algo"]
        batch = collate([src])
        ctx = _ctx(batch)
        z = self.translator.encode(batch, ctx)
        mean = self.translator.decoders[target].action_mean(z, batch.positions, ctx)
        std = self.action_std(target, z, batch.n)
        dist = Normal(mean, std)
        actions = dist.sample((k,))[:, 0]  # (k, A)
        log_probs = dist.log_prob(actions[:, None]).sum(-1)[:, 0]  # (k,)
        src_cpu = src.to("cpu")
        steps = []
        for i in range(k):
            native = self._assemble_native(
                actions[i : i + 1],
                target,
                batch,
                ctx,
                obs.get("target_n"),
                native_pool(obs["native"]),
            )
            steps.append(
                Step(
                    src_state=src_cpu,
                    target_algo=target,
                    action=actions[i].cpu(),
                    log_prob=float(log_probs[i]),
                    value=0.0,
                    native=native,
                )
            )
        return steps

    def log_prob_entropy(
        self, states: list[CanonicalState], target_algo: str, actions: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Actor-only counterpart of ``evaluate_actions`` for a homogeneous group:
        ``(log_prob, entropy, std)`` without running the critic."""
        batch = collate(states)
        ctx = _ctx(batch)
        z = self.translator.encode(batch, ctx)
        mean = self.translator.decoders[target_algo].action_mean(z, batch.positions, ctx)
        std = self.action_std(target_algo, z, batch.n)
        dist = Normal(mean, std)
        return dist.log_prob(actions).sum(-1), dist.entropy().sum(-1), std

    @torch.no_grad()
    def std_summary(self) -> dict[str, float]:
        """The per-segment base exploration stds, for logging: one
        ``policy_std/<algo>.<segment>`` entry each, plus their mean, median,
        min and max (``policy_std``, ``policy_std_median``, ...)."""
        out: dict[str, float] = {}
        for algo, log_std in self.log_std.items():
            names = self.translator.decoders[algo].segment_names()
            for name, s in zip(names, log_std.exp().tolist(), strict=True):
                out[f"policy_std/{algo}.{name}"] = s
        stds = np.asarray(list(out.values()) or [0.0])
        out["policy_std"] = float(stds.mean())
        out["policy_std_median"] = float(np.median(stds))
        out["policy_std_min"] = float(stds.min())
        out["policy_std_max"] = float(stds.max())
        return out

    def actor_parameters(self) -> list[nn.Parameter]:
        """Every parameter except the critic's (critic encoders + value head)."""
        return [p for n, p in self.named_parameters() if not n.startswith("critic")]

    def _assemble_native(
        self, action: Tensor, target: str, batch, ctx, n_target: int | None = None, pool=None
    ) -> dict:
        # A target whose prior is fitted on its own population (BOBYQA) is
        # decoded on the resized population; the action is the same either way.
        # A larger population is filled from the source's hand-off ``pool``.
        batch = target_population(target, batch, n_target, self._resample_rng, pool)
        specific = self.translator.decoders[target].build_state(action, ctx, batch)
        tgt_state = CanonicalState(
            algo=target,
            positions=batch.positions,
            values=batch.values,
            best_x=batch.best_x,
            best_y=batch.best_y,
            specific=specific,
        ).index(0)
        # The action itself is always decoded onto the *source's* own
        # population (see act()/evaluate_actions — this keeps log-prob/PPO
        # ratio computations independent of population resizing); only the
        # assembled warm-start payload is resized to the target's own N.
        if n_target is not None and n_target != tgt_state.n:
            tgt_state = resample_population(tgt_state, n_target, self._resample_rng, pool)
        return from_canonical(tgt_state)

    # ------------------------------------------------------------------ #
    # PPO update                                                          #
    # ------------------------------------------------------------------ #

    def values(self, states: list[CanonicalState], source_algo: str, contexts: Tensor) -> Tensor:
        """Critic values V(s) for a homogeneous group (same algo, D, N)."""
        batch = collate(states)
        return self._value(source_algo, batch, _ctx(batch), contexts)

    def evaluate_actions(
        self,
        states: list[CanonicalState],
        source_algo: str,
        target_algo: str,
        actions: Tensor,
        contexts: Tensor,
    ):
        """Recompute log-prob / entropy / value for a homogeneous group.

        Returns (log_prob, entropy, value, std) — ``std`` is the effective
        (population-conditioned) per-coordinate std, for logging.
        """
        batch = collate(states)
        ctx = _ctx(batch)
        z = self.translator.encode(batch, ctx)
        mean = self.translator.decoders[target_algo].action_mean(z, batch.positions, ctx)
        std = self.action_std(target_algo, z, batch.n)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self._value(source_algo, batch, ctx, contexts)
        return log_prob, entropy, value, std
