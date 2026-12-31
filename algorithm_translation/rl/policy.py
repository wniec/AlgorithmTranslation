"""Stochastic translation policy: a Gaussian around the translator's action.

The ``Translator`` encodes the source optimizer's state and decodes the *mean*
action (the target's specific fields, in normalized coordinates). A diagonal
Gaussian with a learnable per-segment log-std turns that mean into a policy; the
std is modulated per dimension by a bounded residual read from the encoder
(``TranslationPolicy.action_std``). A covariance is sampled in factor space, so it
stays PSD.

The same network thus serves deterministic translation (the mean, used at
evaluation) and RL (sampled actions), with the decoder's ``action_mean`` /
``build_state`` interface (``models/heads.py``) doing the packing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Normal

from algorithm_translation.models.encoder import Latent
from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.translator import Translator
from algorithm_translation.state.canonical import (
    HISTORY_KEYS,
    CanonicalState,
    collate,
    from_canonical,
    native_pool,
    to_canonical,
)


@dataclass
class Candidates:
    """Actions sampled for one source state, on the CPU."""

    state: CanonicalState  # un-batched source state
    actions: Tensor  # (k, A) sampled normalized coordinates
    log_probs: Tensor  # (k,)
    natives: list[dict]  # the target warm-start dict of each action


def _ctx(state: CanonicalState) -> NormContext:
    return NormContext.from_shared(state.positions, state.values)


def _zero_linear(n_in: int, n_out: int) -> nn.Linear:
    layer = nn.Linear(n_in, n_out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class TranslationPolicy(nn.Module):
    def __init__(
        self,
        algo_a: str,
        algo_b: str,
        *,
        hidden: int = 64,
        log_std_init: float = -1.0,
        **architecture,
    ):
        """``architecture``: the remaining ``Translator`` options."""
        super().__init__()
        self.translator = Translator(algo_a, algo_b, hidden=hidden, **architecture)
        # One base log-std per action segment. A single scalar would force one
        # exploration scale onto fields of very different magnitude (CMA-ES's mean
        # shift vs. its covariance factor); one per element is impossible, since the
        # action size varies with D and N.
        names = self.translator.decoder.segment_names()
        self.log_std = nn.Parameter(torch.full((len(names),), float(log_std_init)))
        # Per-dimension residual on the base, read from the encoder's dimension
        # tokens (scalar segments: one residual from the global vector), so
        # exploration adapts to the population and permutes with the coordinates.
        # Zero-initialized: training starts exactly at the per-segment base.
        n_dim_seg = sum(name != "scalar" for name in names)
        self.std_token_head = _zero_linear(hidden, n_dim_seg) if n_dim_seg else None
        self.std_global_head = _zero_linear(hidden, 1) if "scalar" in names else None
        # Ceiling on every coordinate's log-std (GRPOConfig.log_std_final), +inf when
        # off. A buffer, so the rollout workers get it with the weights.
        self.register_buffer("log_std_max", torch.tensor(float("inf")))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Checkpoints from before the log-std ceiling load without one."""
        state_dict.setdefault(f"{prefix}log_std_max", torch.tensor(float("inf")))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def set_log_std_max(self, value: float) -> None:
        """Cap every log-std at ``value``, the per-segment bases included, so they
        start from the cap if it is later raised or removed."""
        self.log_std_max.fill_(float(value))
        self.log_std.clamp_(max=float(value))

    # Where the D (dimension-token) axis sits inside each segment's shape, so a
    # per-dimension std broadcasts over the other (particle / rank / field) axes.
    _D_AXIS: ClassVar[dict] = {"pd": 0, "cov_L": 0, "cov_eig": 0, "cov_diag": 0, "ppd": 1}
    _STD_DELTA = 1.0  # residual half-range in log-space: std in (e^-1, e^1) * base

    def action_std(self, z: Latent, n: int) -> Tensor:
        """Per-coordinate std, shape ``(B, action_dim(D, n))``, in the decoder's own
        segment order, so it lines up with ``action_mean``."""
        B, D, _ = z.dim_tokens.shape
        parts: list[Tensor] = []
        dim_col = 0
        for base, (name, shape) in zip(
            self.log_std, self.translator.decoder.layout(D, n), strict=True
        ):
            if name == "scalar":
                log_std = base + self._STD_DELTA * torch.tanh(self.std_global_head(z.global_vec))
                parts.append(log_std.expand(B, math.prod(shape)))
                continue
            # The D axis of "cov_eig" runs over principal axes, not coordinates.
            tokens = z.frame.tokens(z.dim_tokens) if name == "cov_eig" else z.dim_tokens
            residual = torch.tanh(self.std_token_head(tokens)[:, :, dim_col])  # (B, D)
            dim_col += 1
            view = [1] * len(shape)
            view[self._D_AXIS[name]] = D
            log_std = (base + self._STD_DELTA * residual).reshape(B, *view)
            parts.append(log_std.expand(B, *shape).reshape(B, -1))
        # The ceiling also caps the per-dimension residual on top of the base.
        return torch.minimum(torch.cat(parts, dim=-1), self.log_std_max).exp()

    def _distribution(self, batch: CanonicalState, ctx: NormContext) -> Normal:
        z = self.translator.encode(batch, ctx)
        mean = self.translator.decoder.action_mean(z, batch.positions, ctx)
        return Normal(mean, self.action_std(z, batch.n))

    def source_state(self, obs: dict) -> CanonicalState:
        state = to_canonical(self.translator.algo_a, obs["native"])
        if not self.translator.use_history:  # not read: don't carry it in rollouts
            for key in HISTORY_KEYS:
                state.aux.pop(key, None)
        return state

    def _native(self, action: Tensor, batch, ctx, obs: dict, seed: int) -> dict:
        """The warm-start dict of one action. Every candidate of a group gets the same
        ``seed``, so resizing the population adds no noise between them."""
        state = self.translator.hand_off(
            action.unsqueeze(0),
            batch,
            ctx,
            obs["target_n"],
            np.random.default_rng(seed),
            native_pool(obs["native"]),
        )
        return from_canonical(state)

    @torch.no_grad()
    def act_mean(self, obs: dict, seed: int = 0) -> dict:
        """The target's warm-start dict for the mean action."""
        batch = collate([self.source_state(obs)])
        ctx = _ctx(batch)
        return self._native(self._distribution(batch, ctx).mean[0], batch, ctx, obs, seed)

    @torch.no_grad()
    def act_group(self, obs: dict, k: int, seed: int) -> Candidates:
        """``k`` i.i.d. actions for the state in ``obs``, determined by ``seed``."""
        state = self.source_state(obs)
        batch = collate([state])
        ctx = _ctx(batch)
        dist = self._distribution(batch, ctx)
        gen = torch.Generator().manual_seed(seed)
        noise = torch.randn(k, dist.mean.shape[-1], generator=gen, dtype=dist.mean.dtype)
        actions = dist.mean + dist.stddev * noise
        return Candidates(
            state=state,
            actions=actions,
            log_probs=dist.log_prob(actions).sum(-1),
            natives=[self._native(a, batch, ctx, obs, seed) for a in actions],
        )

    def log_prob_entropy(
        self, states: list[CanonicalState], actions: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Log-probabilities (S, k) of ``actions`` (S, k, A), ``k`` per state, and the
        entropy (S,) at each state. All ``states`` must share ``(D, N)``."""
        batch = collate(states)
        dist = self._distribution(batch, _ctx(batch))
        per_action = Normal(dist.mean.unsqueeze(1), dist.stddev.unsqueeze(1))
        return per_action.log_prob(actions).sum(-1), dist.entropy().sum(-1)

    @torch.no_grad()
    def std_summary(self) -> dict[str, float]:
        """The per-segment base exploration stds, for logging: one
        ``policy_std/<algo>.<segment>`` entry each, plus their mean, median,
        min and max (``policy_std``, ``policy_std_median``, ...)."""
        algo, names = self.translator.algo_b, self.translator.decoder.segment_names()
        stds = self.log_std.exp().cpu().numpy()
        return {
            **{f"policy_std/{algo}.{n}": float(s) for n, s in zip(names, stds, strict=True)},
            "policy_std": float(stds.mean()),
            "policy_std_median": float(np.median(stds)),
            "policy_std_min": float(stds.min()),
            "policy_std_max": float(stds.max()),
        }
