"""GRPO configuration, the group a switch state yields, and the group-relative
advantage."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from algorithm_translation.state.canonical import CanonicalState


@dataclass
class GRPOConfig:
    updates: int = 100
    # Each update samples this many switch states (episodes), and for each one
    # a group of `group_size` candidate translations scored from that same
    # state under the same post-switch seeds.
    groups_per_update: int = 128
    group_size: int = 8
    epochs: int = 4
    # Candidate actions per gradient step. Groups are never split, so a minibatch
    # holds about minibatch_size / group_size switch states.
    minibatch_size: int = 256
    clip: float = 0.2
    # After each epoch, stop the update when the approx KL(old || new) over all of
    # its samples exceeds 1.5 * target_kl. None always runs all `epochs`.
    # log_prob sums over every action coordinate (tens to hundreds here), so the
    # policy drifts far per update without it.
    target_kl: float | None = None
    # Entropy BONUS (loss has `- ent_coef * entropy`): keep it >= 0. A small
    # positive value keeps the per-group candidate spread alive so advantages
    # stay informative; a negative value is an entropy *penalty* that collapses
    # the policy std toward 0 and blows the mean up to NaN.
    ent_coef: float = 1e-3
    lr: float = 1e-4
    # The policy's log_std is a handful of per-segment scalars that need a far
    # larger step than the network: their own Adam param group at lr * std_lr_mult.
    std_lr_mult: float = 30.0
    max_grad_norm: float = 1.0
    device: str = "cpu"
    seed: int = 42
    log_every: int = 1
    # Processes collecting episodes. The result does not depend on it.
    n_workers: int = 1


@dataclass
class Group:
    """One switch state and the candidate actions scored from it."""

    state: CanonicalState  # un-batched
    actions: Tensor  # (k, A)
    log_probs: Tensor  # (k,) under the policy that sampled them
    rewards: Tensor  # (k,)
    parts: dict[str, list[float]] = field(default_factory=dict)  # rewards per mode, if several


@dataclass
class GRPOLog:
    history: list[dict] = field(default_factory=list)


def group_advantages(rewards) -> Tensor:
    """Group-relative advantage: each reward minus the group mean (Dr. GRPO).

    Not divided by the group std: a group where the action barely changed the
    reward contributes a correspondingly small gradient instead of being
    renormalized up to unit scale, which would inject near-random gradients
    when the per-segment reward is noisy. A group whose rewards are all equal
    gets all-zero advantages."""
    r = torch.as_tensor(rewards, dtype=torch.float64)
    return (r - r.mean()).float()
