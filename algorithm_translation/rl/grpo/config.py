"""GRPO configuration, the group a switch state yields, and the group-relative
advantage."""

from __future__ import annotations

import math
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
    # Exploration schedule: a ceiling on every log-std that stays at the policy's
    # initial base log-std up to log_std_decay_start * (updates - 1), then falls
    # linearly to this value (last update). It is
    # moved between updates, so it costs none of the update's clip or KL budget; the
    # learned std can still go below it. None: no ceiling.
    log_std_final: float | None = None
    log_std_decay_start: float = 0.0
    # Learning-rate schedule: from lr_decay_start * (updates - 1) on, every param
    # group's lr (the log_std group's lr * std_lr_mult too) decays along a cosine to
    # lr_final / lr of its value. None: a constant lr.
    lr_final: float | None = None
    lr_decay_start: float = 0.5
    device: str = "cpu"
    seed: int = 42
    log_every: int = 1
    # Processes collecting episodes. The result does not depend on it.
    n_workers: int = 1

    def __post_init__(self):
        if self.updates < 1 or self.epochs < 1 or self.groups_per_update < 1:
            raise ValueError("updates, epochs and groups_per_update must be >= 1")
        if self.group_size < 2:
            raise ValueError("group_size must be >= 2 (advantages are relative to the group)")


def std_ceiling(
    update: int, updates: int, start: float, final: float, decay_start: float = 0.0
) -> float:
    """The log-std ceiling of ``update``: ``start`` up to ``decay_start * (updates - 1)``,
    then linear down to ``final`` at the last update."""
    last = max(updates - 1, 1)
    begin = decay_start * last
    if update <= begin:
        return start
    return start + (final - start) * (update - begin) / (last - begin)


def lr_factor(update: int, updates: int, final_ratio: float, decay_start: float) -> float:
    """The lr multiplier of ``update``: 1 up to ``decay_start * (updates - 1)``, then a
    cosine down to ``final_ratio`` at the last update."""
    last = max(updates - 1, 1)
    begin = decay_start * last
    if update <= begin:
        return 1.0
    t = (update - begin) / (last - begin)
    return final_ratio + (1.0 - final_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


@dataclass
class Group:
    """One switch state and the candidate actions scored from it."""

    state: CanonicalState  # un-batched
    actions: Tensor  # (k, A)
    log_probs: Tensor  # (k,) under the policy that sampled them
    rewards: Tensor  # (k,)
    parts: dict[str, list[float]] = field(default_factory=dict)  # rewards per mode


def group_advantages(rewards) -> Tensor:
    """Group-relative advantage: each reward minus the group mean (Dr. GRPO).

    Not divided by the group std: a group where the action barely changed the
    reward contributes a correspondingly small gradient instead of being
    renormalized up to unit scale, which would inject near-random gradients
    when the per-segment reward is noisy. A group whose rewards are all equal
    gets all-zero advantages."""
    r = torch.as_tensor(rewards, dtype=torch.float64)
    return (r - r.mean()).float()
