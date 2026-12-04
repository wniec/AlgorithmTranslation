"""GRPO configuration, the data structures the loop carries around, and the
group-relative advantage."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from algorithm_translation.rl.policy import Step


@dataclass
class GRPOConfig:
    updates: int = 100
    # Each update samples this many switch states (episodes), and for each one
    # a group of `group_size` candidate translations scored from that same
    # state under the same post-switch seeds.
    groups_per_update: int = 128
    group_size: int = 8
    epochs: int = 4
    minibatch_size: int = 256
    clip: float = 0.2
    # Stop the update's epochs once a minibatch's approx KL(old || new)
    # exceeds 1.5 * target_kl. None disables it (all `epochs` always run).
    # log_prob sums over every action coordinate (tens to hundreds here), so
    # the policy drifts far per update without it.
    target_kl: float | None = None
    # Entropy BONUS (loss has `- ent_coef * entropy`): keep it >= 0. A small
    # positive value keeps the per-group candidate spread alive so advantages
    # stay informative; a negative value is an entropy *penalty* that collapses
    # the policy std toward 0 and blows the mean up to NaN.
    ent_coef: float = 1e-3
    lr: float = 1e-4
    # log_std (ActorCritic.log_std) is a handful of per-segment base scalars;
    # like PPO they get their own Adam param group at lr * std_lr_mult.
    std_lr_mult: float = 30.0
    max_grad_norm: float = 1.0
    # Divide each group's centered rewards by the group's std (standard GRPO).
    # Default is False (Dr. GRPO): mean-center only, so a group where the action
    # barely changed the reward (tiny std) contributes a correspondingly small
    # gradient instead of being renormalized up to unit scale. Std-scaling the
    # low-signal groups injects near-random gradients -- the policy drifts (KL
    # rises) without the reward improving -- so mean-centering is steadier when
    # the per-segment reward is noisy, as it is here.
    scale_adv_by_std: bool = False
    device: str = "cpu"
    seed: int = 42
    log_every: int = 1
    # Rollout workers (as in PPO): each collects whole groups with a frozen
    # copy of the current policy. 1 keeps the single-process path.
    n_workers: int = 1
    # Learning objective over the collected groups. "grpo" (default) is the
    # clipped policy-gradient surrogate above. "rwr" is reward-weighted
    # regression: within each group the sampled actions are weighted by
    # softmax(advantage / rwr_beta) and the policy is fit to them by weighted
    # maximum likelihood -- a supervised loss, no importance ratio or clipping,
    # so it is steadier under the noisy per-segment reward. Same rollout,
    # scoring and group-relative advantage; only the update changes.
    objective: str = "grpo"
    # RWR temperature (units of advantage; of group-std when scale_adv_by_std):
    # small -> peak on the group's best action (greedy, higher variance),
    # large -> toward uniform (conservative, ~the group mean).
    rwr_beta: float = 1.0
    # AWR-style cap on the (pre-normalization) exp weights, limiting how much a
    # single lucky draw can dominate a group. None disables it.
    rwr_weight_clip: float | None = None


@dataclass
class Group:
    """One switch state and the candidate actions scored from it."""

    steps: list[Step]
    rewards: list[float]
    switch: str  # "<source>-><target>"
    log_direction: bool  # False for a pure 'absolute' reward (not comparable)
    parts: dict[str, list[float]] = field(default_factory=dict)  # per-mode rewards


@dataclass
class Sample:
    step: Step
    reward: float
    adv: float
    # RWR only: the normalized within-group weight (sums to 1 per group). Unused
    # by the GRPO update, which multiplies the clipped ratio by ``adv``.
    weight: float = 0.0


@dataclass
class GRPOLog:
    history: list[dict] = field(default_factory=list)


def group_advantages(rewards, scale_by_std: bool = True, eps: float = 1e-8) -> np.ndarray:
    """Group-relative advantage: each reward minus the group mean, optionally
    divided by the group std. A group whose rewards are all equal (the action
    made no difference) gets all-zero advantages."""
    r = np.asarray(rewards, dtype=np.float64)
    adv = r - r.mean()
    if scale_by_std:
        sd = r.std()
        adv = adv / (sd + eps) if sd > eps else np.zeros_like(adv)
    return adv


def rwr_weights(
    rewards,
    beta: float,
    scale_by_std: bool = False,
    weight_clip: float | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Reward-weighted-regression weights for one group, summing to 1.

    Each action is weighted by ``softmax(advantage / beta)`` over the group,
    where the advantage is the group-relative one (``group_advantages``). A
    group whose rewards are all equal gets uniform weights (so the policy is
    pulled to the group mean -- the same benign behaviour as a zero-advantage
    GRPO group). ``weight_clip`` caps the pre-normalization exponential so one
    lucky draw cannot dominate (AWR-style)."""
    adv = group_advantages(rewards, scale_by_std, eps)
    logits = adv / max(beta, eps)
    logits = logits - logits.max()  # numerical stability; invariant under shift
    w = np.exp(logits)
    if weight_clip is not None:
        w = np.minimum(w, weight_clip)
    total = w.sum()
    if total <= eps:
        return np.full_like(w, 1.0 / len(w))
    return w / total
