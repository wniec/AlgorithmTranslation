"""The GRPO update: PPO's clipped surrogate with group-relative advantages and no
critic."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator

import torch
from torch import Tensor

from algorithm_translation.rl.grpo.config import Group, GRPOConfig, group_advantages
from algorithm_translation.rl.policy import TranslationPolicy
from algorithm_translation.seeding import Stream, derive_seed


def _evaluate(
    policy: TranslationPolicy, groups: list[Group], device
) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """``(log_ratio (S, k), entropy (S,), advantage (S, k))`` of ``groups`` under the
    current policy, one batch per ``(D, N)``: only equal shapes stack."""
    by_shape: dict[tuple[int, int], list[Group]] = defaultdict(list)
    for g in groups:
        by_shape[g.state.d, g.state.n].append(g)
    for batch in by_shape.values():
        log_probs, entropy = policy.log_prob_entropy(
            [g.state.to(device) for g in batch],
            torch.stack([g.actions for g in batch]).to(device),
        )
        old = torch.stack([g.log_probs for g in batch]).to(device)
        adv = torch.stack([group_advantages(g.rewards) for g in batch]).to(device)
        yield log_probs - old, entropy, adv


@torch.no_grad()
def _divergence(policy: TranslationPolicy, groups: list[Group], cfg: GRPOConfig):
    """``(approx KL(old || new), clipped fraction)`` over all of ``groups``."""
    log_ratio = torch.cat([lr.flatten() for lr, _, _ in _evaluate(policy, groups, cfg.device)])
    ratio = log_ratio.exp()
    kl = ((ratio - 1) - log_ratio).mean()  # the k3 estimator
    return float(kl), float(((ratio - 1).abs() > cfg.clip).float().mean())


def update(
    policy: TranslationPolicy, opt, groups: list[Group], cfg: GRPOConfig, update_idx: int = 0
) -> dict:
    """One policy update on freshly collected ``groups``.

    A minibatch is a random set of whole groups of any shapes: gradients accumulate
    over its ``(D, N)`` batches before the step. (The source's population size can vary
    with the switch point, as MadDE's does, so batching by shape alone would leave most
    steps with a single group.)"""
    gen = torch.Generator().manual_seed(derive_seed(cfg.seed, update_idx, Stream.MINIBATCH))
    per_batch = max(1, round(cfg.minibatch_size / cfg.group_size))
    n_batches = max(1, round(len(groups) / per_batch))

    out: dict[str, float] = {}
    policy_loss, mean_entropy, steps = 0.0, 0.0, 0
    for epoch in range(cfg.epochs):
        for chunk in torch.randperm(len(groups), generator=gen).tensor_split(n_batches):
            minibatch = [groups[i] for i in chunk.tolist()]
            opt.zero_grad()
            for log_ratio, entropy, adv in _evaluate(policy, minibatch, cfg.device):
                ratio = log_ratio.exp()
                clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)
                surrogate = -torch.min(ratio * adv, clipped * adv).mean(-1).sum() / len(minibatch)
                ent = entropy.sum() / len(minibatch)
                (surrogate - cfg.ent_coef * ent).backward()
                policy_loss += float(surrogate.detach())
                mean_entropy += float(ent.detach())
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():  # the base log-stds stay under the ceiling, if any
                policy.log_std.clamp_(max=policy.log_std_max)
            steps += 1
        kl, clip_frac = _divergence(policy, groups, cfg)
        out[f"approx_kl/epoch{epoch}"] = kl
        out[f"clip_frac/epoch{epoch}"] = clip_frac
        if cfg.target_kl is not None and kl > 1.5 * cfg.target_kl:
            break
    return {
        **out,
        "policy_loss": policy_loss / steps,
        "entropy": mean_entropy / steps,
        # Of the finished update.
        "approx_kl": kl,
        "clip_frac": clip_frac,
        "epochs_run": epoch + 1,
        "kl_early_stop": float(epoch + 1 < cfg.epochs),
        **policy.std_summary(),
    }
