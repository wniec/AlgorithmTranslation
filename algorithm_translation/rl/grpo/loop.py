"""``train_grpo``: collect groups, update, log."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from algorithm_translation.rl.grpo.config import (
    Group,
    GRPOConfig,
    lr_factor,
    std_ceiling,
)
from algorithm_translation.rl.grpo.rollout import GroupCollector
from algorithm_translation.rl.grpo.update import update
from algorithm_translation.rl.policy import TranslationPolicy


def rollout_metrics(groups: list[Group]) -> dict:
    """Reward statistics of the freshly collected groups."""
    rewards = np.stack([g.rewards.numpy() for g in groups])  # (groups, k)
    stds = rewards.std(axis=1)
    parts: dict[str, list[float]] = defaultdict(list)
    for g in groups:
        for mode, values in g.parts.items():
            parts[mode].extend(values)
    return {
        "mean_return": float(rewards.mean()),
        # How much the action matters within a state: the signal GRPO learns from.
        "group_reward_std": float(stds.mean()),
        "zero_adv_group_frac": float((stds <= 1e-8).mean()),
        "n_groups": len(groups),
        "n_samples": rewards.size,
        **{f"reward/{mode}": float(np.mean(v)) for mode, v in parts.items()},
    }


def train_grpo(
    policy: TranslationPolicy, envs, cfg: GRPOConfig, log_fn=None, on_update=None
) -> list[dict]:
    """Train ``policy`` with GRPO on ``envs`` (one per dimension) and return the
    metrics of every update. ``on_update(u, executor)`` runs after each update (e.g. the
    autosave/eval ``Checkpointer``) and may use the idle rollout workers (``executor``,
    None with one worker)."""
    policy.to(cfg.device)
    network = [p for p in policy.parameters() if p is not policy.log_std]
    opt = torch.optim.Adam(
        [
            {"params": network},
            {"params": [policy.log_std], "lr": cfg.lr * cfg.std_lr_mult},
        ],
        lr=cfg.lr,
    )
    base_lrs = [g["lr"] for g in opt.param_groups]
    # The ceiling starts at the initial base log-std, so update 0 is unchanged.
    std_start = float(policy.log_std.detach().max())
    history: list[dict] = []
    with GroupCollector(policy, envs, cfg) as collector:
        pbar = tqdm(range(cfg.updates), desc="training", unit="upd", dynamic_ncols=True)
        for u in pbar:
            # Both schedules move before the rollout, so its samples, their stored
            # log-probabilities and the update all use the same ceiling and lr.
            schedule = {}
            if cfg.log_std_final is not None:
                cap = std_ceiling(
                    u, cfg.updates, std_start, cfg.log_std_final, cfg.log_std_decay_start
                )
                policy.set_log_std_max(cap)
                schedule["policy_std_cap"] = math.exp(cap)
            if cfg.lr_final is not None:
                factor = lr_factor(u, cfg.updates, cfg.lr_final / cfg.lr, cfg.lr_decay_start)
                for g, base in zip(opt.param_groups, base_lrs, strict=True):
                    g["lr"] = base * factor
                schedule["lr"] = opt.param_groups[0]["lr"]
            groups = collector.collect()
            m = {**update(policy, opt, groups, cfg, update_idx=u), **rollout_metrics(groups)}
            m.update(schedule)
            m["update"] = u
            history.append(m)
            if log_fn is not None:
                log_fn(m)
            pbar.set_postfix(
                ret=f"{m['mean_return']:.4f}",
                gstd=f"{m['group_reward_std']:.4f}",
                std=f"{m['policy_std']:.4f}",
                refresh=False,
            )
            if cfg.log_every and u % cfg.log_every == 0:
                tqdm.write(
                    f"update {u:3d} | return {m['mean_return']:.4f} "
                    f"| group std {m['group_reward_std']:.4f} "
                    f"| pi {m['policy_loss']:.4f} | kl {m['approx_kl']:.4f} "
                    f"| clip {m['clip_frac']:.3f} | epochs {m['epochs_run']} "
                    f"| std {m['policy_std']:.4f}"
                    + (f" (cap {m['policy_std_cap']:.4f})" if "policy_std_cap" in m else "")
                    + (f" | lr {m['lr']:.2e}" if "lr" in m else "")
                )
            if on_update is not None:
                on_update(u, collector.executor)
        pbar.close()
    return history
