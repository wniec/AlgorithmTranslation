"""The GRPO update: PPO's clipped surrogate with group-relative advantages and
no critic, over shape-homogeneous minibatches grouped by ``(target_algo, D, N)``."""

from __future__ import annotations

from collections import defaultdict

import torch

from algorithm_translation.rl.grpo.config import GRPOConfig, Sample
from algorithm_translation.rl.policy import ActorCritic
from algorithm_translation.seeding import Stream, derive_seed


def _shape_key(s: Sample):
    st = s.step.src_state
    return (s.step.target_algo, st.d, st.n)


def update(
    ac: ActorCritic, opt, samples: list[Sample], cfg: GRPOConfig, update_idx: int = 0
) -> dict:
    device = torch.device(cfg.device)
    shape_groups: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        shape_groups[_shape_key(s)].append(i)

    gen = torch.Generator().manual_seed(derive_seed(cfg.seed, update_idx, Stream.MINIBATCH))
    params = ac.actor_parameters()
    sums = defaultdict(float)
    n_batches = 0
    # Per-epoch KL / clip fraction, to see which epoch the data stops being
    # on-policy; `target_kl` stops the update once a minibatch's KL exceeds
    # 1.5x the target (as in Stable-Baselines3's PPO).
    epoch_sums = defaultdict(float)
    epochs_run = 0
    stop = False
    for epoch in range(cfg.epochs):
        if stop:
            break
        epoch_batches = 0
        for (target_algo, _, _), idxs in shape_groups.items():
            if stop:
                break
            order = torch.randperm(len(idxs), generator=gen).tolist()
            idxs = [idxs[o] for o in order]
            for start in range(0, len(idxs), cfg.minibatch_size):
                mb = idxs[start : start + cfg.minibatch_size]
                states = [samples[i].step.src_state.to(device) for i in mb]
                actions = torch.stack([samples[i].step.action for i in mb]).to(device)
                old_logp = torch.tensor(
                    [samples[i].step.log_prob for i in mb], dtype=torch.float32, device=device
                )
                adv = torch.tensor([samples[i].adv for i in mb], dtype=torch.float32, device=device)
                logp, entropy, _ = ac.log_prob_entropy(states, target_algo, actions)
                log_ratio = logp - old_logp
                ratio = log_ratio.exp()
                with torch.no_grad():
                    # k3 estimator of KL(old || new), and the clipped fraction,
                    # both measured before this minibatch's step.
                    kl = float(((ratio - 1) - log_ratio).mean())
                    clip_frac = float(((ratio - 1).abs() > cfg.clip).float().mean())
                if cfg.target_kl is not None and kl > 1.5 * cfg.target_kl:
                    stop = True
                    break
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv
                policy_loss = -torch.min(surr1, surr2).mean()
                ent = entropy.mean()
                loss = policy_loss - cfg.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                sums["policy_loss"] += float(policy_loss.detach())
                sums["entropy"] += float(ent.detach())
                sums["approx_kl"] += kl
                sums["clip_frac"] += clip_frac
                n_batches += 1
                epoch_sums[f"approx_kl/epoch{epoch}"] += kl
                epoch_sums[f"clip_frac/epoch{epoch}"] += clip_frac
                epoch_batches += 1
        epochs_run += epoch_batches > 0
        for name in ("approx_kl", "clip_frac"):
            key = f"{name}/epoch{epoch}"
            if epoch_batches:
                epoch_sums[key] /= epoch_batches
            else:
                epoch_sums.pop(key, None)

    out = {k: v / max(n_batches, 1) for k, v in sums.items()}
    out.update(epoch_sums)
    out["epochs_run"] = epochs_run
    out["kl_early_stop"] = float(stop)
    out.update(ac.std_summary())
    return out
