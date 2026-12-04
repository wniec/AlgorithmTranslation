"""Reward-weighted regression (RWR / AWR), a critic-free alternative to the
GRPO policy-gradient update over the *same* groups.

The task is a one-step contextual bandit, so each group is a switch state with a
set of sampled actions and their rewards. GRPO turns the group-relative
advantages into a clipped policy-gradient step; RWR instead treats learning as
*weighted supervised regression*: within each group the actions are weighted by
``softmax(advantage / beta)`` (``config.rwr_weights``) and the policy is fit to
them by weighted maximum likelihood,

    L = - sum_i w_i * log pi(a_i | s)  /  sum_i w_i      (- entropy bonus)

There is no importance ratio and no clipping, so the noisy per-segment reward
cannot blow the update up through the ratio -- the price is that the targets are
held fixed while the policy takes several epochs toward them, so the update is
mildly off-policy. ``target_kl`` (shared with GRPO) still guards against drifting
too far per update; the Gaussian's log-std is fit by the same weighted MLE, so
exploration self-tunes to the spread of the high-reward actions (the entropy
bonus keeps it from collapsing).

Diagnostics mirror the GRPO update where they still mean something
(``policy_loss`` is the weighted NLL, ``approx_kl`` is measured the same way);
``clip_frac`` is 0 (no clipping) and two RWR-specific numbers are added:
``weight_ess`` (effective sample size of the weights, as a fraction of the batch
-- 1.0 is uniform, small means a few actions dominate) and ``weight_max``.
"""

from __future__ import annotations

from collections import defaultdict

import torch

from algorithm_translation.rl.grpo.config import Group, GRPOConfig, Sample, rwr_weights
from algorithm_translation.rl.policy import ActorCritic
from algorithm_translation.seeding import Stream, derive_seed


def groups_to_rwr_samples(groups: list[Group], cfg: GRPOConfig) -> list[Sample]:
    """Flatten groups into samples carrying their within-group RWR weight."""
    samples: list[Sample] = []
    for g in groups:
        w = rwr_weights(g.rewards, cfg.rwr_beta, cfg.scale_adv_by_std, cfg.rwr_weight_clip)
        samples.extend(
            Sample(step=st, reward=r, adv=0.0, weight=float(wi))
            for st, r, wi in zip(g.steps, g.rewards, w, strict=True)
        )
    return samples


def _shape_key(s: Sample):
    st = s.step.src_state
    return (s.step.target_algo, st.d, st.n)


def rwr_update(
    ac: ActorCritic, opt, samples: list[Sample], cfg: GRPOConfig, update_idx: int = 0
) -> dict:
    """Weighted-MLE update over shape-homogeneous minibatches.

    Mirrors ``grpo.update.update`` (same minibatching by ``(target_algo, D, N)``,
    the same shuffling and ``target_kl`` early stop) but replaces the clipped
    surrogate with ``-(w * logp).sum() / w.sum()``. Weights are per-sample and
    already normalized within their group, so splitting a group across
    minibatches is harmless; dividing by the minibatch weight sum keeps the loss
    scale independent of minibatch size and of how many groups land in it."""
    device = torch.device(cfg.device)
    shape_groups: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        shape_groups[_shape_key(s)].append(i)

    gen = torch.Generator().manual_seed(derive_seed(cfg.seed, update_idx, Stream.MINIBATCH))
    params = ac.actor_parameters()
    sums: dict[str, float] = defaultdict(float)
    n_batches = 0
    epoch_sums: dict[str, float] = defaultdict(float)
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
                weight = torch.tensor(
                    [samples[i].weight for i in mb], dtype=torch.float32, device=device
                )
                logp, entropy, _ = ac.log_prob_entropy(states, target_algo, actions)
                with torch.no_grad():
                    # k3 estimator of KL(old || new), measured before the step --
                    # a drift diagnostic (and the target_kl early-stop signal),
                    # not part of the loss.
                    log_ratio = logp - old_logp
                    ratio = log_ratio.exp()
                    kl = float(((ratio - 1) - log_ratio).mean())
                if cfg.target_kl is not None and kl > 1.5 * cfg.target_kl:
                    stop = True
                    break
                wsum = weight.sum().clamp_min(1e-8)
                policy_loss = -(weight * logp).sum() / wsum
                ent = entropy.mean()
                loss = policy_loss - cfg.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    # Effective sample size of the weights as a batch fraction:
                    # (sum w)^2 / (n * sum w^2). 1.0 = uniform; small = peaky.
                    ess = float((wsum**2) / (len(mb) * (weight**2).sum().clamp_min(1e-12)))
                sums["policy_loss"] += float(policy_loss.detach())
                sums["entropy"] += float(ent.detach())
                sums["approx_kl"] += kl
                sums["weight_ess"] += ess
                sums["weight_max"] += float(weight.max())
                n_batches += 1
                epoch_sums[f"approx_kl/epoch{epoch}"] += kl
                epoch_batches += 1
        epochs_run += epoch_batches > 0
        key = f"approx_kl/epoch{epoch}"
        if epoch_batches:
            epoch_sums[key] /= epoch_batches
        else:
            epoch_sums.pop(key, None)

    out = {k: v / max(n_batches, 1) for k, v in sums.items()}
    out.update(epoch_sums)
    out["clip_frac"] = 0.0  # no clipping in RWR; kept so the loop can log it
    out["epochs_run"] = epochs_run
    out["kl_early_stop"] = float(stop)
    out.update(ac.std_summary())
    return out
