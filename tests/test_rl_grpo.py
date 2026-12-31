"""GRPO: group-relative advantages, scoring several candidates from one switch, the
update's minibatches, and training runs that a seed fully determines."""

import copy
import itertools
import math

import numpy as np
import pytest
import torch

from algorithm_translation.rl.grpo import (
    GroupCollector,
    GRPOConfig,
    group_advantages,
    train_grpo,
    update,
)
from algorithm_translation.rl.policy import TranslationPolicy, _ctx
from algorithm_translation.state.canonical import collate
from tests.test_rl_env import make_env

SMALL = {
    "updates": 2,
    "groups_per_update": 3,
    "group_size": 4,
    "epochs": 2,
    "minibatch_size": 8,
    "seed": 1,
    "log_every": 0,
}


def _policy(source="PSO", target="CMAES"):
    torch.manual_seed(0)
    return TranslationPolicy(source, target, hidden=16, n_layers=1)


def test_group_advantages():
    # Mean-centered only (Dr. GRPO), never rescaled by the group std.
    np.testing.assert_allclose(group_advantages([1.0, 2.0, 3.0, 6.0]), [-2.0, -1.0, 0.0, 3.0])
    # The action made no difference -> no signal.
    np.testing.assert_array_equal(group_advantages([0.5, 0.5, 0.5]), np.zeros(3))


def test_candidates_share_the_switch_and_its_baselines():
    env = make_env(reward_mode="noswitch,coldtarget", reward_seeds=2)
    candidates = _policy().act_group(env.reset(), 3, seed=0)

    calls = []
    run_baseline = env.scorer._run_baseline
    env.scorer._run_baseline = lambda *key: calls.append(key) or run_baseline(*key)
    scored = [env.evaluate_action(native) for native in candidates.natives]
    # Each baseline ran once per seed, not once per candidate.
    assert sorted(calls) == sorted(
        (mode, seed) for mode in ("noswitch", "coldtarget") for seed in env.scorer.seeds
    )
    assert set(scored[0].components) == {"noswitch", "coldtarget"}
    # Same action, same seeds -> same reward.
    assert env.evaluate_action(candidates.natives[0]) == scored[0]


def test_act_group_is_seeded_and_its_log_probs_match_the_policy():
    obs, policy = make_env().reset(), _policy()
    group = policy.act_group(obs, 4, seed=5)
    assert not torch.allclose(group.actions[0], group.actions[1])  # distinct samples
    assert torch.equal(group.actions, policy.act_group(obs, 4, seed=5).actions)
    assert not torch.allclose(group.actions, policy.act_group(obs, 4, seed=6).actions)
    log_probs, entropy = policy.log_prob_entropy([group.state], group.actions[None])
    torch.testing.assert_close(log_probs[0].detach(), group.log_probs, rtol=1e-4, atol=1e-4)
    assert torch.isfinite(entropy).all()


def test_grpo_runs_and_metrics_finite():
    log = train_grpo(_policy(), [make_env()], GRPOConfig(**SMALL))
    assert len(log.history) == 2
    for row in log.history:
        assert row["n_groups"] == 3 and row["n_samples"] == 12
        assert all(math.isfinite(v) for v in row.values())


@pytest.mark.parametrize("n_workers", [1, 2])
def test_a_seed_determines_the_training_run(n_workers):
    """Repeating a run gives the same weights and metrics, with any number of workers."""

    def run(workers):
        envs = [make_env("MADDE", "CMAES", n_source=None, n_target=None, seed=s) for s in (0, 1)]
        policy = _policy("MADDE", "CMAES")
        log = train_grpo(policy, envs, GRPOConfig(**SMALL, n_workers=workers))
        return policy.state_dict(), log.history

    weights, history = run(1)
    weights_again, history_again = run(n_workers)
    assert history == history_again
    assert all(torch.equal(v, weights_again[k]) for k, v in weights.items())


def test_groups_without_a_source_state_are_replaced(monkeypatch):
    env = make_env()
    reset = env.reset
    monkeypatch.setattr(env, "reset", lambda e: None if e % 2 else reset(e))
    with GroupCollector(_policy(), [env], GRPOConfig(**SMALL)) as collector:
        assert len(collector.collect()) == 3

    monkeypatch.setattr(env, "reset", lambda e: None)
    collector = GroupCollector(_policy(), [env], GRPOConfig(**SMALL))
    with pytest.raises(RuntimeError):
        collector.collect()


def _groups(policy, sizes):
    """One group per source population size."""
    groups = []
    for i, n in enumerate(sizes):
        cfg = GRPOConfig(**{**SMALL, "groups_per_update": 1, "seed": i})
        with GroupCollector(policy, [make_env(n_source=n, seed=i)], cfg) as collector:
            groups += collector.collect()
    return groups


def test_a_minibatch_mixes_population_sizes():
    """The number of steps follows from ``minibatch_size`` alone, and a step on groups of
    different shapes uses the mean of their gradients."""
    policy = _policy()
    groups = _groups(policy, [8, 10, 12, 14])
    assert len({g.state.n for g in groups}) == 4

    def gradient(groups):
        clone = copy.deepcopy(policy)
        opt = torch.optim.SGD(clone.parameters(), lr=0.0)
        steps = []
        opt.register_step_post_hook(lambda *_: steps.append(1))
        cfg = GRPOConfig(**{**SMALL, "epochs": 1, "minibatch_size": 16, "max_grad_norm": 1e9})
        update(clone, opt, groups, cfg)
        assert len(steps) == 1
        return torch.cat(
            [
                (torch.zeros_like(p) if p.grad is None else p.grad).flatten()
                for p in clone.parameters()
            ]
        )

    separate = torch.stack([gradient([g]) for g in groups]).mean(0)
    torch.testing.assert_close(gradient(groups), separate, rtol=1e-3, atol=1e-5)


def test_target_kl_stops_after_an_epoch():
    cfg = GRPOConfig(**{**SMALL, "updates": 1, "epochs": 4, "target_kl": 1e-9})
    row = train_grpo(_policy(), [make_env()], cfg).history[0]
    assert row["kl_early_stop"] == 1.0
    assert row["epochs_run"] == 1
    assert "clip_frac/epoch0" in row and "clip_frac/epoch1" not in row
    assert row["approx_kl"] == row["approx_kl/epoch0"] > 1.5e-9

    cfg.target_kl = None
    row = train_grpo(_policy(), [make_env()], cfg).history[0]
    assert row["kl_early_stop"] == 0.0 and row["epochs_run"] == 4
    assert all(f"approx_kl/epoch{e}" in row for e in range(4))


def test_std_ceiling_and_lr_factor_schedules():
    from algorithm_translation.rl.grpo.config import lr_factor, std_ceiling

    assert std_ceiling(0, 5, -1.5, -3.0) == -1.5
    assert std_ceiling(4, 5, -1.5, -3.0) == -3.0
    assert std_ceiling(2, 5, -1.5, -3.0) == pytest.approx(-2.25)
    # held at the start up to decay_start * (updates - 1), then linear to the end
    assert std_ceiling(2, 5, -1.5, -3.0, 0.5) == -1.5
    assert std_ceiling(3, 5, -1.5, -3.0, 0.5) == pytest.approx(-2.25)
    assert std_ceiling(4, 5, -1.5, -3.0, 0.5) == -3.0
    f = [lr_factor(u, 11, 0.1, 0.5) for u in range(11)]
    assert f[:6] == [1.0] * 6  # constant over the first half
    assert f[-1] == pytest.approx(0.1)
    assert all(a >= b for a, b in itertools.pairwise(f))


def test_log_std_ceiling_caps_the_std_and_travels_in_the_state_dict():
    policy = TranslationPolicy("PSO", "CMAES", hidden=16, n_layers=1, log_std_init=-1.0)
    policy.set_log_std_max(-2.0)
    assert torch.all(policy.log_std <= -2.0)
    with torch.no_grad():  # a residual that pushes the std up is capped too
        policy.std_token_head.bias.fill_(5.0)
    obs = make_env().reset()
    batch = collate([policy.source_state(obs)])
    z = policy.translator.encode(batch, _ctx(batch))
    assert torch.all(policy.action_std(z, batch.n) <= math.exp(-2.0) + 1e-6)
    copy_ = TranslationPolicy("PSO", "CMAES", hidden=16, n_layers=1)
    copy_.load_state_dict(policy.state_dict())
    assert float(copy_.log_std_max) == -2.0
    old = {k: v for k, v in policy.state_dict().items() if k != "log_std_max"}
    copy_.load_state_dict(old)  # a checkpoint from before the ceiling
    assert math.isinf(float(copy_.log_std_max))


def test_schedules_in_training():
    cfg = GRPOConfig(**{**SMALL, "updates": 3, "lr": 1e-4, "log_std_final": -2.5, "lr_final": 1e-5})
    policy = TranslationPolicy("PSO", "CMAES", hidden=16, n_layers=1, log_std_init=-1.0)
    log = train_grpo(policy, [make_env()], cfg)
    caps = [row["policy_std_cap"] for row in log.history]
    lrs = [row["lr"] for row in log.history]
    assert caps == pytest.approx([math.exp(-1.0), math.exp(-1.75), math.exp(-2.5)])
    assert lrs[0] == pytest.approx(1e-4) and lrs[-1] == pytest.approx(1e-5)
    for row, cap in zip(log.history, caps, strict=True):
        assert row["policy_std_max"] <= cap + 1e-6
    plain = train_grpo(_policy(), [make_env()], GRPOConfig(**SMALL)).history[0]
    assert "policy_std_cap" not in plain and "lr" not in plain
