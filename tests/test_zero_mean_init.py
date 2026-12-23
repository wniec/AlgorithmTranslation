"""``--zero-mean-init``: the policy starts with an exactly-zero mean action (the
computed prior for targets that have one) and still learns from there."""

import numpy as np
import pytest
import torch

from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior import PRIORS, computed_specific
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.rl.grpo import GRPOConfig, train_grpo
from algorithm_translation.rl.policy import TranslationPolicy
from algorithm_translation.rl.scoring import SwitchScorer
from algorithm_translation.state.canonical import CanonicalState
from algorithm_translation.suite import IOHSuite, build_problem_ids
from algorithm_translation.train_loop import load_translator, make_checkpoint


def _swarm(B=2, N=12, D=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return CanonicalState(
        "PSO",
        torch.randn(B, N, D, generator=g),
        torch.randn(B, N, generator=g),
        torch.randn(B, D, generator=g),
        torch.randn(B, generator=g),
        {
            "velocity": torch.randn(B, N, D, generator=g),
            "pbest_x": torch.randn(B, N, D, generator=g),
        },
    )


def test_mean_action_is_exactly_zero_for_every_target():
    for target in ("PSO", *sorted(PRIORS)):
        ac = TranslationPolicy("PSO", target, hidden=32, n_layers=1, zero_mean_init=True)
        s = _swarm()
        ctx = NormContext.from_shared(s.positions, s.values)
        z = ac.translator.encode(s, ctx)
        mean = ac.translator.decoder.action_mean(z, s.positions, ctx)
        assert torch.equal(mean, torch.zeros_like(mean)), target
        # The default init is only near zero.
        ref = TranslationPolicy("PSO", target, hidden=32, n_layers=1)
        z = ref.translator.encode(s, ctx)
        assert ref.translator.decoder.action_mean(z, s.positions, ctx).abs().max() > 0


def test_deterministic_translation_is_the_prior():
    for target in sorted(PRIORS):
        ac = TranslationPolicy("PSO", target, hidden=32, n_layers=1, zero_mean_init=True).eval()
        s = _swarm()
        ctx = NormContext.from_shared(s.positions, s.values)
        with torch.no_grad():
            out = ac.translator.translate(s, ctx).specific
        prior = computed_specific(target, s, ctx)
        for k in out:
            assert torch.equal(out[k], prior[k]), (target, k)


def test_madde_zero_action_scores_exactly_the_baseline():
    """SPSO -> MADDE: the reward of an untrained zero-mean policy is 0."""
    policy = TranslationPolicy("SPSO", "MADDE", hidden=16, n_layers=1, zero_mean_init=True)
    env = TranslationEnv(
        "SPSO",
        "MADDE",
        build_problem_ids({1, 8}, dims=[2, 5], instances=[1]),
        IOHSuite(),
        fe_multiplier=200,
        reward_mode="relative",
        seed=0,
    )
    for _ in range(3):
        obs = env.reset()
        for seed in env.scorer.seeds:
            zero, prior = policy.act_mean(obs, seed), env.scorer.relative_baseline_native(seed)
            for key in ("x", "y", "archive"):
                assert np.array_equal(zero[key], prior[key]), key
            assert len(zero["archive"])
            assert SwitchScorer(env.switch, ["relative"], [seed]).score(zero).reward == 0.0


def test_a_madde_model_from_before_its_prior_is_refused(tmp_path):
    ckpt = make_checkpoint(TranslationPolicy("SPSO", "MADDE", hidden=16, n_layers=1), {})
    path = tmp_path / "m.pt"
    torch.save(ckpt, path)
    assert load_translator(str(path)).algo_b == "MADDE"
    ckpt["state_dict"]["decoder.set_head.net.0.weight"] = torch.zeros(1)
    torch.save(ckpt, path)
    with pytest.raises(SystemExit, match="retrain"):
        load_translator(str(path))


def test_training_moves_the_mean_away_from_zero():
    torch.manual_seed(0)
    ac = TranslationPolicy("PSO", "CMAES", hidden=16, n_layers=1, zero_mean_init=True)
    env = TranslationEnv(
        "PSO",
        "CMAES",
        build_problem_ids({1, 2}, dims=[2], instances=[1]),
        IOHSuite(),
        fe_multiplier=200,
        n_source=12,
        n_target=12,
        reward_mode="noswitch",
        seed=0,
    )
    cfg = GRPOConfig(
        updates=2,
        groups_per_update=3,
        group_size=4,
        epochs=2,
        minibatch_size=8,
        seed=1,
        log_every=0,
    )
    train_grpo(ac, [env], cfg)
    dec = ac.translator.decoder
    assert dec.pd_head.weight.abs().max() > 0
