"""TranslationEnv: one switch per episode, reproducible episodes, and the reward modes.
Driven with a trivial hand-off (only the shared population), so no policy is needed."""

import math

import numpy as np
import pytest

from algorithm_translation.cli.train import parse_args
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.rl.grpo.config import GRPOConfig
from algorithm_translation.rl.grpo.rollout import collect_group
from algorithm_translation.rl.policy import TranslationPolicy
from algorithm_translation.rl.reward import _REWARD_EPS, _log_scale, log_scaled_improvement
from algorithm_translation.rl.scoring import normalize_reward_modes, penalize_loss
from algorithm_translation.suite import IOHSuite, build_problem_ids


def make_env(source="PSO", target="CMAES", **kw):
    options = {"fe_multiplier": 200, "n_source": 12, "n_target": 12, "seed": 0, **kw}
    problems = build_problem_ids({1, 2}, dims=[2], instances=[1])
    return TranslationEnv(source, target, problems, IOHSuite(), **options)


def population_only(obs):
    return {k: obs["native"][k] for k in ("x", "y", "best_x", "best_y")}


def test_switch_leaves_the_rest_of_the_budget_to_the_target():
    env = make_env()
    obs = env.reset()
    sw = env.switch
    assert 0 < sw.n_fe < sw.max_fe == 400
    _, result = env.scorer.run_target(population_only(obs), seed=1)
    assert sw.n_fe + len(result["y_history"]) == sw.max_fe


def test_scoring_needs_a_reset():
    env = make_env()
    with pytest.raises(RuntimeError):
        env.evaluate_action({})


def test_an_episode_depends_only_on_the_seed_and_its_index():
    def play(env, episode):
        obs = env.reset(episode)
        return env.switch.n_fe, env.evaluate_action(population_only(obs)).reward

    first = make_env(seed=3)
    in_order = [play(first, e) for e in range(4)]
    second = make_env(seed=3)
    assert [play(second, e) for e in (3, 1, 0, 2)] == [in_order[e] for e in (3, 1, 0, 2)]
    assert play(make_env(seed=4), 0) != in_order[0]


def test_reset_without_an_index_walks_the_episodes():
    env, indexed = make_env(), make_env()
    for e in range(3):
        env.reset()
        indexed.reset(e)
        assert env.scorer.seeds == indexed.scorer.seeds


def test_every_pass_visits_each_problem_once():
    env = make_env()
    n = len(env.problem_ids)
    for start in (0, n, 2 * n):
        assert {env.problem_at(e) for e in range(start, start + n)} == set(env.problem_ids)


def test_post_switch_seed_varies_per_episode():
    env = make_env(seed=3)
    seeds = []
    for _ in range(3):
        env.reset()
        seeds.append(env.scorer.seeds[0])
    assert len(set(seeds)) == 3


def test_spec_rebuilds_the_same_env():
    env = make_env(seed=5, reward_mode="noswitch,relative", reward_seeds=2)
    again = TranslationEnv(**env.spec())
    assert again.spec() == env.spec()
    rewards = [e.evaluate_action(population_only(e.reset(1))).reward for e in (env, again)]
    assert rewards[0] == rewards[1]


def test_relative_reward_is_zero_for_the_baseline_hand_off():
    env = make_env(reward_mode="relative", seed=5)
    assert env.reward_measure == "aocc"
    for _ in range(3):
        assert env.reset() is not None
        native = env.scorer.relative_baseline_native(env.scorer.seeds[0])
        assert env.evaluate_action(native).reward == 0.0


def test_noswitch_reward_is_a_signed_difference():
    """translated minus the source simply continuing: it can be negative."""
    env = make_env(reward_mode="noswitch", seed=5)
    rewards = [env.evaluate_action(population_only(env.reset())).reward for _ in range(6)]
    assert all(-1.0 <= r <= 1.0 for r in rewards)
    assert min(rewards) < 0


def test_several_modes_sum_their_rewards():
    modes = ["noswitch", "relative", "coldtarget"]
    single = {}
    for mode in modes:
        env = make_env(reward_mode=mode, seed=11)
        scored = env.evaluate_action(population_only(env.reset()))
        assert scored.components == {mode: scored.reward}
        single[mode] = scored.reward
    env = make_env(reward_mode=modes, seed=11)
    scored = env.evaluate_action(population_only(env.reset()))
    assert scored.components == single
    assert scored.reward == pytest.approx(sum(single.values()), abs=1e-12)


def test_loss_penalty_scales_only_losses():
    """The total is penalized after the seed average; the components stay raw."""
    seen = set()
    for episode in range(6):
        scored = []
        for penalty in (1.0, 2.0):
            env = make_env(
                reward_mode="noswitch", seed=5, reward_seeds=2, loss_penalty=penalty
            )
            scored.append(env.evaluate_action(population_only(env.reset(episode))))
        plain, penalized = scored
        assert penalized.components == plain.components
        assert penalized.reward == plain.reward * (2.0 if plain.reward < 0 else 1.0)
        seen.add(plain.reward < 0)
    assert seen == {True, False}  # both sides were exercised
    assert TranslationEnv(**env.spec()).loss_penalty == 2.0
    with pytest.raises(ValueError):
        make_env(loss_penalty=0.5)


def test_raw_gain_is_logged_under_a_loss_penalty():
    policy = TranslationPolicy("PSO", "CMAES", hidden=16, n_layers=1)
    cfg = GRPOConfig(group_size=3)
    assert collect_group(policy, [make_env(reward_mode="relative")], cfg, 0).parts == {}
    env = make_env(reward_mode="relative", loss_penalty=2.0)
    group = collect_group(policy, [env], cfg, 0)
    raw = group.parts["relative"]
    assert group.rewards.tolist() == [penalize_loss(g, 2.0) for g in raw]


@pytest.mark.parametrize(
    "argv", [["--loss-penalty", "0.5"], ["--loss-penalty", "2", "--reward-mode", "absolute"]]
)
def test_meaningless_loss_penalties_are_rejected(argv):
    with pytest.raises(SystemExit):
        parse_args(["MADDE", "CMAES", *argv])


def test_normalize_reward_modes_parsing_and_validation():
    norm = normalize_reward_modes
    assert norm("relative") == ["relative"]
    assert norm("mixed") == ["noswitch", "relative"]
    assert norm("  noswitch , relative ") == ["noswitch", "relative"]
    assert norm(["noswitch", "coldtarget"]) == ["noswitch", "coldtarget"]
    # 'mixed' expands even when it appears inside a list/comma string.
    assert norm("mixed,coldtarget") == ["noswitch", "relative", "coldtarget"]
    for bad in ("", "bogus", [], ["relative", "nope"]):
        with pytest.raises(ValueError):
            norm(bad)


def test_log_scaled_reward_properties():
    assert log_scaled_improvement(5.0, 5.0, 4.0) == 0.0
    assert log_scaled_improvement(5.0, 6.0, 4.0) == 0.0  # worse -> 0
    r_small = log_scaled_improvement(5.0, 4.9, 4.0)
    r_big = log_scaled_improvement(5.0, 1.0, 4.0)
    assert 0.0 < r_small < r_big
    # full-range improvement saturates at log(1 + 1/eps).
    assert math.isclose(_log_scale(1.0), math.log(1 + 1 / _REWARD_EPS), rel_tol=1e-6)


def test_hand_off_has_the_targets_own_population_size():
    for source, target, n_source, n_target in (("PSO", "CMAES", 8, 20), ("CMAES", "PSO", 20, 8)):
        env = make_env(source, target, n_source=n_source, n_target=n_target)
        obs = env.reset()
        assert len(obs["native"]["x"]) == n_source
        assert obs["target_n"] == n_target
        policy = TranslationPolicy(source, target, hidden=16, n_layers=1)
        native = policy.act_mean(obs)
        assert len(native["x"]) == n_target
        assert np.isfinite(env.evaluate_action(native).reward)
