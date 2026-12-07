"""Rubber-ruler augmentation (suite/rubber_ruler.py): a random strictly
increasing warp of a BBOB problem's objective values that preserves the optimum
and the ordering of points, rebuilds exactly from its id, and runs in the env
like any BBOB problem."""

import argparse

import numpy as np
import pytest

from algorithm_translation.cli.scenario import add_scenario_args, split_from_args
from algorithm_translation.models.prior import prior_native
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.suite import IOHSuite, problem_dim
from algorithm_translation.suite.mixtures import is_mixture, mixture_id
from algorithm_translation.suite.rubber_ruler import (
    add_rubber_ruler,
    is_rubber,
    parse_rubber_id,
    psi_grid,
    rubber_id,
)


def _train_args(*argv):
    p = argparse.ArgumentParser()
    add_scenario_args(p)
    return p.parse_args(list(argv))


def test_id_round_trip():
    pid = rubber_id("bbob_f003_i01_d10", 42)
    assert pid == "rr00042__bbob_f003_i01_d10"
    assert is_rubber(pid) and not is_rubber("bbob_f003_i01_d10")
    assert parse_rubber_id(pid) == ("bbob_f003_i01_d10", 42)
    assert problem_dim(pid) == 10  # trailing _d parses through the prefix
    with pytest.raises(ValueError):
        rubber_id(pid, 1)  # cannot wrap a wrapped id
    with pytest.raises(ValueError):
        parse_rubber_id("bbob_f003_i01_d10")


def test_psi_is_a_normalized_increasing_map():
    for seed in range(20):
        _, psi = psi_grid(seed)
        assert psi[0] == pytest.approx(0.0, abs=1e-12)
        assert psi[-1] == pytest.approx(1.0, abs=1e-12)
        assert np.all(np.diff(psi) > 0)  # strictly increasing
    assert psi_grid(7)[1] is psi_grid(7)[1]  # cached


def test_warp_preserves_optimum_and_order():
    base_id = "bbob_f015_i03_d05"
    pid = rubber_id(base_id, 11)
    suite = IOHSuite()
    base, warped = suite.get_problem(base_id), suite.get_problem(pid)
    assert warped.dimension == base.dimension
    assert np.array_equal(warped.lower_bounds, base.lower_bounds)
    # Optimum value is unchanged (psi fixes the endpoints).
    assert warped.optimum == pytest.approx(base.optimum)
    xs = np.random.default_rng(0).uniform(-5, 5, (300, 5))
    yb = np.array([base(x) for x in xs])
    yw = np.array([warped(x) for x in xs])
    assert np.all(yw >= warped.optimum - 1e-9)
    # Strictly increasing warp: the ranking of points is identical.
    assert np.array_equal(np.argsort(yb), np.argsort(yw))
    # ...and it genuinely bends the interior (not the identity).
    assert not np.allclose(yb, yw)


def test_warp_is_deterministic_across_suites():
    pid = rubber_id("bbob_f007_i02_d05", 5)
    x = np.random.default_rng(1).uniform(-5, 5, 5)
    assert IOHSuite().get_problem(pid)(x) == IOHSuite().get_problem(pid)(x)


def test_can_warp_a_mixture():
    pid = rubber_id(mixture_id([4, 10], 0, 5), 3)
    p = IOHSuite().get_problem(pid)
    assert p.dimension == 5
    x = np.random.default_rng(2).uniform(-5, 5, 5)
    assert np.isfinite(p(x))


def test_add_rubber_ruler_wraps_only_bbob_and_is_deterministic():
    base = ["bbob_f004_i01_d05", "bbob_f010_i01_d05", mixture_id([4, 10], 0, 5)]
    a = add_rubber_ruler(base, 0.5, 3)
    assert a == add_rubber_ruler(base, 0.5, 3)  # deterministic in seed
    copies = [i for i in a if is_rubber(i)]
    # fraction 0.5 over the 2 pure-BBOB problems -> 2 copies; the mixture is skipped.
    assert len(copies) == 2
    for pid in copies:
        base_id, _ = parse_rubber_id(pid)
        assert not is_mixture(base_id) and not is_rubber(base_id)
    assert add_rubber_ruler(base, 0.0, 3) == base  # fraction 0: unchanged


def test_fraction_is_per_dimension_via_the_cli():
    args = _train_args("--dims", "5", "10", "--rubber-ruler-fraction", "0.5")
    train, test = split_from_args(args)
    assert len(set(train)) == len(train)
    assert not any(is_rubber(i) for i in test)  # training-only
    for d in (5, 10):
        ids = [i for i in train if problem_dim(i) == d]
        n_rr = sum(map(is_rubber, ids))
        assert n_rr == len(ids) - n_rr  # one warped copy per BBOB problem


def test_env_scores_a_handoff_on_a_warped_problem():
    pid = rubber_id("bbob_f015_i01_d05", 1)
    env = TranslationEnv(
        "MADDE",
        "CMAES",
        [pid],
        IOHSuite(),
        fe_multiplier=300,
        reward_mode="absolute",
        seed=0,
    )
    for _ in range(50):
        obs, _ = env.reset()
        if env.source_has_full_state():
            break
    assert env.source_has_full_state()
    reward, _ = env.evaluate_action(prior_native("MADDE", obs["native"], "CMAES", obs["target_n"]))
    assert np.isfinite(reward) and 0.0 <= reward <= 1.0  # absolute AOCC
