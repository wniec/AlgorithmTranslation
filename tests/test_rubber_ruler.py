"""Rubber-ruler augmentation (suite/rubber_ruler.py): a random strictly
increasing warp of a BBOB problem's objective values that preserves the optimum
and the ordering of points, rebuilds exactly from its id, and runs in the env
like any BBOB problem."""

import argparse

import numpy as np
import pytest

from algorithm_translation.cli.scenario import (
    add_scenario_args,
    exclude_train_ids,
    problem_sets,
    resolve_test_ids,
    split_from_args,
    split_record,
)
from algorithm_translation.models.prior import prior_native
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.suite import IOHSuite, problem_dim
from algorithm_translation.suite.mixtures import is_mixture, mixture_id
from algorithm_translation.suite.rubber_ruler import (
    add_rubber_ruler,
    base_problem,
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


def test_add_rubber_ruler_warps_every_problem():
    base = ["bbob_f004_i01_d05", "bbob_f010_i01_d05", mixture_id([4, 10], 0, 5)]
    warped = add_rubber_ruler(base)
    assert warped == add_rubber_ruler(base)
    assert all(map(is_rubber, warped))
    assert [base_problem(i) for i in warped] == base
    assert len({parse_rubber_id(i)[1] for i in warped}) == 3  # each its own warp


def test_the_flag_warps_both_sides_or_neither():
    options = ("--dims", "5", "10", "--mixture-fraction", "0.9")
    plain = problem_sets(_train_args(*options))
    warped = problem_sets(_train_args(*options, "--rubber-ruler"))
    for p, w in zip(plain, warped, strict=True):
        assert not any(map(is_rubber, p)) and all(map(is_rubber, w))
        assert [base_problem(i) for i in w] == p
        # The warp does not change the share of mixtures.
        assert sum(map(is_mixture, p)) == pytest.approx(0.9 * len(p), abs=2)
    warps = [{parse_rubber_id(i)[1] for i in w} for w in warped]
    assert len(warps[0] & warps[1]) < 3  # the sides draw their own (31-bit seeds)


def test_eval_follows_the_checkpoint():
    args = _train_args("--dims", "2", "--mixture-fraction", "0.5", "--rubber-ruler")
    args.switch_cdb = 1.0
    train, test = problem_sets(args)
    record = split_record(args, train, test)
    p = argparse.ArgumentParser()
    add_scenario_args(p, for_eval=True)
    assert resolve_test_ids(p.parse_args([]), record) == test
    # The same split rebuilt from the flags is augmented the same way.
    assert resolve_test_ids(p.parse_args(["--scenario", "lopo", "-d", "2"]), record) == test
    # A checkpoint from before the test side was augmented keeps its stored test set.
    old = {**record, "test_ids": split_from_args(args)[1]}
    assert resolve_test_ids(p.parse_args([]), old) == old["test_ids"]


def test_a_warped_training_problem_is_not_held_out():
    split = {"scenario": "lopo", "train_ids": [rubber_id("bbob_f004_i01_d05", 3)]}
    ids = ["bbob_f004_i01_d05", "bbob_f010_i01_d05"]
    assert exclude_train_ids(ids, split) == ids[1:]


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
    obs = env.reset()
    native = prior_native("MADDE", obs["native"], "CMAES", obs["target_n"])
    reward = env.evaluate_action(native).reward
    assert np.isfinite(reward) and 0.0 <= reward <= 1.0  # absolute AOCC
