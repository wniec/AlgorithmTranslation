"""Mixtures of BBOB functions (suite/mixtures.py): only training
functions ever get weight, a problem rebuilds exactly from its id, and the
optimizers and env run on them like on any BBOB problem."""

import argparse

import numpy as np
import pytest

from algorithm_translation.cli.scenario import (
    add_scenario_args,
    problem_sets,
    resolve_test_ids,
    split_from_args,
    split_record,
)
from algorithm_translation.models.prior import prior_native
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.suite import IOHSuite, problem_dim
from algorithm_translation.suite.bbob_splits import ALL_FUNCTIONS, cv_folds
from algorithm_translation.suite.mixtures import (
    add_mixtures,
    is_mixture,
    mixture_count,
    mixture_id,
    mixture_problem,
    mixture_spec,
    parse_mixture_id,
)


def _train_args(*argv):
    p = argparse.ArgumentParser()
    add_scenario_args(p)
    return p.parse_args(list(argv))


def test_mixtures_stay_on_their_side_of_the_split():
    args = _train_args("--dims", "5", "10", "--mixture-fraction", "0.5")
    held_out = cv_folds()[0]
    for ids, own in zip(problem_sets(args), (ALL_FUNCTIONS - held_out, held_out), strict=True):
        mixtures = [i for i in ids if is_mixture(i)]
        assert len(mixtures) == len(ids) / 2
        for pid in mixtures:
            fids, _, _ = parse_mixture_id(pid)
            assert set(fids) <= own
            # The problem IOH actually builds: zero weight on every other function.
            w = np.asarray(mixture_problem(pid).weights)
            assert {i + 1 for i in np.flatnonzero(w)} == set(fids)


def test_train_and_test_share_no_problem():
    train, test = problem_sets(_train_args("--dims", "5", "--mixture-fraction", "0.9"))
    assert sum(map(is_mixture, train)) == 9 * 16 * 15 and sum(map(is_mixture, test)) == 9 * 8 * 15
    assert not set(train) & set(test)


def test_fraction_is_per_dimension_and_ids_are_unique():
    args = _train_args("--dims", "5", "10", "--mixture-fraction", "0.5")
    plain, _ = split_from_args(args)
    train, _ = problem_sets(args)
    assert len(set(train)) == len(train)
    for d in (5, 10):
        ids = [i for i in train if problem_dim(i) == d]
        n_mix = sum(map(is_mixture, ids))
        assert n_mix == len(ids) - n_mix == 16 * 15  # one mixture per BBOB problem
    assert mixture_count(240, 0.2) == 60
    assert [i for i in train if not is_mixture(i)] == plain
    no_mix = _train_args("--dims", "5")
    assert problem_sets(no_mix) == split_from_args(no_mix)


def test_mixtures_are_deterministic():
    a = add_mixtures(["bbob_f004_i01_d05", "bbob_f010_i01_d05", "bbob_f013_i01_d05"], 0.5, 3)
    b = add_mixtures(["bbob_f004_i01_d05", "bbob_f010_i01_d05", "bbob_f013_i01_d05"], 0.5, 3)
    assert a == b
    pid = mixture_id([13, 4], 7, 5)
    assert pid == "mabbob_f04-13_s00007_d05"
    s1, s2 = mixture_spec(pid), mixture_spec(pid)
    assert np.array_equal(s1["xopt"], s2["xopt"]) and np.array_equal(s1["weights"], s2["weights"])
    x = np.random.default_rng(0).uniform(-5, 5, 5)
    assert IOHSuite().get_problem(pid)(x) == IOHSuite().get_problem(pid)(x)


def test_mixture_problem_has_a_valid_optimum():
    p = IOHSuite().get_problem(mixture_id([4, 10, 13], 0, 10))
    assert p.dimension == 10
    assert np.all(p.lower_bounds == -5) and np.all(p.upper_bounds == 5)
    x_opt = np.asarray(p._p.optimum.x)
    assert np.all(np.abs(x_opt) <= 4.0)
    assert p(x_opt) == pytest.approx(p.optimum, abs=1e-9)
    xs = np.random.default_rng(1).uniform(-5, 5, (200, 10))
    assert min(p(x) for x in xs) > p.optimum


def test_every_kind_of_problem_knows_its_optimum():
    """AOCC needs it: finite, never beaten, and reached at the known best point."""
    suite = IOHSuite()
    for pid in (*(f"bbob_f{f:03d}_i03_d05" for f in range(1, 25)), mixture_id([4, 10], 0, 5)):
        p = suite.get_problem(pid)
        assert np.isfinite(p.optimum)
        xs = np.random.default_rng(1).uniform(-5, 5, (50, 5))
        assert min(p(x) for x in xs) >= p.optimum
        assert p(np.asarray(p._p.optimum.x)) == pytest.approx(p.optimum, abs=1e-6)


def test_eval_follows_the_checkpoint():
    args = _train_args("--dims", "2", "--mixture-fraction", "0.5")
    args.switch_cdb = 1.0
    train, test = problem_sets(args)
    record = split_record(args, train, test)
    p = argparse.ArgumentParser()
    add_scenario_args(p, for_eval=True)
    assert resolve_test_ids(p.parse_args([]), record) == test
    # A checkpoint without a stored split cannot be evaluated.
    with pytest.raises(SystemExit, match="no train/test split"):
        resolve_test_ids(p.parse_args([]), None)
    # A checkpoint from before the test side was augmented keeps its stored test set.
    old = {**record, "test_ids": split_from_args(args)[1]}
    assert resolve_test_ids(p.parse_args([]), old) == old["test_ids"]
    # One trained on warped values (the removed --rubber-ruler) is refused.
    warped = {**record, "train_ids": [f"rr00001__{i}" for i in train]}
    with pytest.raises(SystemExit, match="rubber-ruler"):
        resolve_test_ids(p.parse_args([]), warped)


def test_test_mixture_fraction_gives_models_the_same_held_out_problems():
    # A model trained on BBOB alone and one trained with mixtures, on the same fold.
    records = {}
    for frac in ("0", "0.9"):
        args = _train_args("--split", "cv", "--dims", "2", "5", "--mixture-fraction", frac)
        args.switch_cdb = 8.0
        records[frac] = split_record(args, *problem_sets(args))
    p = argparse.ArgumentParser()
    add_scenario_args(p, for_eval=True)
    # By default each is scored on its own held-out set ...
    assert resolve_test_ids(p.parse_args([]), records["0"]) != records["0.9"]["test_ids"]
    # ... and with the option on the same one: the mixtures training would have drawn.
    same = p.parse_args(["--test-mixture-fraction", "0.9"])
    assert resolve_test_ids(same, records["0"]) == records["0.9"]["test_ids"]
    assert resolve_test_ids(same, records["0.9"]) == records["0.9"]["test_ids"]
    only_bbob = p.parse_args(["--test-mixture-fraction", "0"])
    assert resolve_test_ids(only_bbob, records["0.9"]) == records["0"]["test_ids"]


def test_test_dims_gives_models_trained_on_fewer_dims_the_same_held_out_problems():
    records = {}
    for dims in (["2", "3"], ["2", "3", "5"]):
        args = _train_args("--split", "cv", "--dims", *dims, "--mixture-fraction", "0.9")
        args.switch_cdb = 8.0
        records[len(dims)] = split_record(args, *problem_sets(args))
    p = argparse.ArgumentParser()
    add_scenario_args(p, for_eval=True)
    small, full = records[2], records[3]
    assert resolve_test_ids(p.parse_args([]), small) != full["test_ids"]
    # At the larger model's dims, D=5 included, the smaller one gets exactly its problems.
    same = p.parse_args(["--test-dims", "2", "3", "5", "--test-mixture-fraction", "0.9"])
    assert resolve_test_ids(same, small) == full["test_ids"]
    assert resolve_test_ids(same, full) == full["test_ids"]
    # The mixture fraction defaults to the checkpoint's.
    assert resolve_test_ids(p.parse_args(["--test-dims", "2", "3", "5"]), small) == full["test_ids"]


def test_bad_mixture_ids_are_rejected():
    with pytest.raises(ValueError):
        parse_mixture_id("mabbob_f04-04_s00000_d05")  # repeated function
    with pytest.raises(ValueError):
        parse_mixture_id("mabbob_f25-04_s00000_d05")  # no such function
    with pytest.raises(ValueError):
        add_mixtures(["bbob_f004_i01_d05"], 0.5)  # one function: nothing to mix
    with pytest.raises(ValueError):
        mixture_count(10, 1.0)


def test_env_scores_a_handoff_on_a_mixture():
    pid = mixture_id([4, 10], 0, 5)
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
