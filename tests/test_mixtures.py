"""Training mixtures of BBOB functions (suite/mixtures.py): only training
functions ever get weight, a problem rebuilds exactly from its id, and the
optimizers and env run on them like on any BBOB problem."""

import argparse

import numpy as np
import pytest

from algorithm_translation.cli.scenario import add_scenario_args, split_from_args
from algorithm_translation.models.prior import prior_native
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.suite import IOHSuite, problem_dim
from algorithm_translation.suite.bbob_splits import split_functions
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


def test_lopo_mixtures_never_weight_a_held_out_function():
    args = _train_args("--dims", "5", "10", "--mixture-fraction", "0.5")
    train, test = split_from_args(args)
    train_f, test_f = split_functions("easy")
    mixtures = [i for i in train if is_mixture(i)]
    assert mixtures and not any(is_mixture(i) for i in test)
    for pid in mixtures:
        fids, _, _ = parse_mixture_id(pid)
        assert set(fids) <= train_f
        # The problem IOH actually builds: zero weight on every other function.
        w = np.asarray(mixture_problem(pid).weights)
        assert {i + 1 for i in np.flatnonzero(w)} == set(fids)
        assert not ({i + 1 for i in np.flatnonzero(w)} & test_f)


def test_fraction_is_per_dimension_and_ids_are_unique():
    args = _train_args("--dims", "5", "10", "--mixture-fraction", "0.5")
    train, _ = split_from_args(args)
    assert len(set(train)) == len(train)
    for d in (5, 10):
        ids = [i for i in train if problem_dim(i) == d]
        n_mix = sum(map(is_mixture, ids))
        assert n_mix == len(ids) - n_mix == 16 * 15  # one mixture per BBOB problem
    assert mixture_count(240, 0.2) == 60
    assert split_from_args(_train_args("--dims", "5"))[0] == [
        i for i in train if problem_dim(i) == 5 and not is_mixture(i)
    ]  # fraction 0: the plain split, unchanged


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
    for _ in range(50):
        obs, _ = env.reset()
        if env.source_has_full_state():
            break
    assert env.source_has_full_state()
    reward, _ = env.evaluate_action(prior_native("MADDE", obs["native"], "CMAES", obs["target_n"]))
    assert np.isfinite(reward) and 0.0 <= reward <= 1.0  # absolute AOCC
