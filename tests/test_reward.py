"""Unit tests for the pure per-segment reward scoring in ``algorithm_translation.rl.reward``.

These exercise the AOCC / endpoint math directly (bounds, monotonicity, the
floor clamp, short histories) rather than through the
env, so the scoring contract is pinned independently of the optimizer runs.
"""

import math

import numpy as np

from algorithm_translation.rl.reward import (
    _REWARD_EPS,
    _log_scale,
    log_scaled_improvement,
    run_term,
    scaled_improvement,
    segment_aocc,
)
from tests.conftest import run_one


def test_scaled_improvement_bounds():
    assert scaled_improvement(10.0, 5.0, 5.0) == 1.0  # full gap closed -> 1
    assert scaled_improvement(5.0, 5.0, 5.0) == 0.0  # no change
    assert scaled_improvement(5.0, 6.0, 5.0) == 0.0  # worse -> clamped to 0
    assert 0.0 < scaled_improvement(10.0, 9.0, 5.0) < 1.0


def test_log_scale_zero_and_monotonic():
    assert _log_scale(0.0) == 0.0
    # Strictly increasing in the scaled improvement.
    assert _log_scale(0.1) < _log_scale(0.5) < _log_scale(1.0)
    # A full [0,1] improvement maps to log(1 + 1/eps).
    assert math.isclose(_log_scale(1.0), math.log(1 + 1 / _REWARD_EPS), rel_tol=1e-6)


def test_aocc_of_a_run_without_evaluations_is_zero():
    assert segment_aocc([], prev_best=10.0, optimum=0.0, decades=4.0) == 0.0


def test_aocc_after_the_history_ended_keeps_the_final_best():
    y = np.array([5.0, 1.0, 3.0])
    v = segment_aocc(y, prev_best=10.0, optimum=0.0, decades=4.0, skip=3)
    assert math.isclose(v, 0.25, rel_tol=1e-9)  # one decade below the gap at the switch
    worse = segment_aocc(np.array([20.0]), prev_best=10.0, optimum=0.0, decades=4.0, skip=5)
    assert worse == 0.0


def test_aocc_resolves_gaps_below_float32():
    """A gap of 1e-6 around an optimum of -1000 vanishes in float32."""
    y = np.array([-1000.0 + 1e-6] * 10)
    v = segment_aocc(y, prev_best=-1000.0 + 1e-4, optimum=-1000.0, decades=4.0)
    assert math.isclose(v, 0.5, abs_tol=1e-5)


def test_optimizers_record_float64_values():
    opt, _ = run_one("SPSO", target_fe=200)
    history = np.asarray(opt.y_history)
    assert history.dtype == np.float64
    assert history.min() == opt.best_so_far_y


def test_aocc_bounded_in_unit_interval():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.uniform(0.0, 10.0, size=rng.integers(1, 40))
        v = segment_aocc(y, prev_best=10.0, optimum=0.0, decades=4.0)
        assert 0.0 - 1e-12 <= v <= 1.0 + 1e-12


def test_aocc_rewards_earlier_convergence():
    # Same endpoint (1.0), but 'fast' reaches it immediately -> higher area.
    fast = segment_aocc(np.array([1.0] * 50), prev_best=10.0, optimum=0.0, decades=4.0)
    slow = segment_aocc(np.array([9.0] * 49 + [1.0]), prev_best=10.0, optimum=0.0, decades=4.0)
    assert fast > slow
    # fast sits one decade below the gap-at-switch the whole time: v = 1/4.
    assert math.isclose(fast, 0.25, rel_tol=1e-9)


def test_aocc_caps_at_one_when_optimum_reached():
    # Reaching the optimum clamps the gap to the floor g_lo -> full credit 1.0.
    v = segment_aocc(np.array([0.0] * 10), prev_best=10.0, optimum=0.0, decades=4.0)
    assert math.isclose(v, 1.0, rel_tol=1e-9)


def test_aocc_zero_when_never_below_incumbent():
    # A run that never improves on prev_best earns zero area.
    assert segment_aocc(np.array([10.0] * 10), prev_best=10.0, optimum=0.0, decades=4.0) == 0.0
    assert segment_aocc(np.array([20.0] * 10), prev_best=10.0, optimum=0.0, decades=4.0) == 0.0


def test_run_term_measures():
    result = {"best_so_far_y": 5.0, "y_history": np.array([1.0] * 50)}
    aocc = run_term(result, 10.0, 0.0, measure="aocc", decades=4.0)
    assert math.isclose(aocc, 0.25, rel_tol=1e-9)
    # The endpoint measure looks only at the final best, scaled by the gap at the switch.
    endpoint = run_term(result, 10.0, 0.0, measure="endpoint", decades=4.0)
    assert math.isclose(endpoint, log_scaled_improvement(10.0, 5.0, 10.0), rel_tol=1e-9)
