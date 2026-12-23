"""Log-uniform switch-point sampling: fixed count, randomized early-biased
positions, valid spacing."""

import numpy as np

from algorithm_translation.optimizers.base import sample_switch_points


def test_count_monotonic_and_finishes_on_budget():
    rng = np.random.default_rng(0)
    max_fe, pop = 5000, 12
    pts = sample_switch_points(8, max_fe, pop, rng)
    assert len(pts) == 8
    assert pts[-1] == max_fe
    assert np.all(np.diff(pts) >= pop)  # every segment can evaluate a population


def test_independent_per_call():
    a = sample_switch_points(8, 5000, 12, np.random.default_rng(1))
    b = sample_switch_points(8, 5000, 12, np.random.default_rng(2))
    assert not np.array_equal(a, b)  # different streams -> different positions


def test_single_switch_is_budget():
    pts = sample_switch_points(1, 5000, 12, np.random.default_rng(0))
    assert pts.tolist() == [5000]


def test_log_uniform_is_early_biased():
    """More interior switch points fall in the first half of the budget than the
    second, reflecting the log-FE distribution."""
    rng = np.random.default_rng(3)
    max_fe = 10_000
    interior = []
    for _ in range(400):
        pts = sample_switch_points(3, max_fe, 1, rng)
        interior.extend(pts[:-1].tolist())  # drop the final max_fe target
    interior = np.array(interior)
    first_half = (interior < max_fe / 2).mean()
    assert first_half > 0.6  # log-uniform concentrates mass early


def _first_half_fraction(cdb, n=400, seed=7):
    rng = np.random.default_rng(seed)
    max_fe = 10_000
    interior = []
    for _ in range(n):
        pts = sample_switch_points(3, max_fe, 1, rng, cdb=cdb)
        interior.extend(pts[:-1].tolist())
    return (np.array(interior) < max_fe / 2).mean()


def test_cdb_one_matches_plain_log_uniform():
    """cdb=1.0 must reproduce the default (no warp) draw bit-for-bit."""
    a = sample_switch_points(8, 5000, 12, np.random.default_rng(0))
    b = sample_switch_points(8, 5000, 12, np.random.default_rng(0), cdb=1.0)
    assert np.array_equal(a, b)


def test_cdb_shifts_mass_earlier_then_later():
    """cdb>1 pushes more switches into the first half; 0<cdb<1 pushes them out."""
    late = _first_half_fraction(0.25)
    base = _first_half_fraction(1.0)
    early = _first_half_fraction(4.0)
    assert early > base > late


def test_cdb_nonpositive_rejected():
    with np.testing.assert_raises(ValueError):
        sample_switch_points(4, 5000, 12, np.random.default_rng(0), cdb=0.0)


def test_theoretical_switch_distribution_matches_the_sampler():
    """plot_switch_points draws the formula, not samples: it must match the sampler."""
    from algorithm_translation.analysis import plot_switch_points as sp
    from algorithm_translation.rl.env import sample_episode_start

    class Flat:
        def __init__(self, dim):
            self.dimension = dim
            self.lower_bounds, self.upper_bounds = np.full(dim, -5.0), np.full(dim, 5.0)

        def __call__(self, x):
            return 0.0

    w_grid = np.linspace(0, 1, 2001)
    d = sp.position_density(w_grid, 14.0)
    assert np.isclose(((d[1:] + d[:-1]) / 2 * np.diff(w_grid)).sum(), 1.0, atol=1e-4)
    for omega, dim in ((1.0, 2), (4.0, 20), (14.0, 5)):
        hi = 1000 * dim
        rng = np.random.default_rng(0)
        t = np.array([sample_episode_start(Flat(dim), hi, 20, rng, omega)[0] for _ in range(4000)])
        lo = sp.t_min(dim, hi, 20)
        assert t.min() >= lo
        w = np.log(t / lo) / np.log(hi / lo)
        # Kolmogorov-Smirnov distance; rounding t down shifts it by under 1/lo in w.
        w = np.sort(w)
        ks = np.abs(sp.position_cdf(w, omega) - np.arange(1, len(w) + 1) / len(w)).max()
        assert ks < 0.03, (omega, dim, ks)
        assert np.isclose(np.median(t), sp.switch_quantile(0.5, omega, lo, hi), rtol=0.06)
