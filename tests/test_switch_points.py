"""Log-uniform switch-point sampling: within bounds, early-biased, tunable."""

import numpy as np
import pytest

from algorithm_translation.optimizers.base import sample_switch_point

MAX_FE = 10_000


def _draws(cdb=1.0, n=1000, pop=12, fe_min=100):
    rng = np.random.default_rng(3)
    return np.array([sample_switch_point(MAX_FE, pop, rng, fe_min, cdb) for _ in range(n)])


def test_leaves_room_for_a_population_on_both_sides():
    points = _draws(pop=500)
    assert points.min() >= 100 and points.max() <= MAX_FE - 500


def test_log_uniform_is_early_biased():
    assert (_draws() < MAX_FE / 2).mean() > 0.6
    assert (_draws() < 1000).mean() == pytest.approx(0.5, abs=0.06)  # the log midpoint


def test_cdb_shifts_mass_earlier_then_later():
    """cdb>1 pushes more switches into the first half; 0<cdb<1 pushes them out."""
    late, base, early = ((_draws(cdb) < MAX_FE / 2).mean() for cdb in (0.25, 1.0, 4.0))
    assert early > base > late


def test_cdb_nonpositive_rejected():
    with pytest.raises(ValueError):
        _draws(cdb=0.0, n=1)


def test_theoretical_switch_distribution_matches_the_sampler():
    """plot_switch_points draws the formula, not samples: it must match the sampler."""
    from algorithm_translation.analysis import plot_switch_points as sp
    from algorithm_translation.rl.episode import sample_episode_start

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


def test_plots_the_switch_points_of_evaluated_episodes(tmp_path):
    """The figure shows the episodes' own switch points, with the theory of the omega
    their checkpoint was trained with."""
    import pandas as pd
    import torch

    from algorithm_translation.analysis import plot_switch_points as sp
    from algorithm_translation.checkpoint import make_checkpoint
    from algorithm_translation.rl.episode import EpisodeConfig
    from algorithm_translation.rl.policy import TranslationPolicy

    model = str(tmp_path / "m.pt")
    policy = TranslationPolicy("SPSO", "CMAES", hidden=16, n_layers=1)
    split = {"train_ids": [], "test_ids": []}
    torch.save(
        make_checkpoint(policy, split, EpisodeConfig(fe_multiplier=200, switch_cdb=4.0)), model
    )
    frac = np.random.default_rng(0).uniform(0.2, 0.9, 40)  # above t_min / T
    csv = tmp_path / "e.csv"
    pd.DataFrame({"model": model, "dim": [2] * 20 + [5] * 20, "switch_frac": frac}).to_csv(csv)

    df = sp.load([str(csv)])
    assert set(df["omega"]) == {4.0} and set(df["fe_multiplier"]) == {200}
    fig = sp.plot(df, bins=10)
    measured = [t for t in fig.data if "episodes" in t.name]
    assert len(measured) == 2 and all("ω = 4" in t.name for t in measured)
    # Density per decade: integrates to the share of episodes, here all of them.
    for t in measured:
        edges_per_bin = np.diff(np.log10(t.x)).mean()
        assert np.isclose((np.asarray(t.y) * edges_per_bin).sum(), 1.0, rtol=0.15)
    sp.main([str(csv), "--out", str(tmp_path / "sp.html")])
    assert (tmp_path / "sp.html").exists()
