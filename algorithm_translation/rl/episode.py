"""The part of an episode before the hand-off, shared by the training env and the
held-out evaluation: draw a switch point, probe the problem, run the source up to
the switch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from algorithm_translation.optimizers.base import SubOptimizer, sample_switch_point
from algorithm_translation.rl.scoring import SwitchPoint
from algorithm_translation.runs import (
    handoff_pool_size,
    handoff_size,
    make_optimizer,
    problem_cfg,
)
from algorithm_translation.state.canonical import augment_native, has_full_state


def sample_episode_start(problem, max_fe: int, pop: int, rng, switch_cdb: float = 1.0):
    """Draw an episode's switch point and run its agent-independent probe.

    ``pop`` is a population-size floor for the room around the switch point (enough
    for whichever algorithm runs next). Returns ``(switch_fe, x_probe, y_probe)``;
    the probe is already evaluated and costs ``len(y_probe)`` FEs.
    """
    dim = problem.dimension
    n_probe = min(2 * dim + 8, max(max_fe // 4, dim + 1))
    # Leave room after the probe for the source to complete a couple of
    # generations, else it would reach the switch with an empty state.
    fe_min = min(n_probe + 2 * pop, max(max_fe - pop, n_probe + pop))
    switch_fe = sample_switch_point(max_fe, pop, rng, fe_min, switch_cdb)
    x_probe = rng.uniform(problem.lower_bounds, problem.upper_bounds, size=(n_probe, dim))
    y_probe = np.array([problem(x) for x in x_probe], dtype=float)
    return switch_fe, x_probe, y_probe


@dataclass(frozen=True)
class WarmUp:
    """An episode stopped at its switch."""

    switch: SwitchPoint
    source: SubOptimizer  # the source optimizer after its run up to the switch
    x_probe: np.ndarray
    y_probe: np.ndarray
    seed: int  # of the source's run


def start_source(algo, cfg, x_probe, y_probe, *, max_fe, target_fe, seed, n_individuals):
    """The source optimizer, cold but knowing the probe's best point."""
    i_best = int(np.argmin(y_probe))
    best_y = float(y_probe[i_best])
    opt = make_optimizer(
        algo,
        cfg,
        max_fe=max_fe,
        target_fe=target_fe,
        seed=seed,
        n_individuals=n_individuals,
        best_y=best_y,
        n_fe_start=len(y_probe),
    )
    opt.set_data(best_x=x_probe[i_best], best_y=best_y)
    return opt


def warm_up(
    problem,
    source_algo: str,
    target_algo: str,
    *,
    fe_multiplier: int,
    n_source: int | None,
    n_target: int | None,
    switch_cdb: float,
    episode_seed: int,
    warmup_seed: int,
) -> WarmUp | None:
    """Run ``source_algo`` on ``problem`` to a switch point drawn with
    ``episode_seed``. None when the source has no full state there."""
    cfg = problem_cfg(problem)
    max_fe = fe_multiplier * problem.dimension
    switch_fe, x_probe, y_probe = sample_episode_start(
        problem,
        max_fe,
        max(n_source or 20, n_target or 20),
        np.random.default_rng(episode_seed),
        switch_cdb,
    )
    source = start_source(
        source_algo,
        cfg,
        x_probe,
        y_probe,
        max_fe=max_fe,
        target_fe=switch_fe,
        seed=warmup_seed,
        n_individuals=n_source,
    )
    source.optimize()
    pool_size = handoff_pool_size(target_algo, cfg, max_fe, n_target)
    native = augment_native(source, problem.dimension, pool_size)
    if not has_full_state(source_algo, native):
        return None
    switch = SwitchPoint(
        cfg=cfg,
        max_fe=max_fe,
        n_fe=source.n_function_evaluations,
        best_y=float(source.best_so_far_y),
        optimum=float(problem.optimum),
        source_algo=source_algo,
        target_algo=target_algo,
        source_native=native,
        n_source=n_source,
        n_target=n_target,
        n_handoff=handoff_size(target_algo, cfg, max_fe, n_target, native),
    )
    return WarmUp(switch, source, x_probe, y_probe, warmup_seed)
