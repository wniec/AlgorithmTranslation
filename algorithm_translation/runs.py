"""Building and running portfolio optimizers on a problem.

Shared by the training env (``rl``), the reward scorer and both evaluators, so
an optimizer segment is constructed the same way everywhere.
"""

from __future__ import annotations

import numpy as np
import torch

from algorithm_translation.optimizers.portfolio import PORTFOLIO
from algorithm_translation.state.canonical import (
    CanonicalState,
    native_pool,
    new_pool_points,
    resample_population,
    warm_start_optimizer,
)


def problem_cfg(problem) -> dict:
    """The problem dict every portfolio optimizer takes."""
    return {
        "fitness_function": problem,
        "ndim_problem": problem.dimension,
        "lower_boundary": problem.lower_bounds,
        "upper_boundary": problem.upper_bounds,
    }


def make_optimizer(
    algo: str,
    cfg: dict,
    *,
    max_fe: int,
    target_fe: int,
    seed: int,
    n_individuals: int | None = None,
    best_y: float = float("inf"),
    n_fe_start: int = 0,
):
    """An optimizer that runs from ``n_fe_start`` until ``target_fe`` FEs
    (within a total budget of ``max_fe``), knowing ``best_y`` as the incumbent.
    ``n_individuals=None`` keeps the algorithm's own default population."""
    options = {
        "max_function_evaluations": int(max_fe),
        "target_fe": int(target_fe),
        "best_so_far_y": float(best_y),
        "seed_rng": int(seed),
        "verbose": False,
    }
    if n_individuals is not None:
        options["n_individuals"] = n_individuals
    opt = PORTFOLIO[algo](cfg, options)
    opt.n_function_evaluations = int(n_fe_start)
    return opt


def run_segment(
    algo: str,
    cfg: dict,
    *,
    max_fe: int,
    target_fe: int,
    seed: int,
    n_individuals: int | None = None,
    n_fe_start: int = 0,
    best_y: float = float("inf"),
    payload: dict | None = None,
):
    """Run one segment warm-started from ``payload`` (a native state dict), or
    cold-started when it is None. Returns ``(optimizer, result)``."""
    opt = make_optimizer(
        algo,
        cfg,
        max_fe=max_fe,
        target_fe=target_fe,
        seed=seed,
        n_individuals=n_individuals,
        best_y=best_y,
        n_fe_start=n_fe_start,
    )
    if payload is None:
        opt.set_data()  # cold start
    else:
        warm_start_optimizer(opt, payload)
    return opt, opt.optimize()


# (algo, dim, max_fe) -> the algorithm's own default population size.
_DEFAULT_POPULATION: dict[tuple[str, int, int], int] = {}


def default_population(algo: str, cfg: dict, max_fe: int) -> int:
    """The population ``algo`` builds for itself on this problem when given no
    size (BOBYQA: 2D + 1; MadDE: its initial 2·D², capped by the budget)."""
    key = (algo, int(cfg["ndim_problem"]), int(max_fe))
    if key not in _DEFAULT_POPULATION:
        opt = make_optimizer(algo, cfg, max_fe=max_fe, target_fe=max_fe, seed=0)
        _DEFAULT_POPULATION[key] = int(opt.n_individuals)
    return _DEFAULT_POPULATION[key]


def handoff_size(
    target_algo: str, cfg: dict, max_fe: int, n_individuals: int | None, native: dict
) -> int | None:
    """How many points a hand-off to ``target_algo`` carries.

    An explicit population size is used as is: the population is resized to
    exactly that, filling up from the source's best evaluated points (its
    hand-off pool) and synthesizing the rest if those run out. Without one
    (``None``), the target gets its own default population: the best that many
    of the source's population and pool together, and never synthesized
    points, which would carry values nobody evaluated (BOBYQA would interpolate
    them). ``None`` when the source has no population to hand over."""
    if n_individuals is not None:
        return n_individuals
    x = native.get("x")
    if x is None:
        return None
    n_pool = len(new_pool_points(x, native_pool(native))[1])
    return min(len(x) + n_pool, default_population(target_algo, cfg, max_fe))


def handoff_pool_size(target_algo: str, cfg: dict, max_fe: int, n_individuals: int | None) -> int:
    """How many of its best evaluated points a source keeps for a hand-off to
    ``target_algo`` (``augment_native(pool_size=...)``): the target's
    population, explicit or default."""
    if n_individuals is not None:
        return int(n_individuals)
    return default_population(target_algo, cfg, max_fe)


def shared_handoff(
    native: dict,
    n_target: int | None = None,
    target_algo: str | None = None,
    rng: np.random.Generator | None = None,
) -> dict:
    """The hand-off of the population alone: only the shared population (positions,
    values, best), dropping every algorithm-specific field. With ``n_target``
    (and the ``target_algo`` it is for), the population is resized like a
    translated hand-off (``resample_population``), filling a larger
    population from the source's hand-off pool."""
    x, y = native["x"], native["y"]
    if n_target is not None and n_target != len(x):
        shared = CanonicalState(
            target_algo,
            torch.as_tensor(np.asarray(x, dtype=float)),
            torch.as_tensor(np.asarray(y, dtype=float)),
            torch.as_tensor(np.asarray(native["best_x"], dtype=float)),
            torch.as_tensor(float(native["best_y"])),
            {},
        )
        shared = resample_population(
            shared, n_target, rng or np.random.default_rng(0), native_pool(native)
        )
        x, y = shared.positions.numpy(), shared.values.numpy()
    return {
        "x": x,
        "y": y,
        "best_x": native["best_x"],
        "best_y": native["best_y"],
    }
