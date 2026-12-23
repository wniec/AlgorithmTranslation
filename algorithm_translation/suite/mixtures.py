"""Mixtures of BBOB functions (MA-BBOB, Vermetten et al. 2023).

A mixture is IOH's ``ManyAffine`` problem: a weighted combination of a few
BBOB functions (log-scaled and normalized by IOH) sharing one random optimum.
Mixtures add landscapes *between* the functions.

The training and the test set each get their own, in the same proportion
(``--mixture-fraction``), and never mix with each other: ``add_mixtures`` draws the
components from the BBOB functions already in the ids it is given, and every other
function gets weight 0. Standard MA-BBOB mixes all 24 functions, which would leak the
held-out functions of a ``lopo`` split into training.

A mixture id is self-describing, so a problem rebuilds exactly from its id in
any worker: ``mabbob_f04-10-13_s00017_d10`` mixes f4, f10 and f13; the seed
``s`` fixes the weights, the optimum and the sub-function instances.

Cost: ManyAffine evaluates all 24 BBOB functions on every call (zero weights
included), about 35 µs per evaluation at D=10 against about 2.5 µs for one
BBOB function.
"""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

N_BBOB = 24
# Components per mixture (MA-BBOB instances mix 2-5 functions).
K_MIN, K_MAX = 2, 4
# Shared optimum drawn uniformly in [-4, 4]^D, inside BBOB's [-5, 5] domain
# with the same margin BBOB keeps for its own optima.
XOPT_BOUND = 4.0
# Weights are drawn from U(W_MIN, 1) before normalizing, so no component is a
# negligible sliver (that would make the mixture a near-copy of one function).
W_MIN = 0.1
# Sub-function instances are drawn from 1..MAX_INSTANCE.
MAX_INSTANCE = 100

_ID_PATTERN = re.compile(r"^mabbob_f(\d+(?:-\d+)*)_s(\d+)_d(\d+)$")
_BBOB_PATTERN = re.compile(r"^bbob_f(\d+)_i\d+_d(\d+)$")


def mixture_id(functions, seed: int, dim: int) -> str:
    fids = sorted(int(f) for f in functions)
    return f"mabbob_f{'-'.join(f'{f:02d}' for f in fids)}_s{int(seed):05d}_d{int(dim):02d}"


def is_mixture(problem_id: str) -> bool:
    return _ID_PATTERN.match(problem_id) is not None


def parse_mixture_id(problem_id: str) -> tuple[tuple[int, ...], int, int]:
    """``(functions, seed, dim)`` of a mixture id."""
    m = _ID_PATTERN.match(problem_id)
    if m is None:
        raise ValueError(f"not a mixture id: {problem_id!r}")
    fids = tuple(int(f) for f in m.group(1).split("-"))
    if len(set(fids)) != len(fids) or not all(1 <= f <= N_BBOB for f in fids):
        raise ValueError(f"bad function list in mixture id {problem_id!r}")
    return fids, int(m.group(2)), int(m.group(3))


def mixture_spec(problem_id: str) -> dict:
    """Weights, sub-function instances (both length 24, indexed by function
    id - 1) and the shared optimum of a mixture, a pure function of its id."""
    fids, seed, dim = parse_mixture_id(problem_id)
    rng = np.random.default_rng(np.random.SeedSequence([seed, dim, *fids]))
    w = rng.uniform(W_MIN, 1.0, size=len(fids))
    weights = np.zeros(N_BBOB)
    weights[[f - 1 for f in fids]] = w / w.sum()
    instances = np.ones(N_BBOB, dtype=int)
    instances[[f - 1 for f in fids]] = rng.integers(1, MAX_INSTANCE + 1, size=len(fids))
    xopt = rng.uniform(-XOPT_BOUND, XOPT_BOUND, size=dim)
    return {"functions": fids, "weights": weights, "instances": instances, "xopt": xopt}


def mixture_problem(problem_id: str):
    """The IOH ``ManyAffine`` problem for a mixture id."""
    import ioh

    spec = mixture_spec(problem_id)
    return ioh.problem.ManyAffine(
        [float(v) for v in spec["xopt"]],
        [float(v) for v in spec["weights"]],
        [int(v) for v in spec["instances"]],
        len(spec["xopt"]),
    )


def mixture_count(n_bbob: int, fraction: float) -> int:
    """How many mixtures make them ``fraction`` of a set holding ``n_bbob``
    BBOB problems."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"mixture fraction must be in [0, 1), got {fraction}")
    return round(n_bbob * fraction / (1.0 - fraction))


def add_mixtures(
    problem_ids: list[str], fraction: float, seed: int = 0, first: int = 0
) -> list[str]:
    """``problem_ids`` plus mixtures making up ``fraction`` of the result, per
    dimension. Each mixture combines 2-4 distinct BBOB functions drawn from those
    ``problem_ids`` has in that dimension. Deterministic in ``seed``; the mixtures are
    numbered from ``first``, so sets with other numbers share none even when they have
    the same functions."""
    if fraction <= 0.0:
        return list(problem_ids)
    funcs: dict[int, set[int]] = defaultdict(set)
    count: dict[int, int] = defaultdict(int)
    for pid in problem_ids:
        m = _BBOB_PATTERN.match(pid)
        if m is None:
            continue  # already a mixture
        funcs[int(m.group(2))].add(int(m.group(1)))
        count[int(m.group(2))] += 1
    rng = np.random.default_rng(seed)
    out = list(problem_ids)
    for dim in sorted(funcs):
        pool = sorted(funcs[dim])
        if len(pool) < K_MIN:
            raise ValueError(
                f"mixtures need at least {K_MIN} functions; D={dim} has {pool}"
            )
        for i in range(mixture_count(count[dim], fraction)):
            k = int(rng.integers(K_MIN, min(K_MAX, len(pool)) + 1))
            chosen = rng.choice(pool, size=k, replace=False)
            out.append(mixture_id(chosen, first + i, dim))
    return out
