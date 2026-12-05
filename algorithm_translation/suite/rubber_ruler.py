"""Training-only "rubber ruler" augmentation of BBOB problems.

A rubber-ruler problem is a base BBOB (or MA-BBOB mixture) problem whose
*objective values* are passed through a random, strictly increasing warp
``psi`` -- the Rubber Ruler transform of Tanaka et al. (arXiv:2611.20440), their
Eq. 9. The warp preserves the ordering of points (so the optimum location, and
the search trajectory of comparison-based optimizers, are unchanged) but bends
the value scale the policy and critic see. It therefore augments the training
set along a *value-space* axis: it regularizes the value-based observations
(``env._observation``: ``tanh(best/range)``, the ``scale_feature`` log-gap) and
the AOCC/value reward against the exact objective scale of BBOB -- the shortcut
that feature-based models latch onto -- without changing the landscape.

Construction of ``psi`` (D_spline, Eq. 9), per warp seed:

* ``K ~ Uniform{4,...,7}``;
* ``c_0,...,c_K`` i.i.d. ``N(0, sigma^2)`` with ``sigma = 1``;
* ``s`` = the not-a-knot cubic spline through ``(k/K, c_k)``;
* ``psi(t) = int_0^t exp(s(u)) du / int_0^1 exp(s(u)) du``.

``psi`` is strictly increasing with ``psi(0)=0``, ``psi(1)=1``, and is extended
by the identity outside ``[0, 1]``.

Objective values are min-max normalized before the warp. ``f_min`` is the known
optimum; ``f_max`` is the maximum over a seeded uniform sample of the base
problem (deterministic in the id, so every worker and every counterfactual run
on the same id sees the same warp). Unlike the paper, the warped value is
rescaled back onto ``[f_min, f_max]``: because ``psi`` fixes the endpoints this
leaves the optimum value and the overall scale unchanged and bends only the
interior, and values above ``f_max`` (outside the sample) pass through the
identity untouched.

A rubber-ruler id wraps any base id and is self-describing, so a problem
rebuilds exactly from its id in any worker: ``rr00042__bbob_f03_i01_d10`` is
base ``bbob_f03_i01_d10`` warped by seed 42. The base may itself be a mixture.

Cost: the warp is one ``numpy`` interpolation per objective call on top of the
base evaluation; the ``f_max`` sample and the ``psi`` grid are built once per id
(cached). It runs on a plain BBOB function (~2.5 us), so unlike MA-BBOB it adds
generalization pressure without the per-evaluation tax.
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline

from algorithm_translation.suite.mixtures import is_mixture, mixture_count

# psi family (Eq. 9).
RR_K_MIN, RR_K_MAX = 4, 7
RR_SIGMA = 1.0
# Grid the integrated warp is tabulated on (then linearly interpolated).
RR_GRID = 2049
# Uniform samples used to anchor f_max per problem.
RR_FMAX_SAMPLE = 1000

_ID_PATTERN = re.compile(r"^rr(\d+)__(.+)$")

# f_min / f_max per rubber-ruler id: a pure function of the id, cached so the
# anchoring sample is drawn once per id per process.
_RANGE_CACHE: dict[str, tuple[float, float]] = {}


def rubber_id(base_id: str, seed: int) -> str:
    if is_rubber(base_id):
        raise ValueError(f"base {base_id!r} is already a rubber-ruler id")
    return f"rr{int(seed):05d}__{base_id}"


def is_rubber(problem_id: str) -> bool:
    return _ID_PATTERN.match(problem_id) is not None


def parse_rubber_id(problem_id: str) -> tuple[str, int]:
    """``(base_id, seed)`` of a rubber-ruler id."""
    m = _ID_PATTERN.match(problem_id)
    if m is None:
        raise ValueError(f"not a rubber-ruler id: {problem_id!r}")
    return m.group(2), int(m.group(1))


@lru_cache(maxsize=8192)
def psi_grid(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``(t, psi(t))`` on ``RR_GRID`` points for a warp seed (Eq. 9). ``psi`` is
    strictly increasing with ``psi(0)=0`` and ``psi(1)=1``; a pure function of
    the seed, so it is identical in every worker."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xB0B]))
    k = int(rng.integers(RR_K_MIN, RR_K_MAX + 1))
    coeffs = rng.normal(0.0, RR_SIGMA, size=k + 1)
    knots = np.arange(k + 1) / k
    spline = CubicSpline(knots, coeffs, bc_type="not-a-knot")
    t = np.linspace(0.0, 1.0, RR_GRID)
    dens = np.exp(spline(t))  # exp(s(u)) > 0 -> psi strictly increasing
    step = t[1] - t[0]
    cdf = np.concatenate(([0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * step)))
    cdf /= cdf[-1]  # normalize so psi(1) = 1
    return t, cdf


def _range_for(problem_id: str, build_base) -> tuple[float, float]:
    """``(f_min, f_max)`` for a rubber-ruler id. ``f_min`` is the base optimum;
    ``f_max`` is the max over a seeded uniform sample of a *throwaway* base
    problem (never the live one, whose evaluation budget the episode owns)."""
    if problem_id not in _RANGE_CACHE:
        base_id, seed = parse_rubber_id(problem_id)
        probe = build_base(base_id)  # throwaway: its evaluations are discarded
        dim = probe.dimension
        f_min = float(probe.optimum)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), dim, 0xF3A]))
        lb, ub = probe.lower_bounds, probe.upper_bounds
        xs = rng.uniform(lb, ub, size=(RR_FMAX_SAMPLE, dim))
        f_max = float(np.max([probe(x) for x in xs]))
        if not np.isfinite(f_max) or f_max <= f_min:
            f_max = f_min + 1.0
        _RANGE_CACHE[problem_id] = (f_min, f_max)
    return _RANGE_CACHE[problem_id]


class RubberRulerProblem:
    """A base problem with its objective values warped by ``psi``. Presents the
    same interface the optimizers and env expect (dimension, bounds, optimum,
    call)."""

    __slots__ = ("_p", "_f_min", "_span", "_t", "_psi")

    def __init__(self, base, f_min: float, f_max: float, t: np.ndarray, psi: np.ndarray):
        self._p = base
        self._f_min = float(f_min)
        self._span = float(f_max) - float(f_min)
        self._t = t
        self._psi = psi

    @property
    def dimension(self) -> int:
        return self._p.dimension

    @property
    def lower_bounds(self) -> np.ndarray:
        return self._p.lower_bounds

    @property
    def upper_bounds(self) -> np.ndarray:
        return self._p.upper_bounds

    @property
    def optimum(self) -> float:
        # psi fixes the endpoints, so the optimum value is unchanged.
        return self._f_min

    def __call__(self, x) -> float:
        y = float(self._p(x))
        t = (y - self._f_min) / self._span
        if t <= 0.0 or t >= 1.0:
            return y  # identity outside [0, 1]: optimum and far tail untouched
        psi = float(np.interp(t, self._t, self._psi))
        return self._f_min + self._span * psi

    @classmethod
    def build(cls, problem_id: str, base, build_base) -> "RubberRulerProblem":
        """Wrap ``base`` (the live problem for ``problem_id``). ``build_base``
        builds a throwaway base from a base id, for the ``f_max`` sample."""
        _, seed = parse_rubber_id(problem_id)
        f_min, f_max = _range_for(problem_id, build_base)
        t, psi = psi_grid(seed)
        return cls(base, f_min, f_max, t, psi)


def add_rubber_ruler(train_ids: list[str], fraction: float, seed: int = 0) -> list[str]:
    """``train_ids`` plus rubber-ruler copies making up ``fraction`` of the
    result, per dimension. Each copy wraps a BBOB training problem (never a
    mixture or an existing copy) in a fresh random warp. Deterministic in
    ``seed``."""
    if fraction <= 0.0:
        return list(train_ids)
    pools: dict[int, list[str]] = defaultdict(list)
    for pid in train_ids:
        if is_mixture(pid) or is_rubber(pid):
            continue  # warp only pure BBOB problems
        pools[int(pid.rsplit("_d", 1)[1])].append(pid)
    rng = np.random.default_rng(seed)
    out = list(train_ids)
    for dim in sorted(pools):
        pool = pools[dim]
        for _ in range(mixture_count(len(pool), fraction)):
            base_id = str(rng.choice(pool))
            out.append(rubber_id(base_id, int(rng.integers(0, 2**31 - 1))))
    return out
