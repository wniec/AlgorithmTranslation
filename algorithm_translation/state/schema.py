"""Declarative description of each optimizer's internal state.

Every optimizer's warm-start dict (``get_data()`` + a few attributes such as
``sigma``) splits into two parts:

* **shared** fields, common to all population-based optimizers and carried
  verbatim across a switch (these are "the circumstances"): the population
  ``positions`` / ``values`` and the best solution found so far. They are *not*
  translated.
* **specific** fields, the algorithm's own machinery that the neural translator
  learns to map between algorithms — PSO velocities and personal bests, CMA-ES
  covariance / step-size / evolution paths.

A ``StateSpec`` declares the specific fields of one optimizer: their canonical
name, tensor *structure* (how they scale with population size ``N`` and problem
dimension ``D``), and the native warm-start key they map to. Adding a
new optimizer to the translation study is just adding one ``StateSpec``, plus a
computed prior (``models/prior``) when it has fields other than per-particle ones and
point sets.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np

from algorithm_translation.optimizers.DE import ARATE


class Struct(Enum):
    """How a field's shape relates to population size N and dimension D."""

    PER_PARTICLE_PER_DIM = "ppd"  # (N, D) e.g. velocities, personal-best positions
    PER_PARTICLE = "pp"  # (N,)   e.g. the population's objective values
    PER_DIM = "pd"  # (D,)   e.g. distribution mean, evolution paths
    MATRIX = "mat"  # (D, D) e.g. covariance matrix
    SCALAR = "scalar"  # ()     e.g. AMaLGaM's distribution multiplier
    POINT_SET = "set"  # (M, D) a variable-size set of points, M independent of N
    #                          (e.g. a DE external archive). M is fixed per (D, N)
    #                          group (capacity = round(ARATE * N)).


class Role(Enum):
    """What a specific field means, independently of the optimizer it belongs to.

    Priors read fields by role rather than by optimizer, so any source and target
    that both declare a search covariance share it, and a target with a diagonal
    distribution takes its diagonal (``models/prior/source.py``).
    """

    MEAN = "mean"  # (D,) centre of the search distribution
    COVARIANCE = "covariance"  # (D, D) search covariance, in squared position units
    COV_SCALE = "cov_scale"  # () multiplier: the distribution is N(mean, scale * cov)
    STD = "std"  # (D,) per-coordinate std of a diagonal search distribution


class Unit(Enum):
    """How a field is normalized into the model's frame (``models/norm.py``)."""

    POSITION = "position"  # centred on the population and scaled by its spread
    DISPLACEMENT = "displacement"  # scaled only (a matrix by scale^2)
    LOG = "log"  # a positive dimensionless scalar, encoded as its plain log


@dataclass(frozen=True)
class Field:
    name: str  # canonical field name
    struct: Struct
    native_key: str  # key in the optimizer's warm-start / attribute dict
    role: Role | None = None
    unit: Unit = Unit.DISPLACEMENT


# native dict -> native dict, the same keys with values in canonical form.
NativeHook = Callable[[dict], dict]


@dataclass(frozen=True)
class StateSpec:
    algo: str  # optimizer registry name (matches algorithm_translation.optimizers.PORTFOLIO)
    specific: tuple[Field, ...]
    # Optional conversions around the generic field mapping of ``state/canonical.py``:
    # ``to_canonical`` rewrites the source's native dict before its fields are read,
    # ``from_canonical`` rewrites the native dict built from a canonical state.
    to_canonical: NativeHook | None = None
    from_canonical: NativeHook | None = None

    def with_role(self, role: Role) -> Field | None:
        """The specific field declared with ``role``, or None."""
        for f in self.specific:
            if f.role is role:
                return f
        return None


# --------------------------------------------------------------------------- #
# Per-optimizer conversions                                                    #
# --------------------------------------------------------------------------- #


def _cmaes_to_canonical(native: dict) -> dict:
    """Fold the step size into the covariance: ``cm`` carries ``Sigma = sigma^2 C``."""
    if native.get("cm") is None:
        return native  # reported as a missing field by the generic conversion
    if native.get("sigma") is None:
        raise ValueError("CMAES: missing native field 'sigma'")
    return {**native, "cm": np.asarray(native["cm"], float) * float(native["sigma"]) ** 2}


def _cmaes_from_canonical(native: dict) -> dict:
    """Split the search covariance ``Sigma`` (carried as ``cm``) back into the standard
    ``(sigma, C)`` pair with ``det(C) = 1``: ``sigma = det(Sigma)^(1/2D)``."""
    cov = np.asarray(native["cm"], float)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (cov + cov.T))
    eigvals = np.maximum(eigvals, 1e-20)
    sigma = float(np.clip(np.exp(0.5 * np.mean(np.log(eigvals))), 1e-8, 1e8))
    return {**native, "cm": (eigvecs * (eigvals / sigma**2)) @ eigvecs.T, "sigma": sigma}


def _madde_to_canonical(native: dict) -> dict:
    """Resize the archive to its capacity ``round(ARATE * N)``, so the point set has a
    constant size within each (algo, D, N) batch group: truncate if too many; if too
    few, cycle the existing points (or the population, when the archive is empty).
    Deterministic, so the canonical state is reproducible."""
    if native.get("archive") is None or native.get("x") is None:
        return native
    x = np.asarray(native["x"], float)
    archive = np.asarray(native["archive"], float).reshape(-1, x.shape[-1])
    capacity = max(1, int(round(ARATE * len(x))))
    source = archive if len(archive) else x
    return {**native, "archive": source[np.arange(capacity) % len(source)]}


# --------------------------------------------------------------------------- #
# Per-optimizer specifications                                                 #
# --------------------------------------------------------------------------- #

# Only the *geometric* PSO machinery is translated: the velocities (the
# momentum term, PSO's analogue of CMA-ES's search distribution) and the
# personal-best positions (the swarm's memory). The personal-best *values*
# (p_y) are objective-valued, so set_data fills them from defaults rather than
# the translator decoding raw fitness values.
SPSO_SPEC = StateSpec(
    algo="SPSO",
    specific=(
        Field("velocity", Struct.PER_PARTICLE_PER_DIM, "v"),
        Field("pbest_x", Struct.PER_PARTICLE_PER_DIM, "p_x", unit=Unit.POSITION),
    ),
)

# CMA-ES's step-size ``sigma`` and shape matrix ``C`` are redundant up to a
# scalar — only the full search covariance ``Sigma = sigma**2 * C`` is
# observable in the sampled population. We translate that single object
# (``sigma_cov``); ``from_canonical`` splits it back into the standard CMA-ES
# pair (det(C)=1, sigma = det(Sigma)**(1/2D)). This avoids the ill-posed,
# numerically explosive separate normalization of an entangled (C, sigma).
CMAES_SPEC = StateSpec(
    algo="CMAES",
    specific=(
        Field("mean", Struct.PER_DIM, "mean", role=Role.MEAN, unit=Unit.POSITION),
        Field("sigma_cov", Struct.MATRIX, "cm", role=Role.COVARIANCE),
        Field("p_c", Struct.PER_DIM, "p_c"),
        Field("p_s", Struct.PER_DIM, "p_s"),
    ),
    to_canonical=_cmaes_to_canonical,
    from_canonical=_cmaes_from_canonical,
)


# MadDE's translated state is its external archive — a variable-size *set* of
# inferior solutions used in mutation (the structurally novel field vs. PSO
# velocities / CMA-ES covariance). The SHADE F/Cr memory and mutation-strategy
# probabilities are internal adaptation that re-initializes on a switch, so they
# are not translated; the population is the shared field.
MADDE_SPEC = StateSpec(
    algo="MADDE",
    specific=(Field("archive", Struct.POINT_SET, "archive", unit=Unit.POSITION),),
    to_canonical=_madde_to_canonical,
)


# The EDAs translate their search distribution. UMDA (smoothed UMDA_c) keeps a
# diagonal Gaussian, ``mean`` and per-coordinate ``std``. AMaLGaM keeps a full
# Gaussian whose ``cov`` has memory across generations, the anticipated mean
# shift ``ams_shift`` (its momentum, like CMA-ES's p_c or PSO's velocities) and
# the dimensionless distribution multiplier ``c_mult``. Into either, the
# distribution is estimated from the handed-over points and the decoder predicts
# a residual around it (``algorithm_translation/models/prior/eda.py``).
UMDA_SPEC = StateSpec(
    algo="UMDA",
    specific=(
        Field("mean", Struct.PER_DIM, "mean", role=Role.MEAN, unit=Unit.POSITION),
        Field("std", Struct.PER_DIM, "std", role=Role.STD),
    ),
)

AMALGAM_SPEC = StateSpec(
    algo="AMALGAM",
    specific=(
        Field("mean", Struct.PER_DIM, "mean", role=Role.MEAN, unit=Unit.POSITION),
        Field("cov", Struct.MATRIX, "cov", role=Role.COVARIANCE),
        Field("ams_shift", Struct.PER_DIM, "ams_shift"),
        Field("c_mult", Struct.SCALAR, "c_mult", role=Role.COV_SCALE, unit=Unit.LOG),
    ),
)


_SPECS: dict[str, StateSpec] = {
    "SPSO": SPSO_SPEC,
    "CMAES": CMAES_SPEC,
    "MADDE": MADDE_SPEC,
    "UMDA": UMDA_SPEC,
    "AMALGAM": AMALGAM_SPEC,
}


def has_spec(algo: str) -> bool:
    """Whether ``algo`` has a ``StateSpec`` (i.e. can take part in translation)."""
    return algo in _SPECS


def has_covariance(algo: str) -> bool:
    """Whether ``algo`` keeps a full search covariance (a ``Role.COVARIANCE`` field)."""
    return has_spec(algo) and get_spec(algo).with_role(Role.COVARIANCE) is not None


def has_diagonal_std(algo: str) -> bool:
    """Whether ``algo``'s search distribution is diagonal, kept as a per-coordinate
    std (a ``Role.STD`` field)."""
    return has_spec(algo) and get_spec(algo).with_role(Role.STD) is not None


def get_spec(algo: str) -> StateSpec:
    if algo not in _SPECS:
        raise KeyError(
            f"No StateSpec for optimizer {algo!r}. "
            f"Known: {sorted(set(_SPECS))}. Add one in algorithm_translation/state/schema.py."
        )
    return _SPECS[algo]
