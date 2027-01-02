"""Base sub-optimizer.

Vendored from DynamicAlgorithmSelection2 (das/optimizers/base.py). Every
optimizer extends ``SubOptimizer``, which adds:
  - a record of every evaluated point and value (``x_history`` / ``y_history``)
  - target_fe early stopping (run for exactly one checkpoint interval)
  - set_data / get_data interface for warm-starting between optimizer switches

The ``get_data()`` / ``set_data()`` dicts are exactly the algorithm-specific
state that this project learns to translate between optimizers.
"""

from typing import Any

import numpy as np
from pypop7.optimizers.core import Optimizer as _Pypop7Base
from pypop7.optimizers.core import Terminations


class SubOptimizer(_Pypop7Base):
    """Base class for all portfolio optimizers.

    Warm-starting contract
    ----------------------
    After running, call ``get_data()`` to get the state dict. Before running, call
    ``set_data(**state)`` with such a dict to warm-start. Subclasses override
    ``_load_warm_start`` to validate and keep their own keys; the incumbent
    (``best_x`` / ``best_y``) is handled here. Unknown keys are ignored, so
    different optimizer types can hand off to each other without type checks.
    """

    def __init__(self, problem: dict, options: dict):
        super().__init__(problem, options)
        self.best_so_far_y: float = options.get("best_so_far_y", float("inf"))
        self.best_so_far_x: np.ndarray | None = None
        self.fitness_history: list[tuple[int, float]] = []  # (n_fe, best_y) pairs

        self.target_fe: int = options.get("target_fe", int(1e9))
        self._warm_start: dict[str, Any] = {}
        self._n_generations = 0

        # Every evaluation of this run, in a buffer that doubles when full.
        self._xs = np.empty((64, self.ndim_problem))
        self._ys = np.empty(64)
        self._n_recorded = 0

    # ------------------------------------------------------------------ #
    # evaluation record                                                    #
    # ------------------------------------------------------------------ #

    @property
    def x_history(self) -> np.ndarray:
        """Every point evaluated in this run, (n, D), in evaluation order."""
        return self._xs[: self._n_recorded]

    @property
    def y_history(self) -> np.ndarray:
        """The values of ``x_history``, (n,)."""
        return self._ys[: self._n_recorded]

    def _record(self, x: np.ndarray, y: float) -> None:
        if self._n_recorded == len(self._ys):
            self._xs = np.concatenate([self._xs, np.empty_like(self._xs)])
            self._ys = np.concatenate([self._ys, np.empty_like(self._ys)])
        self._xs[self._n_recorded] = x
        self._ys[self._n_recorded] = y
        self._n_recorded += 1

    # ------------------------------------------------------------------ #
    # pypop7 hooks                                                         #
    # ------------------------------------------------------------------ #

    def _evaluate_fitness(self, x: np.ndarray, args=None) -> float:
        y = self.fitness_function(x) if args is None else self.fitness_function(x, args=args)
        self.n_function_evaluations += 1
        y_val = float(y)
        if y_val < self.best_so_far_y:
            self.best_so_far_x = np.copy(x)
            self.best_so_far_y = y_val
            self.fitness_history.append((self.n_function_evaluations, y_val))
        self._record(x, y_val)
        return y_val

    def _check_terminations(self) -> bool:
        terminated = super()._check_terminations()
        if not terminated and self.n_function_evaluations >= self.target_fe:
            self.termination_signal = Terminations.MAX_FUNCTION_EVALUATIONS
            terminated = True
        return terminated

    def _collect(self, fitness: list) -> dict:
        result = super()._collect(fitness)
        result.update(
            {
                # float64: the AOCC and ERT measure gaps to the optimum that vanish
                # in float32 next to a large objective offset.
                "y_history": self.y_history.astype(np.float64),
                "fitness_history": self.fitness_history,
                "best_so_far_x": self.best_so_far_x,
                "best_so_far_y": self.best_so_far_y,
                "_n_generations": self._n_generations,
            }
        )
        return result

    # ------------------------------------------------------------------ #
    # Warm-start interface                                                 #
    # ------------------------------------------------------------------ #

    def set_data(self, x=None, y=None, best_x=None, best_y=None, **fields):
        """Warm-start from a previous optimizer's state (see the class docstring)."""
        if best_x is not None:
            self.best_so_far_x = np.copy(best_x)
        if best_y is not None:
            self.best_so_far_y = float(best_y)
        self._warm_start = self._load_warm_start(x, y, best_x=best_x, best_y=best_y, **fields)

    def _load_warm_start(self, x, y, *, best_x=None, best_y=None, **fields) -> dict:
        """The warm-start dict this optimizer keeps from a ``set_data`` call."""
        return {"x": x, "y": y}

    def get_data(self) -> dict:
        """Return the current state for the next optimizer."""
        return dict(self._warm_start)

    def _valid(self, value, *shape: int) -> np.ndarray | None:
        """``value`` as a float array when it has ``shape``, else None."""
        if value is None or np.shape(value) != shape:
            return None
        return np.asarray(value, dtype=float)


def sample_switch_point(
    max_fe: int, n_individuals: int, rng: np.random.Generator, fe_min: int, cdb: float = 1.0
) -> int:
    """Sample the FE at which the source hands over, between ``fe_min`` and ``max_fe``.

    Optimization progress is roughly linear in ``log(FE)``, so the point is drawn
    uniformly in log-FE space (equal probability per decade): early switches are more
    likely than late ones. At least ``n_individuals`` evaluations are left for the
    target, enough for one population.

    ``cdb`` reshapes where in log-FE space the point lands, through the warp
    ``w(u) = (cdb**u - 1) / (cdb - 1)`` of a uniform ``u in [0, 1]``:

    * ``cdb == 1.0`` -> ``w(u) = u``: the plain log-uniform distribution above;
    * ``cdb > 1.0``  -> earlier switches;
    * ``0 < cdb < 1`` -> later switches.
    """
    if cdb <= 0.0:
        raise ValueError(f"cdb must be positive, got {cdb}")
    fe_min = max(2, min(int(fe_min), max_fe))
    u = rng.uniform(0.0, 1.0)
    w = u if abs(cdb - 1.0) < 1e-12 else (np.power(cdb, u) - 1.0) / (cdb - 1.0)
    log_lo, log_hi = np.log(fe_min), np.log(max_fe)
    point = np.exp(log_lo + w * (log_hi - log_lo))
    return max(int(np.clip(point, fe_min, max_fe - max(int(n_individuals), 1))), fe_min)
