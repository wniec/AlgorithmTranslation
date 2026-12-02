"""L-BFGS: limited-memory quasi-Newton with finite-difference gradients.

A compact, derivative-free L-BFGS (Liu & Nocedal, 1989), in the same spirit as
the from-scratch BOBYQA here: the black-box objective has no gradient, so it is
estimated by forward differences (``D`` evaluations), which count against the
budget like any other evaluation.

Each iteration, from the current point ``x`` with gradient ``g``:

1. the search direction ``d = -H g`` comes from the two-loop recursion over the
   last ``memory`` pairs ``(s, y) = (x_new - x, g_new - g)`` with the initial
   inverse Hessian ``gamma * I``;
2. ``d`` is capped at length ``radius`` (a black box has no global scale, so a
   step-length cap plays the part of a trust region);
3. a backtracking Armijo line search tries ``x + alpha d``, ``alpha = 1, 1/2, ...``;
4. on acceptance the gradient is re-estimated at the new point and the pair is
   stored if it has positive curvature (``s.y > 0``); the cap doubles after a
   full capped step and shrinks to the step taken after a backtracked one. On
   failure the memory is dropped, and a gradient that was not measured at ``x``
   (a translated one) is re-estimated; a measured one cuts the cap to a tenth of
   the step tried and is re-measured with the correspondingly smaller difference
   step. There are no restarts: at a local minimum it stays put.

Warm-start state
----------------
Shared:   ``x`` / ``y`` — the last ``n_individuals`` evaluated points.
Specific: ``grad`` ``(D,)`` at the best point, ``hessian`` ``(D, D)`` — the
          Hessian approximation the memory represents, ``B = H^-1`` — and
          ``radius``, the step cap.

These are the fields of BOBYQA's quadratic model, so the two translate the same
way and share the computed prior (``models/prior/bobyqa.py``). A handed-over
``hessian`` is loaded into the memory exactly: its eigen-directions become the
pairs ``(v, |lambda| v)`` (absolute values, so a saddle still gives a descent
direction), and the directions it leaves undetermined get ``gamma``. Without a
``grad`` the gradient is estimated at the best handed-over point; without a
``hessian`` the memory starts empty and the first step is steepest descent of
length ``radius``.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from algorithm_translation.optimizers.base import SubOptimizer

MEMORY = 10
ARMIJO_C1 = 1e-4
MAX_BACKTRACKS = 10
# Step cap after a failed line search, relative to the direction's length.
FAIL_SHRINK = 0.1
# Forward-difference step, relative to the last step length (or the cap before
# the first step), with an absolute floor.
FD_REL_STEP = 1e-3
# Eigenvalues of a handed-over Hessian below this fraction of the largest are
# treated as undetermined (left to gamma) rather than as near-flat curvature.
EIG_REL_FLOOR = 1e-3
# Eigenvalues of the inverse Hessian are clamped to this fraction of the largest
# before inverting it for the warm-start ``hessian``.
HESS_EIG_FLOOR = 1e-12


def _safe_gamma(gamma: float, fallback: float = 1.0) -> float:
    """``gamma`` when it is a usable initial inverse-Hessian scale (finite and
    positive), else ``fallback``. A zero gamma would make ``H`` singular."""
    return gamma if np.isfinite(gamma) and gamma > 0.0 else fallback


class LBFGS(SubOptimizer):
    def __init__(self, problem: dict, options: dict):
        super().__init__(problem, options)
        n = self.ndim_problem
        if self.n_individuals is None:
            self.n_individuals = 2 * n + 1
        self.n_individuals = max(int(self.n_individuals), 2)
        self.memory: int = int(options.get("memory", MEMORY))

        span = float(np.mean(self.upper_boundary - self.lower_boundary))
        self.rho_beg: float = options.get("rho_beg", 0.2 * span)
        self.rho_end: float = options.get("rho_end", 1e-8 * span)
        self._max_radius = float(np.max(self.upper_boundary - self.lower_boundary))
        self.radius: float = self.rho_beg
        self._last_step: float | None = None  # length of the last accepted step

        self._x: np.ndarray | None = None  # current iterate
        self._f: float = np.inf
        self._g = np.zeros(n)
        self._g_fresh = False  # whether _g was measured at _x
        self._S: deque = deque(maxlen=self.memory)
        self._Y: deque = deque(maxlen=self.memory)
        self._gamma: float = 1.0
        self._window_x: deque = deque(maxlen=self.n_individuals)
        self._window_y: deque = deque(maxlen=self.n_individuals)
        self._n_generations = 0

    # ------------------------------------------------------------------ #
    # evaluations                                                        #
    # ------------------------------------------------------------------ #

    def _eval(self, x: np.ndarray) -> float | None:
        """Evaluate ``x`` and record it in the window; None when out of budget."""
        if self._check_terminations():
            return None
        y = self._evaluate_fitness(x)
        self._window_x.append(np.copy(x))
        self._window_y.append(y)
        return y

    def _fd_gradient(self) -> bool:
        """Forward-difference gradient at ``_x``. Coordinates the budget did not
        reach keep their previous estimate. Returns whether it completed."""
        n = self.ndim_problem
        ub = self.upper_boundary
        scale = self.radius if self._last_step is None else min(self.radius, self._last_step)
        h = max(FD_REL_STEP * scale, 1e-8)
        for i in range(n):
            xp = self._x.copy()
            xp[i] += h
            if xp[i] > ub[i]:  # step backwards at the upper bound
                xp[i] = self._x[i] - h
            fp = self._eval(xp)
            if fp is None:
                return False
            gi = (fp - self._f) / (xp[i] - self._x[i])
            # A non-finite difference (an infinite fitness, overflow) keeps the
            # previous estimate for that coordinate rather than poisoning g.
            if np.isfinite(gi):
                self._g[i] = gi
        self._g_fresh = True
        return True

    # ------------------------------------------------------------------ #
    # quasi-Newton memory                                                #
    # ------------------------------------------------------------------ #

    def _apply_inverse(self, q: np.ndarray) -> np.ndarray:
        """``H q`` by the two-loop recursion."""
        q = np.array(q, dtype=float)
        alphas = []
        for s, y in zip(reversed(self._S), reversed(self._Y), strict=True):
            rho = 1.0 / float(y @ s)
            a = rho * float(s @ q)
            q -= a * y
            alphas.append((rho, a))
        r = self._gamma * q
        for (s, y), (rho, a) in zip(
            zip(self._S, self._Y, strict=True), reversed(alphas), strict=True
        ):
            b = rho * float(y @ r)
            r += s * (a - b)
        return r

    def hessian(self) -> np.ndarray:
        """The Hessian approximation ``B = H^-1`` the memory represents."""
        n = self.ndim_problem
        H = np.stack([self._apply_inverse(e) for e in np.eye(n)], axis=1)
        H = 0.5 * (H + H.T)
        if not np.all(np.isfinite(H)):
            return np.eye(n) / _safe_gamma(self._gamma)
        # Invert through the eigendecomposition with the spectrum clamped, so a
        # degenerate memory gives a large-but-finite curvature, never an error.
        lam, V = np.linalg.eigh(H)
        top = float(np.max(np.abs(lam))) if lam.size else 0.0
        if top <= 0.0:
            return np.eye(n) / _safe_gamma(self._gamma)
        lam = np.maximum(lam, HESS_EIG_FLOOR * top)
        return (V / lam) @ V.T

    def _load_hessian(self, B: np.ndarray):
        """Fill the memory so that it represents ``|B|`` (see the module doc)."""
        self._S.clear()
        self._Y.clear()
        lam, V = np.linalg.eigh(0.5 * (B + B.T))
        mag = np.abs(lam)
        top = float(mag.max()) if mag.size else 0.0
        if not np.isfinite(top) or top <= 0.0:
            return
        known = np.flatnonzero(mag >= EIG_REL_FLOOR * top)
        known = known[np.argsort(-mag[known])][: self.memory]
        self._gamma = _safe_gamma(1.0 / float(np.median(mag[known])))
        for j in known[::-1]:  # orthogonal pairs: the order does not matter
            self._S.append(V[:, j].copy())
            self._Y.append(mag[j] * V[:, j])

    def _reset_memory(self):
        self._S.clear()
        self._Y.clear()
        gnorm = float(np.linalg.norm(self._g))
        self._gamma = _safe_gamma(self.radius / gnorm if gnorm > 0.0 else 1.0)

    # ------------------------------------------------------------------ #
    # main loop                                                          #
    # ------------------------------------------------------------------ #

    def iterate(self) -> bool:
        """One quasi-Newton step. Returns False once the budget is spent."""
        d = -self._apply_inverse(self._g)
        slope = float(self._g @ d)
        if not np.isfinite(slope) or slope >= 0.0:  # not a descent direction
            self._reset_memory()
            d = -self._gamma * self._g
            slope = float(self._g @ d)
        dnorm = float(np.linalg.norm(d))
        if dnorm == 0.0:  # zero gradient estimate: probe a random direction
            d = self.rng_optimization.standard_normal(self.ndim_problem)
            dnorm = float(np.linalg.norm(d))
            d *= self.radius / dnorm
            dnorm, slope = self.radius, 0.0
        capped = dnorm > self.radius
        if capped:
            d *= self.radius / dnorm
            slope *= self.radius / dnorm
            dnorm = self.radius

        lb, ub = self.lower_boundary, self.upper_boundary
        alpha = 1.0
        for _ in range(MAX_BACKTRACKS):
            x_new = np.clip(self._x + alpha * d, lb, ub)
            f_new = self._eval(x_new)
            if f_new is None:
                return False
            if f_new <= self._f + ARMIJO_C1 * alpha * slope and f_new < self._f:
                break
            alpha *= 0.5
        else:
            # No decrease along d: a translated gradient may be wrong, so
            # measure it; a measured one means the step was too long.
            # measure it; a measured one was too coarse (or the step too
            # long), so shrink the cap and re-measure at the smaller scale.
            if self._g_fresh:
                self.radius = max(FAIL_SHRINK * dnorm, self.rho_end)
                self._last_step = self.radius
            self._reset_memory()
            return self._fd_gradient()

        s = x_new - self._x
        snorm = float(np.linalg.norm(s))
        self._last_step = max(snorm, self.rho_end)
        g_old = self._g.copy()
        self._x, self._f = x_new, f_new
        self._g_fresh = False
        done = self._fd_gradient()
        if not done:
            return False
        y = self._g - g_old
        sy = float(s @ y)
        if sy > 1e-10 * np.linalg.norm(s) * np.linalg.norm(y):
            self._S.append(s)
            self._Y.append(y)
            self._gamma = _safe_gamma(sy / float(y @ y), self._gamma)

        if alpha == 1.0 and capped:
            self.radius = min(2.0 * self.radius, self._max_radius)
        elif alpha < 1.0:
            self.radius = max(snorm, self.rho_end)
        self._n_generations += 1
        return True

    def optimize(self, fitness_function=None, args=None):
        fitness = super().optimize(fitness_function)
        if self._setup():
            self._store()
            while self.iterate():
                self._store()
        self._store()
        return self._collect(fitness)

    def _collect(self, fitness):
        result = super()._collect(fitness)
        result["_n_generations"] = self._n_generations
        return result

    # ------------------------------------------------------------------ #
    # initialization / warm start                                        #
    # ------------------------------------------------------------------ #

    def _setup(self) -> bool:
        """Set the starting point, gradient, memory and cap. Returns False when
        the budget ran out first."""
        ws = self._warm_start or {}
        n = self.ndim_problem
        x, y = ws.get("x"), ws.get("y")
        if x is not None and y is not None and np.isfinite(y).any():
            X = np.asarray(x, dtype=float).reshape(-1, n)
            F = np.asarray(y, dtype=float).reshape(-1)
            for xi, fi in zip(X[-self.n_individuals :], F[-self.n_individuals :], strict=True):
                self._window_x.append(xi.copy())
                self._window_y.append(float(fi))
            ib = int(np.argmin(np.where(np.isfinite(F), F, np.inf)))
            self._x, self._f = X[ib].copy(), float(F[ib])
            if not any(np.array_equal(self._x, w) for w in self._window_x):
                self._window_x.append(self._x.copy())  # keep the iterate in view
                self._window_y.append(self._f)
            r = ws.get("radius")
            if r is not None:
                self.radius = float(r)
            else:
                self.radius = float(np.mean(np.std(X, axis=0))) or self.rho_beg
        else:
            self._x = self.rng_initialization.uniform(
                self.initial_lower_boundary, self.initial_upper_boundary
            )
            f = self._eval(self._x)
            if f is None:
                return False
            self._f = f
        self.radius = float(np.clip(self.radius, self.rho_end, self._max_radius))

        if ws.get("grad") is not None:
            self._g = np.asarray(ws["grad"], dtype=float).copy()
            self._g_fresh = False
        elif not self._fd_gradient():
            return False
        if ws.get("hessian") is not None:
            self._load_hessian(np.asarray(ws["hessian"], dtype=float))
            if not self._S:
                self._reset_memory()
        else:
            self._reset_memory()
        return True

    def _store(self):
        if not self._window_x:
            return
        self._warm_start = {
            "x": np.array(self._window_x),
            "y": np.array(self._window_y),
            "grad": self._g.copy(),
            "hessian": self.hessian(),
            "radius": float(self.radius),
        }

    def set_data(self, x=None, y=None, best_x=None, best_y=None, **kwargs):
        n = self.ndim_problem
        ws: dict = {}
        if x is not None and y is not None and len(x) > 0:
            ws["x"] = np.asarray(x, dtype=float).reshape(-1, n)
            ws["y"] = np.asarray(y, dtype=float).reshape(-1)

        def _valid(val, shape) -> bool:
            return (
                val is not None
                and np.asarray(val).shape == shape
                and bool(np.all(np.isfinite(val)))
            )

        if _valid(kwargs.get("grad"), (n,)):
            ws["grad"] = np.asarray(kwargs["grad"], dtype=float)
        if _valid(kwargs.get("hessian"), (n, n)):
            ws["hessian"] = np.asarray(kwargs["hessian"], dtype=float)
        r = kwargs.get("radius")
        if r is not None and np.isfinite(r) and float(r) > 0.0:
            ws["radius"] = float(r)

        self._warm_start = ws
        if best_x is not None:
            self.best_so_far_x = np.copy(best_x)
        if best_y is not None:
            self.best_so_far_y = float(best_y)

    def get_data(self) -> dict:
        return dict(self._warm_start)
