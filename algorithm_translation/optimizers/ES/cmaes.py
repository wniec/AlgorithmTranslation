"""CMAES: Covariance Matrix Adaptation Evolution Strategy.

Vendored from DynamicAlgorithmSelection2 (das/optimizers/ES/cmaes.py). Follows
Hansen, "The CMA Evolution Strategy: A Tutorial" (2016): default population
``4 + floor(3 ln n)``, ``mu = lambda // 2`` log-weights, cumulative step-size
adaptation and the rank-one + rank-mu covariance update.
"""

import numpy as np

from algorithm_translation.optimizers.base import SubOptimizer


def eigen_basis(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(B, D)`` with ``C = B diag(D)^2 B^T``: the eigenvectors and the square
    roots of the eigenvalues, the basis CMA-ES samples in."""
    eigvals, eigvecs = np.linalg.eigh(0.5 * (cm + cm.T))
    return eigvecs, np.sqrt(np.maximum(eigvals, 1e-20))


class CMAES(SubOptimizer):
    """CMA-ES with full covariance matrix adaptation.

    Warm-start state keys
    ---------------------
    mean, x, y, p_c, p_s, cm, sigma

    ``cm`` is the covariance matrix ``C`` and ``sigma`` the step size (the search
    distribution is ``N(mean, sigma^2 C)``); ``p_c`` / ``p_s`` are the evolution
    paths. The sampling basis is recomputed from ``cm``, so it cannot disagree with it.
    """

    def __init__(self, problem: dict, options: dict):
        super().__init__(problem, options)
        self.sigma: float = options.get("sigma", 1.5)
        n = self.ndim_problem
        if self.n_individuals is None:
            self.n_individuals = 4 + int(3 * np.log(n))
        self.n_parents: int = options.get("n_parents", self.n_individuals // 2)
        mu = self.n_parents

        raw_w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self._w = raw_w / raw_w.sum()
        self._mu_eff = 1.0 / (self._w**2).sum()

        self.c_s = (self._mu_eff + 2.0) / (n + self._mu_eff + 5.0)
        self.d_sigma = (
            1.0 + 2.0 * max(0.0, np.sqrt((self._mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.c_s
        )
        self._chi_n = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n**2))

        self.c_c = (4.0 + self._mu_eff / n) / (n + 4.0 + 2.0 * self._mu_eff / n)
        self.c_1 = 2.0 / ((n + 1.3) ** 2 + self._mu_eff)
        self.c_w = min(
            1.0 - self.c_1,
            2.0 * (self._mu_eff - 2.0 + 1.0 / self._mu_eff) / ((n + 2.0) ** 2 + self._mu_eff),
        )
        # True when set_data supplied an evolution path p_s (see iterate's h_s).
        self._p_s_warm = False

    def initialize(self, mean=None, x=None, y=None, p_c=None, p_s=None, cm=None):
        n, lam = self.ndim_problem, self.n_individuals
        if mean is None:
            mean = self.rng_initialization.uniform(
                self.initial_lower_boundary, self.initial_upper_boundary
            )
        p_c = np.zeros(n) if p_c is None else p_c
        p_s = np.zeros(n) if p_s is None else p_s
        cm = np.eye(n) if cm is None else cm
        if y is None:
            e_ve, d = eigen_basis(cm)
            x, y = np.empty((lam, n)), np.empty(lam)
            for i in range(lam):
                if self._check_terminations():
                    break
                x[i] = mean + self.sigma * e_ve @ (d * self.rng_optimization.standard_normal(n))
                x[i] = np.clip(x[i], self.lower_boundary, self.upper_boundary)
                y[i] = self._evaluate_fitness(x[i])
        return mean, x, y, p_c, p_s, cm

    def iterate(self, mean, x, y, p_c, p_s, cm):
        n, lam, mu = self.ndim_problem, self.n_individuals, self.n_parents
        e_ve, d = eigen_basis(cm)

        z = self.rng_optimization.standard_normal((lam, n))
        for i in range(lam):
            if self._check_terminations():
                return mean, x, y, p_c, p_s, cm
            x[i] = mean + self.sigma * e_ve @ (d * z[i])
            x[i] = np.clip(x[i], self.lower_boundary, self.upper_boundary)
            y[i] = self._evaluate_fitness(x[i])

        order = np.argsort(y)[:mu]
        x_best = x[order]
        z_best = z[order]

        old_mean = mean.copy()
        mean = self._w @ x_best

        # Conjugate evolution path: C^{-1/2} (m' - m) / sigma = B @ z_w (the
        # sampled step is B D z, so the D factor must NOT appear here).
        p_s = (1.0 - self.c_s) * p_s + np.sqrt(self.c_s * (2.0 - self.c_s) * self._mu_eff) * (
            e_ve @ (self._w @ z_best)
        )
        # The sqrt(1 - (1-c_s)^(2(g+1))) factor corrects ||p_s|| for a path that
        # started at zero. A warm-started p_s did not, and _n_generations
        # restarts at 0 after a hand-off, so the correction would inflate the
        # normalized ||p_s||, force h_s = 0 and stall p_c for the first
        # generations after the switch; skip it then.
        if self._p_s_warm:
            ps_corr = 1.0
        else:
            ps_corr = np.sqrt(1.0 - (1.0 - self.c_s) ** (2.0 * (self._n_generations + 1)))
        h_s = np.linalg.norm(p_s) / ps_corr < (1.4 + 2.0 / (n + 1.0)) * self._chi_n
        p_c = (1.0 - self.c_c) * p_c + h_s * np.sqrt(self.c_c * (2.0 - self.c_c) * self._mu_eff) * (
            mean - old_mean
        ) / self.sigma

        delta_h = (1.0 - h_s) * self.c_c * (2.0 - self.c_c)
        steps = (x_best - old_mean) / self.sigma
        cm = (
            (1.0 - self.c_1 - self.c_w) * cm
            + self.c_1 * (np.outer(p_c, p_c) + delta_h * cm)
            + self.c_w * (steps.T * self._w) @ steps
        )
        cm = (cm + cm.T) / 2.0

        self.sigma *= np.exp(self.c_s / self.d_sigma * (np.linalg.norm(p_s) / self._chi_n - 1.0))
        self.sigma = float(np.clip(self.sigma, 1e-10, 1e10))

        self._n_generations += 1
        self._warm_start = {
            "mean": mean,
            "x": x,
            "y": y,
            "p_c": p_c,
            "p_s": p_s,
            "cm": cm,
            "sigma": self.sigma,
        }
        return mean, x, y, p_c, p_s, cm

    def optimize(self, fitness_function=None, args=None):
        fitness = super().optimize(fitness_function)
        ws = self._warm_start
        state = self.initialize(
            ws.get("mean"), ws.get("x"), ws.get("y"), ws.get("p_c"), ws.get("p_s"), ws.get("cm")
        )
        while not self.termination_signal:
            state = self.iterate(*state)
        return self._collect(fitness)

    def _load_warm_start(self, x, y, *, sigma=None, **fields) -> dict:
        n = self.ndim_problem
        ws = {
            "mean": self._valid(fields.get("mean"), n),
            "p_c": self._valid(fields.get("p_c"), n),
            "p_s": self._valid(fields.get("p_s"), n),
            "cm": self._valid(fields.get("cm"), n, n),
            "x": None,
            "y": None,
        }
        self._p_s_warm = ws["p_s"] is not None
        if sigma is not None and np.isfinite(sigma) and float(sigma) > 0.0:
            self.sigma = float(sigma)
        # Normalise x/y to exactly n_individuals rows so iterate() z-indexing is safe.
        # Too few points -> sample a fresh generation; too many -> keep the best.
        if x is not None and y is not None and len(x) >= self.n_individuals:
            idx = np.argsort(y)[: self.n_individuals]
            ws["x"], ws["y"] = np.array(x[idx], dtype=float), np.array(y[idx], dtype=float)
        return ws
