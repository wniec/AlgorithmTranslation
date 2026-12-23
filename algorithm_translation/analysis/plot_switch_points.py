#!/usr/bin/env python
"""Theoretical distribution of the switch point for given values of omega (``--switch-cdb``).

    uv run python -m algorithm_translation.analysis.plot_switch_points --omega 1 4 14
    uv run python -m algorithm_translation.analysis.plot_switch_points --omega 1 4 14 \\
        --dims 2 20 --fe-multiplier 1000 --out paper/switch_points.pdf

The switch point is drawn as (``optimizers.base.sample_switch_point``)

    ln t_s = ln t_min + w L,   L = ln(T / t_min),   w = (omega^u - 1) / (omega - 1),
    u ~ U(0, 1),

so ``w`` in [0, 1] has the density ``(omega - 1) / ((1 + (omega - 1) w) ln omega)``
(uniform for omega = 1), and the median switch point is
``t_min (T / t_min)^(1 / (1 + sqrt(omega)))``. One panel per dimension; the x axis is
``t_s / T`` on a log scale, the y axis its density per decade, so omega = 1 is flat.
``t_min`` is computed as in ``rl.episode.sample_episode_start``. The sampler also rounds
``t_s`` down to an integer and caps it at ``T - pop``; both are left out here.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from algorithm_translation.analysis import plots


def t_min(dim: int, max_fe: int, pop: int) -> int:
    """The earliest switch point, as ``rl.episode.sample_episode_start`` sets it: the random
    points (``2D + 8``) plus room for two populations of the source."""
    n_probe = min(2 * dim + 8, max(max_fe // 4, dim + 1))
    fe_min = min(n_probe + 2 * pop, max(max_fe - pop, n_probe + pop))
    return max(2, min(fe_min, max_fe))


def position_density(w: np.ndarray, omega: float) -> np.ndarray:
    """Density of ``w = ln(t_s / t_min) / ln(T / t_min)`` on [0, 1]."""
    w = np.asarray(w, dtype=float)
    if math.isclose(omega, 1.0):
        return np.ones_like(w)
    return (omega - 1.0) / ((1.0 + (omega - 1.0) * w) * math.log(omega))


def position_cdf(w: np.ndarray, omega: float) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    if math.isclose(omega, 1.0):
        return w
    return np.log1p((omega - 1.0) * w) / math.log(omega)


def switch_quantile(q: float, omega: float, lo: float, hi: float) -> float:
    """Quantile ``q`` of ``t_s`` between ``lo = t_min`` and ``hi = T``."""
    w = q if math.isclose(omega, 1.0) else (omega**q - 1.0) / (omega - 1.0)
    return lo * (hi / lo) ** w


def density_per_decade(fraction: np.ndarray, omega: float, lo: float, hi: float) -> np.ndarray:
    """Density of ``log10(t_s / T)`` at ``fraction = t_s / T``."""
    decades = math.log10(hi / lo)
    w = np.log10(np.asarray(fraction, dtype=float) * hi / lo) / decades
    return position_density(w, omega) / decades


def plot(dims: list[int], omegas: list[float], fe_multiplier: int, pop: int, path: str,
         paper: bool = False) -> str:
    """``paper``: no figure title or footnote; the caption carries them."""
    fig, axes = plots._grid(len(dims), ncols=min(len(dims), 3), w=4.2, h=3.0)
    for ax, dim in zip(axes, dims, strict=True):
        hi = fe_multiplier * dim
        lo = t_min(dim, hi, pop)
        x = np.logspace(math.log10(lo / hi), 0.0, 400)
        for i, w in enumerate(omegas):
            median = switch_quantile(0.5, w, lo, hi) / hi
            ax.plot(x, density_per_decade(x, w, lo, hi), color=plots.color(i), linewidth=2,
                    label=f"ω = {w:g}   (median {100 * median:.2g} %)")
            ax.axvline(median, color=plots.color(i), linewidth=1, linestyle=":")
        ax.set_xscale("log")
        ax.set_xlim(lo / hi, 1.0)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(plots.matplotlib.ticker.PercentFormatter(1.0, decimals=None))
        ax.set_xlabel("switch point, fraction of the budget (log)")
        ax.set_ylabel("density per decade")
        ax.set_title(f"D = {dim}   (earliest: {lo} of {hi} evaluations)")
        ax.legend(loc="upper right")
    if paper:
        return plots._finish(fig, path)
    note = f"budget {fe_multiplier}·D evaluations; dotted lines: medians"
    fig.text(0.01, -0.03, note, color=plots.TEXT_2, fontsize=8)
    return plots._finish(fig, path, "Where the switch happens")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--omega", type=float, nargs="+", required=True,
                   help="values of omega (the trainer's --switch-cdb); > 0")
    p.add_argument("--dims", type=int, nargs="+", default=[2, 20])
    p.add_argument("--fe-multiplier", type=int, default=1000, help="budget = this x dimension")
    p.add_argument("--pop", type=int, default=20,
                   help="population-size floor for the earliest switch (training: the larger "
                   "of the two populations, 20 when not set)")
    p.add_argument("--out", default="switch_points.png", help=".png, .pdf or .svg")
    p.add_argument("--paper", action="store_true",
                   help="no figure title or footnote (the caption carries them)")
    args = p.parse_args(argv)
    if min(args.omega) <= 0:
        p.error("omega must be > 0")
    if len(args.omega) > len(plots.SERIES):
        p.error(f"at most {len(plots.SERIES)} values of omega, so each keeps its own color")

    plots.style()
    print("omega  dim   10%      median   90%   (fraction of the budget)")
    for w in args.omega:
        for d in args.dims:
            hi = args.fe_multiplier * d
            lo = t_min(d, hi, args.pop)
            q = [switch_quantile(p_, w, lo, hi) / hi for p_ in (0.1, 0.5, 0.9)]
            print(f"{w:<6g} {d:<4d} " + "  ".join(f"{v:7.4f}" for v in q))
    out = plot(args.dims, args.omega, args.fe_multiplier, args.pop, args.out, args.paper)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
