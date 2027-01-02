#!/usr/bin/env python
"""Where the switches happened: the switch points of evaluated episodes, per dimension.

    uv run python -m algorithm_translation.analysis.plot_switch_points results/*.csv \\
        --out paper/images/switch_points.pdf

Reads eval CSVs (``uv run eval --save``) and plots, per dimension, the density per
decade of the switch point ``t_s / T`` of their episodes (the ``switch_frac``
column), one series per switch-point warp omega (``--switch-cdb``) the models were
trained with. Each series also carries the theoretical density of that omega (dashed):
the switch point is drawn as (``optimizers.base.sample_switch_point``)

    ln t_s = ln t_min + w L,   L = ln(T / t_min),   w = (omega^u - 1) / (omega - 1),
    u ~ U(0, 1),

so ``w`` in [0, 1] has the density ``(omega - 1) / ((1 + (omega - 1) w) ln omega)``
(uniform for omega = 1), and the median switch point is
``t_min (T / t_min)^(1 / (1 + sqrt(omega)))``. ``t_min`` is computed as in
``rl.episode.sample_episode_start``. omega, the budget and the population sizes are
read from each CSV's checkpoint (its ``model`` column).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from algorithm_translation.analysis.common import (
    INK_SECONDARY,
    figure,
    series_color,
    write,
)
from algorithm_translation.checkpoint import checkpoint_episode, read_checkpoint
from algorithm_translation.rl.episode import EpisodeConfig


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


def episode_configs(df: pd.DataFrame) -> dict[str, EpisodeConfig]:
    """The ``EpisodeConfig`` of every model in ``df`` (its checkpoint)."""
    configs = {}
    for model in df["model"].unique():
        if not Path(model).exists():
            raise SystemExit(
                f"no checkpoint {model} (the CSV's model column); run from where "
                "the evaluation ran, or copy the checkpoint there"
            )
        configs[model] = checkpoint_episode(read_checkpoint(model))
    return configs


def load(paths: list[str]) -> pd.DataFrame:
    """The episodes of ``paths`` with the omega, budget and population floor of their
    checkpoints."""
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    missing = {"model", "dim", "switch_frac"} - set(df)
    if missing:
        raise SystemExit(f"the CSVs lack {sorted(missing)}; write them with `uv run eval --save`")
    configs = episode_configs(df)
    df["omega"] = df["model"].map({m: c.switch_cdb for m, c in configs.items()})
    df["fe_multiplier"] = df["model"].map({m: c.fe_multiplier for m, c in configs.items()})
    df["pop"] = df["model"].map(
        {m: max(c.n_source or 20, c.n_target or 20) for m, c in configs.items()}
    )
    return df


def empirical_density(fraction: np.ndarray, lo: float, bins: int) -> tuple[np.ndarray, ...]:
    """Bin centres and density per decade of ``fraction`` between ``lo`` and 1."""
    edges = np.logspace(math.log10(lo), 0.0, bins + 1)
    counts, _ = np.histogram(fraction, edges)
    width = np.diff(np.log10(edges))
    centres = np.sqrt(edges[:-1] * edges[1:])
    return centres, counts / max(len(fraction), 1) / width


def plot(df: pd.DataFrame, bins: int = 20) -> go.Figure:
    dims = sorted(df["dim"].unique())
    groups = list(df.groupby(["omega", "fe_multiplier", "pop"]))
    titles = []
    for d in dims:
        his = sorted({int(fm * d) for (_, fm, _), _ in groups})
        titles.append(f"D = {d}   (budget {', '.join(map(str, his))} evaluations)")
    fig = figure(1, len(dims), titles, 440 * len(dims) + 60, 420, shared_yaxes=True)
    for col, d in enumerate(dims, start=1):
        for i, ((omega, fm, pop), g) in enumerate(groups):
            g = g[g["dim"] == d]
            if g.empty:
                continue
            hi = int(fm * d)
            lo = t_min(d, hi, int(pop))
            c = series_color(i)
            name = f"ω = {omega:g}"
            x, y = empirical_density(g["switch_frac"].to_numpy(float), lo / hi, bins)
            median = float(np.median(g["switch_frac"]))
            fig.add_trace(
                go.Scatter(
                    x=x, y=y, mode="lines+markers", line={"color": c, "width": 2, "shape": "hvh"},
                    name=f"{name}: {len(g)} episodes (median {100 * median:.2g} %)",
                    legendgroup=name, showlegend=True,
                ),
                row=1, col=col,
            )  # fmt: skip
            xt = np.logspace(math.log10(lo / hi), 0.0, 400)
            fig.add_trace(
                go.Scatter(
                    x=xt, y=density_per_decade(xt, omega, lo, hi), mode="lines",
                    line={"color": c, "width": 1.5, "dash": "dash"}, name=f"{name}: theory",
                    legendgroup=name, showlegend=col == 1,
                ),
                row=1, col=col,
            )  # fmt: skip
            fig.add_vline(x=median, line={"color": c, "width": 1, "dash": "dot"}, row=1, col=col)
        fig.update_xaxes(type="log", tickformat=".1%", title_text="switch point, fraction of "
                         "the budget (log)", row=1, col=col)  # fmt: skip
    fig.update_yaxes(title_text="density per decade", rangemode="tozero", row=1, col=1)
    fig.update_layout(
        legend={"orientation": "v", "y": -0.25, "x": 0, "yanchor": "top"},
        margin={"b": 160},
        font={"color": INK_SECONDARY},
    )
    return fig


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("csv", nargs="+", help="eval CSVs (uv run eval --save)")
    p.add_argument("--bins", type=int, default=20, help="histogram bins over the log budget")
    p.add_argument("--out", default="switch_points.png", help=".png, .pdf, .svg or .html")
    args = p.parse_args(argv)

    df = load(args.csv)
    print("omega  dim  episodes   10%      median   90%   (fraction of the budget)")
    for (omega, dim), g in df.groupby(["omega", "dim"]):
        q = np.quantile(g["switch_frac"], [0.1, 0.5, 0.9])
        print(f"{omega:<6g} {dim:<4d} {len(g):<9d}" + "  ".join(f"{v:7.4f}" for v in q))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = out.suffix.lstrip(".") or "png"
    write(plot(df, args.bins), str(out.parent), out.stem, "png" if fmt == "html" else fmt)


if __name__ == "__main__":
    main()
