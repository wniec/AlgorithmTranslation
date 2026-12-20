"""Dynamics figure: post-switch convergence, the early transient, the ERT
speedup over the prior, and the function x dimension win-rate heatmap."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from algorithm_translation.analysis.common import (
    COLORS,
    DIVERGING,
    GRID,
    HANDOFFS,
    INK_PRIMARY,
    REFERENCES,
    figure,
    hline,
    rgba,
    write,
)
from algorithm_translation.evaluation.anytime import ERT_TARGETS


def _median_band(curves: list[np.ndarray]):
    a = np.vstack(curves)
    return np.nanmedian(a, 0), np.nanpercentile(a, 25, 0), np.nanpercentile(a, 75, 0)


def fig_dynamics(df, trajs, out_dir):
    grid = np.linspace(0, 1, GRID)
    fig = figure(
        2,
        2,
        [
            "Convergence after the switch (median; band: IQR; dashed: no switch)",
            "Transient: first 20% of the budget",
            "ERT speedup over the prior (>1 = faster)",
            "Win rate vs prior, function × dimension",  # noqa: RUF001
        ],
        width=1300,
        height=950,
    )

    # (1) convergence curves: median fraction of log-gap closed vs budget, with
    # an IQR band and a direct label at each line's end.
    zc = int(GRID * 0.2)
    for k in HANDOFFS + REFERENCES:
        line = {"color": COLORS[k], "width": 2, "dash": "dash" if k in REFERENCES else "solid"}
        cs = [t["curves"][k] for t in trajs if k in t["curves"]]
        if not cs:
            continue
        med, lo, hi = _median_band(cs)
        if k == "translated":  # one band: overlapping bands blend into mud
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([grid, grid[::-1]]),
                    y=np.concatenate([hi, lo[::-1]]),
                    fill="toself",
                    fillcolor=rgba(COLORS[k], 0.12),
                    line={"width": 0},
                    legendgroup=k,
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=med,
                name=k,
                legendgroup=k,
                line=line,
                hovertemplate=f"{k}<br>budget %{{x:.2f}}<br>closed %{{y:.3f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_annotation(
            x=1.0,
            y=float(med[-1]),
            text=k,
            xanchor="left",
            showarrow=False,
            font={"color": INK_PRIMARY, "size": 11},
            xshift=4,
            row=1,
            col=1,
        )
        # (2) transient zoom: same series, legend shared with (1).
        fig.add_trace(
            go.Scatter(
                x=grid[:zc],
                y=med[:zc],
                name=k,
                legendgroup=k,
                showlegend=False,
                line=line,
                hovertemplate=f"{k}<br>budget %{{x:.3f}}<br>closed %{{y:.3f}}<extra></extra>",
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="fraction of the total budget", range=[0, 1.12], row=1, col=1)
    fig.update_yaxes(title_text="log-gap closed vs switch [0, 1]", row=1, col=1)
    fig.update_xaxes(title_text="fraction of the total budget", row=1, col=2)
    fig.update_yaxes(title_text="log-gap closed", row=1, col=2)

    # (3) ERT speedup over prior per precision target.
    def _med_ttt(k, tau):
        return np.nanmedian([t["ttt"][k][float(tau)] for t in trajs if k in t["ttt"]])

    speeds = []
    for tau in ERT_TARGETS:
        mt, mp = _med_ttt("translated", tau), _med_ttt("prior", tau)
        ok = np.isfinite(mt) and np.isfinite(mp) and mt > 0
        speeds.append(mp / mt if ok else np.nan)
    fig.add_trace(
        # Bars grow from the 1.0 line: up (blue) where translated reaches the
        # target faster, down (orange) where the prior does.
        go.Bar(
            x=[f"{t:.0e}" for t in ERT_TARGETS],
            y=[s - 1.0 if np.isfinite(s) else np.nan for s in speeds],
            base=1.0,
            customdata=speeds,
            marker={
                "color": [
                    COLORS["translated"] if s >= 1.0 else COLORS["prior"]
                    for s in np.nan_to_num(speeds, nan=1.0)
                ],
                "cornerradius": 4,
            },
            showlegend=False,
            hovertemplate="target %{x}<br>speedup ×%{customdata:.2f}<extra></extra>",  # noqa: RUF001
        ),
        row=2,
        col=1,
    )
    hline(fig, 1.0, 2, 1)
    fig.update_xaxes(title_text="precision target", type="category", row=2, col=1)
    fig.update_yaxes(title_text="prior / translated median FE", row=2, col=1)

    # (4) win-rate heatmap, function x dimension, on a diverging scale centred
    # at 0.5 (a tie): blue = translated wins more, red = the prior does.
    funcs = sorted(df.function.unique())
    dims = sorted(df.dim.unique())
    H = np.full((len(funcs), len(dims)), np.nan)
    for i, f in enumerate(funcs):
        for j, d in enumerate(dims):
            sub = df[(df.function == f) & (df.dim == d)]
            if len(sub):
                tie = np.isclose(sub.aocc_translated, sub.aocc_prior)
                wins = (sub.aocc_translated > sub.aocc_prior) + 0.5 * tie
                H[i, j] = wins.mean()
    fig.add_trace(
        go.Heatmap(
            z=H,
            x=[f"d{d}" for d in dims],
            y=[str(f) for f in funcs],
            zmin=0.2,
            zmax=0.8,
            zmid=0.5,
            colorscale=DIVERGING,
            xgap=2,
            ygap=2,
            texttemplate="%{z:.2f}",
            textfont={"size": 10},  # plotly picks dark/light ink per cell
            colorbar={"title": {"text": "win rate"}, "x": 1.0, "y": 0.22, "len": 0.42},
            hovertemplate="function %{y}, %{x}<br>win rate %{z:.2f}<extra></extra>",
        ),
        row=2,
        col=2,
    )
    fig.update_xaxes(title_text="dimension", showgrid=False, row=2, col=2)
    fig.update_yaxes(autorange="reversed", type="category", showgrid=False, row=2, col=2)
    write(fig, out_dir, "dynamics")
