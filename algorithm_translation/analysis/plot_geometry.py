"""Geometry figure: the CMA-ES state the decoder emits vs the analytic prior
(spectrum, orientation, mean offset, evolution paths, step scale, anisotropy)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from algorithm_translation.analysis.common import COLORS, SURFACE, figure, write


def fig_geometry(df, trajs, out_dir):
    have_geom = df.get("tr_step_scale", pd.Series(dtype=float)).notna()
    cma = df[df.direction.str.endswith("->CMAES") & have_geom]
    if not len(cma):
        return
    d0 = int(cma.dim.mode().iloc[0])
    fig = figure(
        2,
        3,
        [
            f"C eigenvalue spectrum (d={d0}, det C = 1)",
            "Top-axis orientation alignment",
            "Mean offset from the incumbent",
            "Evolution-path norms",
            "Step scale vs remaining gap",
            "Anisotropy by dimension",
        ],
        width=1500,
        height=950,
    )
    shown: set[str] = set()  # one legend entry per hand-off across subplots

    def _legend(k: str) -> bool:
        first = k not in shown
        shown.add(k)
        return first

    # (1) eigenvalue spectrum of C, translated vs prior, at the modal dim.
    for k, key, symbol in (
        ("translated", "tr_c_eig", "circle"),
        ("prior", "prior_c_eig", "square"),
    ):
        eig = [t[key] for t in trajs if t["dim"] == d0 and t.get(key)]
        if eig:
            fig.add_trace(
                go.Scatter(
                    x=list(range(1, d0 + 1)),
                    y=np.median(np.vstack(eig), 0),
                    mode="lines+markers",
                    name=k,
                    legendgroup=k,
                    showlegend=_legend(k),
                    line={"color": COLORS[k], "width": 2},
                    marker={"symbol": symbol, "size": 8, "line": {"color": SURFACE, "width": 2}},
                    hovertemplate=f"{k}<br>axis %{{x}}<br>eigenvalue %{{y:.3g}}<extra></extra>",
                ),
                row=1,
                col=1,
            )
    fig.update_xaxes(title_text="axis (largest → smallest)", dtick=1, row=1, col=1)
    fig.update_yaxes(title_text="eigenvalue", type="log", row=1, col=1)

    # (2) principal-axis orientation: alignment with the swarm PCA and the prior.
    for col, color, label in (
        ("tr_orient_cos_swarm", COLORS["population"], "vs swarm PCA"),
        ("tr_orient_cos_prior", COLORS["prior"], "vs prior axis"),
    ):
        if col in cma:
            fig.add_trace(
                go.Histogram(
                    x=cma[col].dropna(),
                    nbinsx=30,
                    name=label,
                    marker={"color": color, "line": {"color": SURFACE, "width": 1}},
                    opacity=0.65,
                    hovertemplate=f"{label}<br>|cos| %{{x}}<br>%{{y}} episodes<extra></extra>",
                ),
                row=1,
                col=2,
            )
    fig.update_xaxes(title_text="|cos angle|", range=[0, 1], row=1, col=2)
    fig.update_yaxes(title_text="episodes", row=1, col=2)

    # (3) mean re-centring, in sigmas off the incumbent.
    if "tr_mean_shift" in cma:
        fig.add_trace(
            go.Histogram(
                x=cma.tr_mean_shift.dropna(),
                nbinsx=40,
                name="translated",
                legendgroup="translated",
                showlegend=_legend("translated"),
                marker={"color": COLORS["translated"], "line": {"color": SURFACE, "width": 1}},
                hovertemplate="offset %{x}<br>%{y} episodes<extra></extra>",
            ),
            row=1,
            col=3,
        )
        fig.update_xaxes(title_text="‖mean − incumbent‖ / σ", row=1, col=3)  # noqa: RUF001
        fig.update_yaxes(title_text="episodes", row=1, col=3)

    # (4) evolution-path norms: x = path, one box per hand-off (grouped).
    for k, prefix in (("translated", "tr"), ("prior", "prior")):
        xs, ys = [], []
        for path, name in (("pc", "p_c"), ("ps", "p_s")):
            col = f"{prefix}_{path}_norm"
            if col in cma:
                vals = cma[col].dropna()
                xs += [name] * len(vals)
                ys += vals.tolist()
        if ys:
            fig.add_trace(
                go.Box(
                    x=xs,
                    y=ys,
                    name=k,
                    legendgroup=k,
                    showlegend=_legend(k),
                    marker={"color": COLORS[k]},
                    line={"width": 1.5},
                    boxpoints=False,
                    offsetgroup=k,
                ),
                row=2,
                col=1,
            )
    fig.update_yaxes(title_text="L2 norm", row=2, col=1)

    # (5) step scale vs the true remaining gap at the switch.
    for k, col in (("translated", "tr_step_scale"), ("prior", "prior_step_scale")):
        if col in cma:
            fig.add_trace(
                go.Scatter(
                    x=cma.remaining_gap,
                    y=cma[col],
                    mode="markers",
                    name=k,
                    legendgroup=k,
                    showlegend=_legend(k),
                    marker={
                        "color": COLORS[k],
                        "size": 8,
                        "opacity": 0.55,
                        "line": {"color": SURFACE, "width": 1},
                    },
                    hovertemplate=f"{k}<br>gap %{{x:.3g}}<br>step %{{y:.3g}}<extra></extra>",
                ),
                row=2,
                col=2,
            )
    fig.update_xaxes(title_text="remaining gap at the switch", type="log", dtick=1, row=2, col=2)
    fig.update_yaxes(title_text="step scale", type="log", dtick=1, row=2, col=2)

    # (6) anisotropy (condition number) by dimension: x = dim, a box per hand-off.
    for k, col in (("translated", "tr_condition"), ("prior", "prior_condition")):
        if col in cma:
            sub = cma[["dim", col]].dropna()
            fig.add_trace(
                go.Box(
                    x=[f"d{d}" for d in sub.dim],
                    y=sub[col],
                    name=k,
                    legendgroup=k,
                    showlegend=_legend(k),
                    marker={"color": COLORS[k]},
                    line={"width": 1.5},
                    boxpoints=False,
                    offsetgroup=k,
                ),
                row=2,
                col=3,
            )
    fig.update_xaxes(
        title_text="dimension",
        categoryorder="array",
        categoryarray=[f"d{d}" for d in sorted(cma.dim.unique())],
        row=2,
        col=3,
    )
    fig.update_yaxes(title_text="condition number", type="log", row=2, col=3)
    fig.update_layout(barmode="overlay", boxmode="group")
    write(fig, out_dir, "geometry")
