"""Figures for training runs and eval episodes (``uv run analyze``), in plotly.

Each ``plot_*`` writes interactive HTML and, when kaleido can render one, a static
``fmt`` file (``common.write``), and returns the path to show (None when there is
nothing to plot). The style is ``analysis.common``'s.
"""

from __future__ import annotations

import math
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from algorithm_translation.analysis.common import (
    BAD,
    COLORS,
    DIVERGING,
    GOOD,
    INK_PRIMARY,
    INK_SECONDARY,
    SURFACE,
    TIE,
    figure,
    rgba,
    series_color,
    series_dash,
    write,
)
from algorithm_translation.analysis.data import (
    BBOB,
    KEY_METRICS,
    MA_BBOB,
    Run,
    eval_directions,
    eval_wide,
    outcome,
)

TRAINING_PANELS = [
    ("mean_return", "training reward"),
    ("group_reward_std", "within-group reward std"),
    ("policy_std", "policy std"),
    ("approx_kl", "approx KL"),
    ("clip_frac", "clip fraction"),
    ("epochs_run", "epochs run"),
]
EVAL_TITLES = {
    "reward/relative": "AOCC gain over prior",
    "win_rate/aocc_vs_prior": "win rate vs prior (AOCC)",
    "win_rate/translated_vs_population": "win rate vs population (final value)",
    "log10_prec/translated": "log10 precision, translated",
}
REFERENCE = {
    "reward/relative": 0.0,
    "win_rate/aocc_vs_prior": 0.5,
    "win_rate/translated_vs_population": 0.5,
}
SPLIT_STYLE = (("held-out", "solid", "circle"), ("held-in", "dash", "square"))
RUNS = ("translated", "prior", "population", "cold", "source_only", "target_only")


def _grid(n: int, ncols: int = 3) -> tuple[int, int, list[tuple[int, int]]]:
    """Rows, columns and the (row, col) of each of ``n`` panels."""
    ncols = max(1, min(ncols, n))
    nrows = math.ceil(n / ncols)
    return nrows, ncols, [(i // ncols + 1, i % ncols + 1) for i in range(n)]


def _note(fig: go.Figure, text: str) -> None:
    """A footnote under the x-axis titles, wrapped to the figure's width."""
    lines = textwrap.wrap(text, max(40, int((fig.layout.width - 110) / 5.5)))
    fig.update_layout(margin_b=70 + 14 * len(lines))
    fig.add_annotation(
        text="<br>".join(lines),
        align="left",
        xref="paper",
        yref="paper",
        x=0,
        y=0,
        yshift=-52,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        font={"size": 10, "color": INK_SECONDARY},
    )


def _reference(fig: go.Figure, y: float, row: int, col: int) -> None:
    fig.add_hline(y=y, line={"color": INK_SECONDARY, "width": 1, "dash": "dash"}, row=row, col=col)


def _direction(direction: str) -> str:
    return direction.replace("_to_", " → ")


def _panels(df: pd.DataFrame, by_set: bool = True) -> list[tuple[str, str, pd.DataFrame]]:
    """``(label, direction, rows)`` per panel: one per input and direction, and with
    ``by_set`` one per problem set (BBOB, MA-BBOB), which are never pooled."""
    keys = ["label", "direction"] + (["set"] if by_set else [])
    return [(key[0], key[1], g) for key, g in df.groupby(keys, sort=False)]


def _panel_titles(panels) -> list[str]:
    return [
        f"{label}: {_direction(direction)} ({' + '.join(g['set'].unique())})"
        for label, direction, g in panels
    ]


# Names of the overall rows, next to the single functions.
SET_ROWS = {BBOB: "all BBOB", MA_BBOB: MA_BBOB}


# --------------------------------------------------------------------------- #
# training runs
# --------------------------------------------------------------------------- #


def plot_training(runs: list[Run], out_dir: str, name: str, fmt: str = "png", smooth: int = 10):
    """Per-update training metrics: raw (faint) and a ``smooth``-update rolling mean,
    one colour per run."""
    panels = [(k, t) for k, t in TRAINING_PANELS if any(k in r.history for r in runs)]
    if not panels:
        return None
    nrows, ncols, cells = _grid(len(panels))
    fig = figure(nrows, ncols, [t for _, t in panels], 380 * ncols + 80, 300 * nrows + 140)
    for (key, _), (row, col) in zip(panels, cells, strict=True):
        for i, run in enumerate(runs):
            h = run.history
            if key not in h:
                continue
            y = h[key].astype(float)
            c = series_color(i)
            fig.add_trace(
                go.Scatter(x=h["update"], y=y, mode="lines", showlegend=False, hoverinfo="skip",
                           line={"color": rgba(c, 0.25), "width": 1}),
                row=row, col=col,
            )  # fmt: skip
            fig.add_trace(
                go.Scatter(
                    x=h["update"],
                    y=y.rolling(smooth, min_periods=1).mean(),
                    mode="lines",
                    name=run.label,
                    legendgroup=run.label,
                    showlegend=(row, col) == (1, 1),
                    line={"color": c, "width": 2, "dash": series_dash(i)},
                ),
                row=row,
                col=col,
            )
        if key == "mean_return":
            _reference(fig, 0.0, row, col)
        fig.update_xaxes(title_text="update", row=row, col=col)
    reward_modes = sorted({c for r in runs for c in r.history.columns if c.startswith("reward/")})
    note = f"thin: per update; bold: {smooth}-update rolling mean"
    if reward_modes:
        note += " | reward parts logged: " + ", ".join(reward_modes)
    _note(fig, note)
    fig.update_layout(title={"text": "Training", "x": 0.01})
    return write(fig, out_dir, name, fmt)


def plot_eval_curves(runs: list[Run], out_dir: str, name: str, fmt: str = "png"):
    """Checkpoint evals over training: held-out solid, held-in dashed, one colour per
    run x direction."""
    series = [(r, d) for r in runs if not r.evals.empty for d in eval_directions(r)]
    metrics = [m for m in KEY_METRICS if any(m in set(r.evals["metric"]) for r, _ in series)]
    if not metrics:
        return None
    nrows, ncols, cells = _grid(len(metrics), ncols=2)
    titles = [EVAL_TITLES.get(m, m) for m in metrics]
    fig = figure(nrows, ncols, titles, 480 * ncols + 80, 300 * nrows + 140)
    multi_dir = any(len(eval_directions(r)) > 1 for r in runs)
    for m, (row, col) in zip(metrics, cells, strict=True):
        for i, (run, direction) in enumerate(series):
            label = run.label + (f" · {_direction(direction)}" if multi_dir else "")
            for split, dash, symbol in SPLIT_STYLE:
                w = eval_wide(run, split, direction)
                if w.empty or m not in w:
                    continue
                name_ = f"{label} ({split})"
                fig.add_trace(
                    go.Scatter(
                        x=w["update"], y=w[m], mode="lines+markers", name=name_,
                        legendgroup=name_, showlegend=(row, col) == (1, 1),
                        line={"color": series_color(i), "dash": dash, "width": 2},
                        marker={"symbol": symbol, "size": 6},
                    ),
                    row=row, col=col,
                )  # fmt: skip
        if m in REFERENCE:
            _reference(fig, REFERENCE[m], row, col)
        fig.update_xaxes(title_text="update", row=row, col=col)
    fig.update_layout(
        title={"text": "Checkpoint evals (solid: held-out, dashed: held-in)", "x": 0.01}
    )
    return write(fig, out_dir, name, fmt)


def _heatmap_height(n_rows: int) -> int:
    return 26 * n_rows + 190


def plot_by_function(run: Run, split: str, out_dir: str, name: str, fmt: str = "png"):
    """Heatmap, function x checkpoint, of the AOCC gain over the prior; one panel per
    direction. Blue = translated better than the prior."""
    e = run.evals
    e = e[(e["split"] == split) & e["metric"].str.match(r"by_fn/[^/]+/reward/relative$")]
    dirs = [d for d in eval_directions(run) if d != "mean" and d in set(e["direction"])]
    if e.empty or not dirs:
        return None
    e = e.assign(function=e["metric"].str.split("/").str[1])
    vmax = float(np.nanpercentile(np.abs(e["value"]), 98)) or 1e-6
    n_upd, n_fn = e["update"].nunique(), e["function"].nunique()
    fig = figure(
        1, len(dirs), [_direction(d) for d in dirs],
        max(420, 18 * n_upd + 220) * len(dirs), _heatmap_height(n_fn),
    )  # fmt: skip
    for col, direction in enumerate(dirs, start=1):
        t = e[e["direction"] == direction].pivot_table(
            index="function", columns="update", values="value"
        )
        fig.add_trace(
            go.Heatmap(
                z=t.to_numpy(), x=[str(u) for u in t.columns], y=list(t.index),
                colorscale=DIVERGING, zmid=0.0, zmin=-vmax, zmax=vmax,
                showscale=col == len(dirs),
                colorbar={"title": {"text": "AOCC gain<br>over prior"}},
                hovertemplate="%{y}, update %{x}: %{z:+.4f}<extra></extra>",
            ),
            row=1, col=col,
        )  # fmt: skip
        fig.update_xaxes(title_text="update", type="category", row=1, col=col)
        fig.update_yaxes(autorange="reversed", row=1, col=col)
    fig.update_layout(
        title={"text": f"{run.label}: gain over the prior by function ({split})", "x": 0.01}
    )
    return write(fig, out_dir, name, fmt)


# --------------------------------------------------------------------------- #
# eval episodes
# --------------------------------------------------------------------------- #


def plot_episode_gain(df: pd.DataFrame, summary: pd.DataFrame, out_dir: str, name: str,
                      fmt: str = "png"):  # fmt: skip
    """Per function: every episode's AOCC gain over the prior (dots) and the mean with
    its 95% CI (bar), coloured when the CI excludes zero. The overall rows are one per
    problem set: all BBOB functions, and the MA-BBOB mixtures."""
    if df.empty or "aocc_diff" not in df:
        return None
    panels = _panels(df, by_set=False)
    n_fn = df["function"].nunique() + 1
    fig = figure(1, len(panels), _panel_titles(panels), 460 * len(panels) + 60,
                 _heatmap_height(n_fn), shared_yaxes=True)  # fmt: skip
    rng = np.random.default_rng(0)
    for col, (label, direction, g) in enumerate(panels, start=1):
        s = summary[(summary["label"] == label) & (summary["direction"] == direction)]
        s = s.assign(function=s["function"].where(s["function"] != "all", s["set"].map(SET_ROWS)))
        order = list(s["function"])  # functions, then one row per set
        ypos = {f: len(order) - 1 - i for i, f in enumerate(order)}  # first on top
        y = g["function"].replace("mix", MA_BBOB).map(ypos) + rng.uniform(-0.18, 0.18, len(g))
        fig.add_trace(
            go.Scatter(
                x=g["aocc_diff"], y=y, mode="markers", showlegend=False,
                marker={"color": rgba(INK_SECONDARY, 0.35), "size": 5},
                customdata=g["problem_id"], hovertemplate="%{customdata}: %{x:+.4f}<extra></extra>",
            ),
            row=1, col=col,
        )  # fmt: skip
        for row in s.itertuples(index=False):
            ci, mean = row.ci95, row.reward_relative
            if np.isnan(ci):  # one problem: no CI, so never coloured as significant
                ci, c = 0.0, INK_SECONDARY
            else:
                c = GOOD if mean - ci > 0 else BAD if mean + ci < 0 else INK_SECONDARY
            fig.add_trace(
                go.Scatter(
                    x=[mean], y=[ypos[row.function]], mode="markers", showlegend=False,
                    error_x={"type": "data", "array": [ci], "color": c, "thickness": 2, "width": 0},
                    marker={"color": c, "size": 9, "line": {"color": SURFACE, "width": 1}},
                    hovertemplate=f"{row.function}: %{{x:+.4f}} ± {ci:.4f}<extra></extra>",
                ),
                row=1, col=col,
            )  # fmt: skip
        fig.add_vline(x=0.0, line={"color": INK_SECONDARY, "width": 1, "dash": "dash"},
                      row=1, col=col)  # fmt: skip
        fig.update_xaxes(title_text="AOCC translated - prior", row=1, col=col)
        fig.update_yaxes(tickvals=list(ypos.values()), ticktext=list(ypos), zeroline=False,
                         row=1, col=col)  # fmt: skip
    _note(fig, "dots: episodes; marker and bar: mean and 95% CI (blue / red: CI entirely "
          "above / below zero, gray: includes zero)")  # fmt: skip
    return write(fig, out_dir, name, fmt)


def plot_episode_outcomes(df: pd.DataFrame, out_dir: str, name: str, fmt: str = "png"):
    """Win / tie / loss shares of the translated hand-off against each baseline run,
    by AOCC."""
    baselines = [b for b in RUNS[1:] if f"aocc_{b}" in df]
    if df.empty or "aocc_translated" not in df or not baselines:
        return None
    panels = _panels(df)
    fig = figure(1, len(panels), _panel_titles(panels), 460 * len(panels) + 60,
                 48 * len(baselines) + 220, shared_yaxes=True)  # fmt: skip
    rows = [f"vs {b}" for b in baselines]
    for col, (_, _, g) in enumerate(panels, start=1):
        shares = {}
        for b in baselines:
            known = g[g[f"aocc_{b}"].notna()]
            shares[b] = outcome(known["aocc_translated"], known[f"aocc_{b}"]).value_counts(
                normalize=True
            )
        for kind, c in (("win", GOOD), ("tie", TIE), ("loss", BAD)):
            x = [float(shares[b].get(kind, 0.0)) for b in baselines]
            fig.add_trace(
                go.Bar(
                    x=x, y=rows, orientation="h", name=kind, legendgroup=kind,
                    showlegend=col == 1,
                    marker={"color": c, "line": {"color": SURFACE, "width": 2}},
                    text=[f"{kind} {v:.0%}" if v >= 0.08 else "" for v in x],
                    textposition="inside", insidetextanchor="middle", textangle=0,
                    textfont={"color": INK_PRIMARY if kind == "tie" else SURFACE},
                ),
                row=1, col=col,
            )  # fmt: skip
        fig.add_vline(x=0.5, line={"color": INK_SECONDARY, "width": 1, "dash": "dash"},
                      row=1, col=col)  # fmt: skip
        fig.update_xaxes(range=[0, 1], tickformat=".0%", title_text=f"share of {len(g)} episodes",
                         row=1, col=col)  # fmt: skip
        fig.update_yaxes(autorange="reversed", row=1, col=col)
    fig.update_layout(
        barmode="stack", title={"text": "Translated hand-off vs baselines (AOCC)", "x": 0.01}
    )
    return write(fig, out_dir, name, fmt)


def plot_episode_precision(df: pd.DataFrame, out_dir: str, name: str, fmt: str = "png"):
    """Distribution of the final log10 precision (best - optimum) per run; lower is
    better."""
    runs = [k for k in RUNS if f"best_{k}" in df]
    if df.empty or not runs or "optimum" not in df or not np.isfinite(df["optimum"]).any():
        return None
    panels = _panels(df)
    fig = figure(1, len(panels), _panel_titles(panels), 460 * len(panels) + 60, 420,
                 shared_yaxes=True)  # fmt: skip
    for col, (_, _, g) in enumerate(panels, start=1):
        g = g[np.isfinite(g["optimum"])]
        for i, k in enumerate(runs):
            c = COLORS.get(k, series_color(i))
            fig.add_trace(
                go.Box(
                    y=np.log10(np.maximum(g[f"best_{k}"] - g["optimum"], 1e-8)), name=k,
                    showlegend=False, boxpoints="all", jitter=0.4, pointpos=0,
                    marker={"color": rgba(c, 0.55), "size": 4},
                    line={"color": c}, fillcolor=rgba(c, 0.25),
                ),
                row=1, col=col,
            )  # fmt: skip
    fig.update_yaxes(title_text="log10(best - optimum), floor -8", row=1, col=1)
    fig.update_layout(title={"text": "Final precision by run (lower is better)", "x": 0.01})
    return write(fig, out_dir, name, fmt)


def plot_ert(summary: pd.DataFrame, out_dir: str, name: str, fmt: str = "png"):
    """ERT (FEs per dimension) and success rate against the precision target, over all
    episodes (``ert_summary``): each hand-off, and each optimizer alone (dashed)."""
    if summary.empty:
        return None
    panels = _panels(summary)
    runs = [k for k in RUNS if f"ert_{k}" in summary]
    titles = _panel_titles(panels) + [""] * len(panels)
    fig = figure(2, len(panels), titles, 460 * len(panels) + 60, 600,
                 shared_xaxes=True, shared_yaxes=True, vertical_spacing=0.08)  # fmt: skip
    targets = sorted(summary["target"].unique(), reverse=True)
    ticks = [f"{t:.0e}" for t in targets]
    for col, (_, _, g) in enumerate(panels, start=1):
        g = g.set_index("target").reindex(targets)
        for i, k in enumerate(runs):
            style = {
                "color": COLORS.get(k, series_color(i)),
                "dash": "dash" if k.endswith("_only") else "solid",
                "width": 2,
            }
            ert = g[f"ert_{k}"].replace(np.inf, np.nan)  # never reached: no point
            for row, y in ((1, ert), (2, g[f"success_{k}"])):
                fig.add_trace(
                    go.Scatter(x=ticks, y=y, mode="lines+markers", name=k, legendgroup=k,
                               showlegend=(row, col) == (1, 1), line=style),
                    row=row, col=col,
                )  # fmt: skip
        fig.update_yaxes(type="log", row=1, col=col)
        fig.update_yaxes(range=[-0.03, 1.03], row=2, col=col)
        fig.update_xaxes(title_text="precision target", row=2, col=col)
    fig.update_yaxes(title_text="ERT (FEs / dimension)", row=1, col=1)
    fig.update_yaxes(title_text="success rate", row=2, col=1)
    fig.update_layout(
        title={"text": "Expected running time (lower is better; dashed: no switch)", "x": 0.01}
    )
    return write(fig, out_dir, name, fmt)


def plot_ert_by_function(table: pd.DataFrame, out_dir: str, name: str, fmt: str = "png"):
    """Heatmap, function x target, of the ERT speedup over the prior (``ert_table`` by
    function). Blue = translated is faster."""
    if table.empty:
        return None
    panels = _panels(table, by_set=False)
    targets = sorted(table["target"].unique(), reverse=True)
    n_fn = table["function"].nunique()
    fig = figure(1, len(panels), _panel_titles(panels), 520 * len(panels) + 80,
                 _heatmap_height(n_fn))  # fmt: skip
    for col, (_, _, g) in enumerate(panels, start=1):
        t = g.pivot(index="function", columns="target", values="speedup_vs_prior")
        t = t.reindex(columns=targets).sort_index()
        v = t.to_numpy(float)
        with np.errstate(divide="ignore"):
            z = np.clip(np.log2(v), -2, 2)  # only one succeeded: +-inf, at the scale's ends
        text = np.where(
            np.isnan(v), "", np.where(np.isinf(v), "only T", np.where(v == 0, "only P", ""))
        )
        text = np.where(text == "", np.char.mod("%.2f", np.nan_to_num(v)), text)
        text = np.where(np.isnan(v), "", text)
        fig.add_trace(
            go.Heatmap(
                z=z, x=[f"{x:.0e}" for x in targets], y=list(t.index), text=text,
                texttemplate="%{text}", colorscale=DIVERGING, zmid=0.0, zmin=-2, zmax=2,
                showscale=col == len(panels),
                colorbar={"title": {"text": "ERT prior /<br>translated"},
                          "tickvals": [-2, -1, 0, 1, 2],
                          "ticktext": ["≤1/4", "1/2", "1", "2", "≥4"]},
                hovertemplate="%{y}, target %{x}: %{text}<extra></extra>",
            ),
            row=1, col=col,
        )  # fmt: skip
        fig.update_xaxes(
            title_text="precision target (T / P: only translated / prior reached it)",
            type="category", row=1, col=col,
        )  # fmt: skip
        fig.update_yaxes(autorange="reversed", row=1, col=col)
    return write(fig, out_dir, name, fmt)
