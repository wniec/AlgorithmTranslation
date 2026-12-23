"""The AOCC gain of each hand-off step by dimension, one panel per target group.

Reads the per-episode CSVs written by the post-training evaluation and plots, per
source-target pair and dimension, the mean gain of a step with its 95 % interval
over held-out functions (the same numbers as the report of ``compare_variants``):

* ``learning``: learned correction - computed warm start,
* ``warm_start``: computed warm start - points only,
* ``points``: points only - fresh target.

One row per step, one column per target group. Writes an interactive HTML file
and, when kaleido finds Chrome (``uv run --group analysis plotly_get_chrome``),
a static PDF/PNG/SVG for the paper.

    uv run python -m algorithm_translation.analysis.plot_learning_by_dim \
        --out paper/images/learning_by_dim.pdf
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from algorithm_translation.analysis.common import (
    AXIS,
    FONT,
    GRIDLINE,
    INK_PRIMARY,
    INK_SECONDARY,
    SURFACE,
    rgba,
)
from algorithm_translation.analysis.compare_variants import gain_sources, load

NAMES = {"MADDE": "MadDE", "SPSO": "PSO", "UMDA": "UMDA", "CMAES": "CMA-ES", "AMALGAM": "AMaLGaM"}
# Colour and marker follow the source, so a source looks the same in every panel.
SOURCE_STYLE = {
    "MADDE": ("#257de0", "circle"),
    "SPSO": ("#f47230", "square"),
    "UMDA": ("#00b894", "triangle-up"),
    "CMAES": ("#7a4fc9", "diamond"),
}
GROUPS = {
    "CMA-ES target": ["MADDE->CMAES", "SPSO->CMAES", "UMDA->CMAES"],
    "Other targets": ["CMAES->AMALGAM", "MADDE->AMALGAM", "SPSO->MADDE"],
}
STEP_LABELS = {
    "learning": "gain from learning",
    "warm_start": "gain from warm start",
    "points": "gain from points",
}
DIMS = [2, 3, 5, 10, 20]
LEGEND_PX = 78  # room under the plots for the x-axis title and the legends (three entries each)
LEGEND_GAP_PX = 50  # from the bottom of the plots to the legends, below the x-axis title


def label(pair: str) -> str:
    src, tgt = pair.split("->")
    return f"{NAMES.get(src, src)} → {NAMES.get(tgt, tgt)}"


def by_dim(csvs: list[str]) -> pd.DataFrame:
    """Each step's gain and interval per pair and dimension, on the BBOB problems (the
    interval is over functions, which mixtures do not have)."""
    table = gain_sources(load(csvs), by=("dim",))
    return table[table["set"] == "BBOB"]


def plot(table: pd.DataFrame, steps: list[str], width: int, height: int) -> go.Figure:
    groups = {k: [p for p in v if p in set(table.pair)] for k, v in GROUPS.items()}
    groups = {k: v for k, v in groups.items() if v}
    fig = make_subplots(
        rows=len(steps),
        cols=len(groups),
        shared_yaxes=True,
        shared_xaxes=True,
        subplot_titles=list(groups) + [""] * (len(groups) * (len(steps) - 1)),
        horizontal_spacing=0.04,
        vertical_spacing=0.07,
    )
    n = max(len(v) for v in groups.values())
    for col, pairs in enumerate(groups.values(), start=1):
        for k, pair in enumerate(pairs):
            color, symbol = SOURCE_STYLE.get(pair.split("->")[0], (INK_SECONDARY, "circle"))
            s = table[table.pair == pair].sort_values("dim")
            # Nudge the pairs apart on the log axis so the intervals do not overlap.
            x = s.dim * (1 + 0.045 * (k - (n - 1) / 2))
            for row, step in enumerate(steps, start=1):
                lo, hi = s[f"{step}_lo"], s[f"{step}_hi"]
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=s[step],
                        mode="lines+markers",
                        name=label(pair),
                        legendgroup=pair,
                        legend="legend" if col == 1 else f"legend{col}",
                        showlegend=row == 1,
                        line={"color": color, "width": 2},
                        marker={"color": color, "symbol": symbol, "size": 7,
                                "line": {"color": SURFACE, "width": 1}},
                        error_y={"type": "data", "symmetric": False, "array": hi - s[step],
                                 "arrayminus": s[step] - lo, "color": rgba(color, 0.55),
                                 "thickness": 1.2, "width": 0},
                        customdata=list(zip(s.dim, lo, hi, s.functions, strict=True)),
                        hovertemplate=(
                            f"<b>{label(pair)}</b><br>D = %{{customdata[0]}}<br>"
                            f"{STEP_LABELS[step]}: %{{y:+.4f}}<br>"
                            "95% interval: [%{customdata[1]:+.4f}, %{customdata[2]:+.4f}]"
                            "<br>functions: %{customdata[3]}<extra></extra>"
                        ),
                    ),
                    row=row,
                    col=col,
                )
    for row, step in enumerate(steps, start=1):
        lo, hi = min(table[f"{step}_lo"].min(), 0.0), max(table[f"{step}_hi"].max(), 0.0)
        pad = 0.06 * (hi - lo)
        for col in range(1, len(groups) + 1):
            fig.add_hline(y=0, line={"color": INK_SECONDARY, "width": 1}, row=row, col=col)
            fig.update_yaxes(range=[lo - pad, hi + pad], row=row, col=col)
        fig.update_yaxes(title_text=STEP_LABELS[step], row=row, col=1)
    fig.update_xaxes(
        type="log", tickvals=DIMS, ticktext=[str(d) for d in DIMS],
        range=[0.22, 1.39], showgrid=True, gridcolor=GRIDLINE,
        linecolor=AXIS, ticks="outside", tickcolor=AXIS,
    )
    for col in range(1, len(groups) + 1):
        fig.update_xaxes(title_text="dimension D", row=len(steps), col=col)
    fig.update_yaxes(
        showgrid=True, gridcolor=GRIDLINE, zeroline=False,
        linecolor=AXIS, ticks="outside", tickcolor=AXIS, tickformat=".2f",
    )
    fig.update_layout(
        width=width,
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": FONT, "size": 11, "color": INK_SECONDARY},
        margin={"l": 55, "r": 8, "t": 24, "b": 8 + LEGEND_PX},
        hoverlabel={"font": {"family": FONT}},
    )
    fig.update_annotations(font={"size": 12, "color": INK_PRIMARY})
    # One legend under each column, listing that column's pairs.
    for col in range(1, len(groups) + 1):
        domain = fig.get_subplot(len(steps), col).xaxis.domain
        fig.update_layout({"legend" if col == 1 else f"legend{col}": {
            "x": domain[0], "xanchor": "left", "y": -LEGEND_GAP_PX / (height - 32 - LEGEND_PX),
            "yanchor": "top", "orientation": "v", "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": INK_PRIMARY, "size": 10}, "itemwidth": 30, "tracegroupgap": 0,
        }})
    return fig


def write(fig: go.Figure, out: Path) -> None:
    """HTML always; the static file asked for when kaleido can render it."""
    out.parent.mkdir(parents=True, exist_ok=True)
    html = out.with_suffix(".html")
    fig.write_html(html, include_plotlyjs="cdn")
    print(f"wrote {html}")
    if out.suffix == ".html":
        return
    try:
        fig.write_image(out, scale=1 if out.suffix in (".pdf", ".svg") else 3)
        print(f"wrote {out}")
    except Exception as exc:  # kaleido missing, or no Chrome for it to drive
        first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        print(f"[{out.name} skipped: {type(exc).__name__} {first}]")
        print("  run `uv run --group analysis plotly_get_chrome` once, then rerun")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", nargs="+", default=None,
                    help="per-episode CSVs (default: results/post_training/csv/*.csv)")
    ap.add_argument("--steps", nargs="+", default=["learning"], choices=list(STEP_LABELS),
                    help="one row per step (default: learning)")
    ap.add_argument("--width", type=int, default=420)
    ap.add_argument("--height", type=int, default=None,
                    help="default: 200 per row plus the legends")
    ap.add_argument("--out", default="paper/images/learning_by_dim.pdf",
                    help=".pdf/.png/.svg (an .html is written next to it) or .html")
    args = ap.parse_args()

    csvs = args.csv or sorted(glob.glob("results/post_training/csv/*.csv"))
    if not csvs:
        raise SystemExit("no CSVs found; pass --csv")
    table = by_dim(csvs)
    height = args.height or 200 * len(args.steps) + 32 + LEGEND_PX
    write(plot(table, args.steps, args.width, height), Path(args.out))
    cols = ["pair", "dim", *[c for s in args.steps for c in (s, f"{s}_lo", f"{s}_hi")]]
    print(table[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
