"""Shared by the behaviour analysis and its figures: the hand-off names, the
post-switch curve grid, and the figure style (palette, layout, output)."""

from __future__ import annotations

import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots

HANDOFFS = ("translated", "prior", "lossy", "cold")
REFERENCES = ("source_only", "target_only")  # one optimizer alone, no switch
# Figure style. Categorical hues in a fixed order (validated for colour-vision
# deficiency as adjacent series: translated, prior, lossy, cold), so a hand-off
# keeps its colour in every figure.
COLORS = {"translated": "#257de0", "prior": "#f47230", "lossy": "#00b894", "cold": "#f2a600"}
COLORS |= {"source_only": "#7a4fc9", "target_only": "#4a4f57"}  # drawn dashed
DIVERGING = [[0.0, "#ec4647"], [0.5, "#efefef"], [1.0, "#257de0"]]  # red <- tie -> blue
ORDINAL_BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # light = low
NEUTRAL = "#9c9c9c"  # a reference distribution, not a hand-off
TREND = "#191919"  # summary line drawn over a point cloud
SURFACE, GRIDLINE, AXIS = "#ffffff", "#e7e7e7", "#c2c2c2"
INK_PRIMARY, INK_SECONDARY = "#191919", "#666666"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
GRID = 200  # points on the normalized post-switch budget axis [0, 1]


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def figure(rows: int, cols: int, titles: list[str], width: int, height: int) -> go.Figure:
    """A subplot grid in the house style: white surface, hairline grid, recessive
    axes, primary-ink titles, secondary-ink ticks."""
    fig = make_subplots(
        rows=rows, cols=cols, subplot_titles=titles, horizontal_spacing=0.09, vertical_spacing=0.14
    )
    fig.update_layout(
        width=width,
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": FONT, "size": 12, "color": INK_SECONDARY},
        legend={"orientation": "h", "y": 1.08, "x": 0, "font": {"color": INK_PRIMARY}},
        margin={"l": 70, "r": 40, "t": 90, "b": 60},
        hoverlabel={"font": {"family": FONT}},
    )
    fig.update_annotations(font={"size": 14, "color": INK_PRIMARY})  # subplot titles
    axis = {
        "gridcolor": GRIDLINE,
        "linecolor": AXIS,
        "zerolinecolor": AXIS,
        "showline": True,
        "ticks": "outside",
        "tickcolor": AXIS,
        "title_font": {"color": INK_SECONDARY},
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def write(fig: go.Figure, out_dir: str, name: str) -> None:
    """Interactive HTML always (plotly.js written once next to it, so it works
    offline); a static PNG too when kaleido can render one."""
    html = os.path.join(out_dir, f"{name}.html")
    fig.write_html(html, include_plotlyjs="directory")
    print(f"wrote {html}")
    try:
        png = os.path.join(out_dir, f"{name}.png")
        fig.write_image(png, scale=2)
        print(f"wrote {png}")
    except Exception as exc:  # kaleido missing, or no Chrome for it to drive
        first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        print(f"[png skipped for {name}: {type(exc).__name__} {first} -- see plotly_get_chrome]")


def hline(fig: go.Figure, y: float, row: int, col: int) -> None:
    fig.add_hline(y=y, line={"color": INK_PRIMARY, "width": 1}, row=row, col=col)
