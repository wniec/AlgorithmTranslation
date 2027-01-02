"""The figure style every analysis figure shares (palette, layout, output), and the
post-switch curve grid of the behaviour analysis.

Colors: categorical series take the fixed slot order of ``SERIES`` (never cycled; past
eight a series repeats with another dash); a hand-off keeps its colour in every figure
(``COLORS``); polarity (translated better / worse) uses the blue <-> red ``DIVERGING``
pair with a gray midpoint. Identity is never colour alone: every multi-series figure has
a legend or labels."""

from __future__ import annotations

import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Categorical hues in a fixed order (validated for colour-vision deficiency as adjacent
# series).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DASHES = ["solid", "dot", "dashdot"]
COLORS = dict(zip(("translated", "prior", "population", "cold"), SERIES, strict=False))
COLORS |= {"source_only": "#7a4fc9", "target_only": "#4a4f57"}  # drawn dashed
GOOD, TIE, BAD = "#257de0", "#c8c8c8", "#ec4647"  # translated better / tie / worse
DIVERGING = [[0.0, BAD], [0.5, "#efefef"], [1.0, GOOD]]  # red <- tie -> blue
ORDINAL_BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # light = low
NEUTRAL = "#9c9c9c"  # a reference distribution, not a hand-off
TREND = "#191919"  # summary line drawn over a point cloud
SURFACE, GRIDLINE, AXIS = "#ffffff", "#e7e7e7", "#c2c2c2"
INK_PRIMARY, INK_SECONDARY = "#191919", "#666666"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
GRID = 200  # points on the normalized post-switch budget axis [0, 1]


def series_color(i: int) -> str:
    """Slot ``i`` of the categorical order."""
    return SERIES[i % len(SERIES)]


def series_dash(i: int) -> str:
    """The dash of slot ``i``: solid for the first eight, then the next style."""
    return DASHES[(i // len(SERIES)) % len(DASHES)]


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def figure(
    rows: int, cols: int, titles: list[str], width: int, height: int, **grid
) -> go.Figure:
    """A subplot grid in the house style: white surface, hairline grid, recessive
    axes, primary-ink titles, secondary-ink ticks. ``grid``: more ``make_subplots``
    options (shared axes, spacing)."""
    grid = {"horizontal_spacing": 0.09, "vertical_spacing": 0.14, **grid}
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, **grid)
    fig.update_layout(
        width=width,
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": FONT, "size": 12, "color": INK_SECONDARY},
        # From the top edge: the figure title, the legend, then the panel titles.
        title={"x": 0.01, "y": 1 - 24 / height, "yanchor": "middle"},
        legend={
            "orientation": "h",
            "x": 0,
            "yref": "container",
            "y": 1 - 42 / height,
            "yanchor": "top",
            "font": {"color": INK_PRIMARY},
        },
        margin={"l": 70, "r": 40, "t": 110, "b": 60},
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


def write(fig: go.Figure, out_dir: str, name: str, fmt: str = "png") -> str:
    """Interactive HTML always (plotly.js written once next to it, so it works
    offline); a static ``fmt`` file (png, pdf or svg) too when kaleido can render one.
    Returns the static file's path, or the HTML's when there is none."""
    html = os.path.join(out_dir, f"{name}.html")
    fig.write_html(html, include_plotlyjs="directory")
    print(f"wrote {html}")
    path = os.path.join(out_dir, f"{name}.{fmt}")
    try:
        fig.write_image(path, scale=2 if fmt == "png" else 1)
    except Exception as exc:  # no Chrome for kaleido to drive
        first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        print(f"[{fmt} skipped for {name}: {type(exc).__name__} {first}; run plotly_get_chrome]")
        return html
    print(f"wrote {path}")
    return path


def hline(fig: go.Figure, y: float, row: int, col: int) -> None:
    fig.add_hline(y=y, line={"color": INK_PRIMARY, "width": 1}, row=row, col=col)
