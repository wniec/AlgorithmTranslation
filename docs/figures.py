"""Draw the figures of the README and of ``docs/``: ``uv run python docs/figures.py``.

``corrections.png`` applies the project's own covariance residuals. The other two are
schematic: their curves and rewards are illustrations, not results. Static export
needs kaleido's Chrome (``uv run plotly_get_chrome`` once).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch

from algorithm_translation.models.prior.residual import apply_factor

OUT = Path(__file__).parent / "images"
BLUE, ORANGE, GREEN = "#1f5fa8", "#c5500f", "#1d7f5a"
INK, GREY, PALE = "#222222", "#8a8f9c", "#c9cdd6"
FONT = {"family": "Times New Roman, Liberation Serif, STIXGeneral, serif", "size": 16, "color": INK}

LANDSCAPE = np.array([[1.0, 0.62], [0.62, 0.8]])
OPTIMUM = np.array([0.75, 0.7])
LIMIT = 2.0  # half-width of a landscape panel


def ellipse(mean, cov, scale=1.0, n=120) -> tuple[np.ndarray, np.ndarray]:
    """The points of the ``scale``-sigma ellipse of ``N(mean, cov)``."""
    val, vec = np.linalg.eigh(np.asarray(cov))
    t = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(t), np.sin(t)])
    pts = (vec * (scale * np.sqrt(val))) @ circle + np.asarray(mean)[:, None]
    return pts[0], pts[1]


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[:2], 16)},{int(h[2:4], 16)},{int(h[4:], 16)},{alpha})"


class Canvas:
    """A figure drawn in its own data coordinates, ``width`` x ``height`` units."""

    def __init__(self, width: float, height: float, px_per_unit: float = 80):
        self.fig = go.Figure()
        self.fig.update_layout(
            width=width * px_per_unit,
            height=height * px_per_unit,
            margin={"l": 0, "r": 0, "t": 0, "b": 0},
            paper_bgcolor="white",
            plot_bgcolor="white",
            showlegend=False,
            font=FONT,
        )
        self.fig.update_xaxes(range=[0, width], visible=False)
        self.fig.update_yaxes(range=[0, height], visible=False, scaleanchor="x", scaleratio=1)

    def line(self, x, y, color=INK, width=2.0, dash="solid", fill=None):
        self.fig.add_trace(
            go.Scatter(
                x=x, y=y, mode="lines", hoverinfo="skip", line={"color": color, "width": width,
                "dash": dash}, fill="toself" if fill else None, fillcolor=fill,
            )
        )  # fmt: skip

    def text(self, x, y, text, size=16, color=INK, bold=False, anchor="center"):
        self.fig.add_annotation(
            x=x, y=y, text=f"<b>{text}</b>" if bold else text, showarrow=False,
            xanchor=anchor, font={"size": size, "color": color},
        )  # fmt: skip

    def arrow(self, start, stop, color=INK, dash=False):
        if dash:
            self.line([start[0], stop[0]], [start[1], stop[1]], color, 2, "dash")
            start = (stop[0] + 0.1 * (start[0] - stop[0]), stop[1] + 0.1 * (start[1] - stop[1]))
        self.fig.add_annotation(
            x=stop[0], y=stop[1], ax=start[0], ay=start[1], xref="x", yref="y", axref="x",
            ayref="y", showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2,
            arrowcolor=color, text="",
        )  # fmt: skip

    def box(self, x0, y0, x1, y1, color=GREY, fill="white", width=1.5):
        self.fig.add_shape(
            type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line={"color": color, "width": width},
            fillcolor=fill, layer="below",
        )  # fmt: skip

    def panel(self, x, y, size) -> callable:
        """A landscape panel with its lower-left corner at ``(x, y)``: draws the
        landscape and returns the map from panel to canvas coordinates."""

        def place(px, py):
            k = size / (2 * LIMIT)
            return x + (np.asarray(px) + LIMIT) * k, y + (np.asarray(py) + LIMIT) * k

        self.box(x, y, x + size, y + size)
        for r in (0.4, 0.85, 1.4, 2.1, 2.9, 3.8):
            ex, ey = ellipse(OPTIMUM, LANDSCAPE, r)
            keep = (np.abs(ex) <= LIMIT) & (np.abs(ey) <= LIMIT)
            ex, ey = np.where(keep, ex, np.nan), np.where(keep, ey, np.nan)
            self.line(*place(ex, ey), PALE, 1.2)
        sx, sy = place([OPTIMUM[0]], [OPTIMUM[1]])
        self.fig.add_trace(
            go.Scatter(x=sx, y=sy, mode="markers", hoverinfo="skip",
                       marker={"symbol": "star", "size": 13, "color": INK})
        )  # fmt: skip
        return place

    def save(self, name: str):
        self.fig.write_image(OUT / name, scale=2.5)
        print(f"wrote {OUT / name}")


def corrections():
    c = np.array([[0.36, 0.30], [0.30, 0.52]])
    cov = torch.tensor(c)[None]
    scale2 = torch.tensor([np.trace(c) / 2])
    long_axis = np.linalg.eigh(c)[1][:, -1]

    def correct(columns, kind):
        factor = torch.tensor(np.array(columns, dtype=float).T).reshape(1, 2, -1)
        return apply_factor(cov, factor, scale2, kind)[0].numpy()

    # reshape: the first column stretches, the second (negative sign) narrows.
    zero = [0.0, 0.0]
    panels = [
        ("Low-rank (default)", "C + τ²FFᵀ: can only widen", correct([[0.8, -0.5]], "widen")),
        ("Reshape, + column", "long axis stretched", correct([0.8 * long_axis, zero], "reshape")),
        (
            "Reshape, \u2212 column",
            "long axis narrowed",
            correct([zero, 1.1 * long_axis], "reshape"),
        ),
    ]
    canvas = Canvas(12.0, 5.0)
    for i, (title, note, new) in enumerate(panels):
        x0 = 0.3 + 4.0 * i
        place = canvas.panel(x0, 1.2, 3.4)
        canvas.line(*place(*ellipse((0, 0), new, 1.5)), ORANGE, 2.6, fill=rgba(ORANGE, 0.12))
        canvas.line(*place(*ellipse((0, 0), c, 1.5)), BLUE, 2, "dash")
        canvas.text(x0 + 1.7, 4.85, title, size=17, bold=True)
        canvas.text(x0 + 1.7, 0.9, note, size=15)
    canvas.line([3.0, 3.6], [0.3, 0.3], BLUE, 2, "dash")
    canvas.text(3.7, 0.3, "computed warm start", anchor="left")
    canvas.line([6.5, 7.1], [0.3, 0.3], ORANGE, 2.6)
    canvas.text(7.2, 0.3, "after the correction", anchor="left")
    canvas.save("corrections.png")


def handoffs():
    switch = 0.36
    rows = [
        ("translated", "computed warm start + network", BLUE, ORANGE),
        ("prior", "computed warm start only", BLUE, ORANGE),
        ("population", "only the shared population", BLUE, ORANGE),
        ("cold", "target starts from scratch", BLUE, ORANGE),
        ("source_only", "no switch", BLUE, BLUE),
        ("target_only", "target from the first evaluation", ORANGE, ORANGE),
    ]
    # Budget axis: [0, 1] drawn over canvas x in [2.2, 8.2].
    x0, w = 2.2, 6.0
    canvas = Canvas(12.0, 5.2)
    for i, (name, note, before, after) in enumerate(rows):
        y = 4.2 - 0.62 * i - (0.3 if i > 3 else 0)
        for left, right, color in ((0, switch, before), (switch, 1, after)):
            canvas.box(x0 + w * left, y - 0.2, x0 + w * right, y + 0.2, color, rgba(color, 0.85), 0)
        canvas.text(x0 - 0.12, y, name, bold=True, anchor="right")
        canvas.text(x0 + w + 0.12, y, note, anchor="left")
    xs = x0 + w * switch
    canvas.line([xs, xs], [0.75, 4.55], INK, 1.6, "dash")
    canvas.text(xs, 4.85, "switch at t<sub>s</sub>")
    canvas.text(x0, 4.85, "source optimizer", color=BLUE, bold=True, anchor="left")
    canvas.text(x0 + 0.72 * w, 4.85, "target optimizer", color=ORANGE, bold=True, anchor="left")
    canvas.arrow((x0, 0.5), (x0 + w, 0.5))
    canvas.text(x0 + w / 2, 0.2, "evaluation budget")
    canvas.save("handoffs.png")


def training():
    canvas = Canvas(13.0, 5.6)
    rng = np.random.default_rng(3)
    prior_mean, prior_cov = np.array([-0.45, -0.4]), np.array([[0.13, 0.12], [0.12, 0.26]])

    def heading(x, text):
        canvas.text(x, 5.25, text, size=17, bold=True)

    heading(1.25, "One switch state")
    place = canvas.panel(0.35, 2.05, 1.8)
    pts = rng.multivariate_normal((-0.6, -0.6), prior_cov * 1.6, 14)
    pts = pts[(np.abs(pts) < LIMIT).all(axis=1)]  # inside the panel
    sx, sy = place(pts[:, 0], pts[:, 1])
    canvas.fig.add_trace(
        go.Scatter(x=sx, y=sy, mode="markers", hoverinfo="skip",
                   marker={"color": BLUE, "size": 6})
    )  # fmt: skip
    canvas.text(1.25, 1.75, "state <i>s</i>")

    canvas.box(2.85, 2.3, 4.55, 3.6, GREEN, "#e8f1ed", 2.2)
    canvas.text(3.7, 3.14, "Network", size=17, bold=True)
    canvas.text(3.7, 2.72, "policy π<sub>θ</sub>(a | s)")
    canvas.arrow((2.15, 2.95), (2.85, 2.95))

    heading(6.05, "A group of corrections")
    heading(8.75, "Target runs")
    heading(11.45, "Reward vs. group mean")
    rewards = [0.95, 0.3, -0.5, -0.75]
    shapes = [
        ([0.15, 0.15], [[0.42, 0.30], [0.30, 0.42]]),
        ([-0.15, -0.3], [[0.36, 0.14], [0.14, 0.24]]),
        ([-0.6, -0.1], [[0.10, 0.02], [0.02, 0.30]]),
        ([-0.7, -0.75], [[0.07, 0.03], [0.03, 0.06]]),
    ]
    mean_x = 11.45
    for k, (reward, (mean, cov)) in enumerate(zip(rewards, shapes, strict=True)):
        y = 4.0 - 1.07 * k
        place = canvas.panel(5.55, y, 1.0)
        canvas.line(*place(*ellipse(prior_mean, prior_cov, 1.4)), BLUE, 1.4, "3px,2px")
        canvas.line(*place(*ellipse(mean, cov, 1.4)), ORANGE, 2, fill=rgba(ORANGE, 0.15))
        mid = y + 0.5
        canvas.arrow((4.55, 2.95), (5.55, mid))
        canvas.text(6.72, mid, f"a<sub>{k + 1}</sub>" if k < 3 else "a<sub>G</sub>", size=17)
        canvas.arrow((7.1, mid), (7.75, mid))
        t = np.linspace(0, 1, 60)
        floor = 0.42 - 0.36 * (reward + 0.8) / 1.75
        canvas.line(7.95 + 1.6 * t, y + 0.12 + 0.76 * (floor + (1 - floor) * np.exp(-4 * t)),
                    ORANGE, 2.2)  # fmt: skip
        canvas.line([7.95, 7.95, 9.6], [y + 0.92, y + 0.08, y + 0.08], GREY, 1.2)
        canvas.arrow((9.7, mid), (10.2, mid))
        color = GREEN if reward > 0 else GREY
        canvas.box(mean_x, mid - 0.21, mean_x + reward, mid + 0.21, color, color, 0)
        canvas.text(
            mean_x + reward + (0.1 if reward > 0 else -0.1), mid, "+" if reward > 0 else "\u2212",
            size=20, color=color, anchor="left" if reward > 0 else "right",
        )  # fmt: skip
    canvas.line([mean_x, mean_x], [0.85, 4.95], INK, 1.5, "dash")
    canvas.line([mean_x, mean_x, 3.7], [0.72, 0.32, 0.32], GREEN, 2, "dash")
    canvas.arrow((3.7, 0.32), (3.7, 2.3), GREEN, dash=True)
    canvas.text(7.6, 0.55, "make corrections that beat the group mean more likely", color=GREEN)
    canvas.save("training.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    corrections()
    handoffs()
    training()
