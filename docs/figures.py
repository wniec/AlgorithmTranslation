"""Draw the figures of the README and of ``docs/``: ``uv run python docs/figures.py``.

``corrections.png`` applies the project's own covariance residuals. The other two are
schematic: their curves and rewards are illustrations, not results.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

from algorithm_translation.models.prior.residual import EigenFrame, apply_factor, apply_spectral

OUT = Path(__file__).parent / "images"
BLUE, ORANGE, GREEN = "#1f5fa8", "#c5500f", "#1d7f5a"
INK, GREY, PALE = "#222222", "#8a8f9c", "#c9cdd6"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 13,
        "text.color": INK,
        "savefig.dpi": 200,
        "savefig.facecolor": "white",
    }
)

LANDSCAPE = np.array([[1.0, 0.62], [0.62, 0.8]])
OPTIMUM = np.array([0.75, 0.7])


def ellipse(ax, mean, cov, scale=1.0, **style):
    val, vec = np.linalg.eigh(np.asarray(cov))
    angle = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    width, height = 2 * scale * np.sqrt(val[::-1])
    ax.add_patch(Ellipse(mean, width, height, angle=angle, **style))


def landscape(ax, limit=2.0):
    for r in (0.4, 0.85, 1.4, 2.1, 2.9, 3.8):
        ellipse(ax, OPTIMUM, LANDSCAPE, r, fill=False, ec=PALE, lw=1.1)
    ax.plot(*OPTIMUM, marker="*", ms=11, color=INK, mec="none", zorder=5)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xticks=[], yticks=[], aspect="equal")
    for spine in ax.spines.values():
        spine.set(color=GREY, lw=1.3)


def corrections():
    c = np.array([[0.36, 0.30], [0.30, 0.52]])
    cov = torch.tensor(c)[None]
    frame = EigenFrame.of(cov)
    scale2 = torch.tensor([np.trace(c) / 2])

    def widen(f):
        factor = torch.tensor(f, dtype=cov.dtype).reshape(1, 2, 1)
        return apply_factor(cov, factor, scale2)[0].numpy()

    def spectral(a, m):
        return apply_spectral(cov, torch.tensor([a, m], dtype=cov.dtype).T[None], frame)[0].numpy()

    zero = [0.0, 0.0]  # axes are in ascending order of variance
    panels = [
        ("Low-rank (default)", r"$C+\tau^2FF^\top$: can only widen", widen([0.8, -0.5])),
        ("Spectral, $a>0$", "long axis stretched", spectral([0.0, 0.8], zero)),
        ("Spectral, $a<0$", "long axis narrowed", spectral([0.0, -1.2], zero)),
        ("Spectral, $m$", "coordinates scaled: axes rotate", spectral(zero, [1.0, -1.0])),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.15))
    for ax, (title, note, new) in zip(axes, panels, strict=True):
        landscape(ax)
        ellipse(ax, (0, 0), new, 1.5, fc=ORANGE + "1f", ec=ORANGE, lw=2.6)
        ellipse(ax, (0, 0), c, 1.5, fill=False, ec=BLUE, lw=2, ls=(0, (4, 2.5)))
        ax.set_title(title, weight="bold", fontsize=14)
        ax.set_xlabel(note, color=INK, fontsize=12.5, labelpad=7)
    fig.tight_layout(w_pad=1.5, rect=(0, 0.1, 1, 1))
    handles = [
        plt.Line2D([], [], color=BLUE, lw=2, ls=(0, (4, 2.5)), label="computed warm start"),
        plt.Line2D([], [], color=ORANGE, lw=2.6, label="after the correction"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.savefig(OUT / "corrections.png")


def handoffs():
    switch, end = 0.36, 1.0
    rows = [
        ("translated", "computed warm start + network", BLUE, ORANGE),
        ("prior", "computed warm start only", BLUE, ORANGE),
        ("population", "only the shared population", BLUE, ORANGE),
        ("cold", "target starts from scratch", BLUE, ORANGE),
        ("source_only", "no switch", BLUE, BLUE),
        ("target_only", "target from the first evaluation", ORANGE, ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.0))
    for i, (name, note, before, after) in enumerate(rows):
        y = -i - (0.35 if i > 3 else 0)
        ax.barh(y, switch, 0.56, color=before, alpha=0.85)
        ax.barh(y, end - switch, 0.56, left=switch, color=after, alpha=0.85)
        ax.text(-0.02, y, name, ha="right", va="center", weight="bold")
        ax.text(1.02, y, note, ha="left", va="center")
    ax.plot([switch, switch], [-5.75, 0.55], color=INK, lw=1.6, ls=(0, (4, 3)))
    ax.text(switch, 0.68, r"switch at $t_s$", ha="center", va="bottom")
    ax.annotate(
        "",
        (end, -6.05),
        (0, -6.05),
        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.4, "shrinkA": 0, "shrinkB": 0},
    )
    ax.text(0.5, -6.2, "evaluation budget", ha="center", va="top")
    for x, color, label in ((0.0, BLUE, "source optimizer"), (0.72, ORANGE, "target optimizer")):
        ax.text(x, 0.68, label, color=color, weight="bold", va="bottom")
    ax.set(xlim=(-0.2, 1.42), ylim=(-6.75, 1.2))
    ax.axis("off")
    fig.savefig(OUT / "handoffs.png", bbox_inches="tight", pad_inches=0.12)


def training():
    fig = plt.figure(figsize=(13, 5.6))
    canvas = fig.add_axes((0, 0, 1, 1))
    canvas.set(xlim=(0, 13), ylim=(0, 5.6))
    canvas.axis("off")

    def arrow(start, stop, color=INK, **style):
        canvas.add_patch(
            FancyArrowPatch(
                start, stop, arrowstyle="-|>", mutation_scale=17, lw=1.9, color=color,
                shrinkA=0, shrinkB=0, **style,
            )
        )  # fmt: skip

    def panel(x, y, size):
        ax = fig.add_axes((x / 13, y / 5.6, size / 13, size / 5.6))
        landscape(ax)
        return ax

    def heading(x, text):
        canvas.text(x, 5.25, text, ha="center", va="center", weight="bold", fontsize=15)

    rng = np.random.default_rng(3)
    prior_mean, prior_cov = np.array([-0.45, -0.4]), np.array([[0.13, 0.12], [0.12, 0.26]])

    heading(1.25, "One switch state")
    ax = panel(0.35, 2.05, 1.8)
    ax.scatter(*(rng.multivariate_normal((-0.6, -0.6), prior_cov * 1.6, 14).T), s=20, color=BLUE)
    canvas.text(1.25, 1.75, "state $s$", ha="center", va="center")

    canvas.add_patch(
        FancyBboxPatch(
            (2.85, 2.3), 1.7, 1.3, boxstyle="round,pad=0,rounding_size=0.1",
            fc="#e8f1ed", ec=GREEN, lw=2.2,
        )
    )  # fmt: skip
    canvas.text(3.7, 3.14, "Network", ha="center", va="center", weight="bold", fontsize=15)
    canvas.text(3.7, 2.72, r"policy $\pi_\theta(a\,|\,s)$", ha="center", va="center")
    arrow((2.15, 2.95), (2.85, 2.95))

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
        ax = panel(5.55, y, 1.0)
        ellipse(ax, prior_mean, prior_cov, 1.4, fill=False, ec=BLUE, lw=1.4, ls=(0, (3, 2)))
        ellipse(ax, mean, cov, 1.4, fc=ORANGE + "26", ec=ORANGE, lw=2)
        mid = y + 0.5
        arrow((4.55, 2.95), (5.55, mid))
        canvas.text(6.68, mid, f"$a_{k + 1}$" if k < 3 else "$a_G$", va="center", fontsize=15)
        arrow((7.1, mid), (7.75, mid))
        t = np.linspace(0, 1, 60)
        floor = 0.42 - 0.36 * (reward + 0.8) / 1.75
        canvas.plot(
            7.95 + 1.6 * t, y + 0.12 + 0.76 * (floor + (1 - floor) * np.exp(-4 * t)),
            color=ORANGE, lw=2.2,
        )  # fmt: skip
        canvas.plot([7.95, 7.95, 9.6], [y + 0.92, y + 0.08, y + 0.08], color=GREY, lw=1.2)
        arrow((9.7, mid), (10.2, mid))
        color = GREEN if reward > 0 else GREY
        canvas.barh(mid, reward, 0.42, left=mean_x, color=color)
        canvas.text(
            mean_x + reward + (0.1 if reward > 0 else -0.1), mid, "+" if reward > 0 else r"$-$",
            ha="left" if reward > 0 else "right", va="center", color=color, fontsize=18,
        )  # fmt: skip
    canvas.plot([mean_x, mean_x], [0.85, 4.95], color=INK, lw=1.5, ls=(0, (4, 3)))
    canvas.plot(
        [mean_x, mean_x, 3.7], [0.72, 0.32, 0.32], color=GREEN, lw=2, ls=(0, (5, 3))
    )
    arrow((3.7, 0.32), (3.7, 2.3), color=GREEN, linestyle=(0, (5, 3)))
    canvas.text(
        7.6, 0.42, "make corrections that beat the group mean more likely",
        color=GREEN, ha="center", va="bottom", fontsize=14,
    )  # fmt: skip
    fig.savefig(OUT / "training.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    corrections()
    handoffs()
    training()
