"""Static figures (PNG/PDF) for training runs and eval episodes.

Colors: categorical series take the fixed slot order below (never cycled; a
run keeps its color in every figure); polarity (translated better / worse than
the prior) uses the blue <-> red diverging pair with a gray midpoint. Identity
is never color alone: every multi-series figure has a legend, held-in curves
are dashed, outcome bars are labelled.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

from algorithm_translation.analysis.data import (
    KEY_METRICS,
    Run,
    eval_directions,
    eval_wide,
    outcome,
)

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
GOOD, NEUTRAL, BAD = "#257de0", "#c8c8c8", "#ec4647"
DIVERGING = LinearSegmentedColormap.from_list("gain", [BAD, "#efefef", GOOD])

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
REFERENCE = {"reward/relative": 0.0, "win_rate/aocc_vs_prior": 0.5,
             "win_rate/translated_vs_population": 0.5}


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlesize": 10,
            "axes.titlecolor": TEXT,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 1.5,
            "font.size": 9,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def color(i: int) -> str:
    """Slot ``i`` of the categorical order; past eight, series repeat with a
    different line style (see ``linestyle``) rather than a generated hue."""
    return SERIES[i % len(SERIES)]


def linestyle(i: int) -> str:
    return ["-", ":", "-."][(i // len(SERIES)) % 3]


def _grid(n: int, ncols: int = 3, w: float = 4.0, h: float = 2.8):
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, list(axes.flat[:n])


def _update_axis(ax) -> None:
    ax.set_xlabel("update")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _ref_line(ax, y) -> None:
    ax.axhline(y, color=TEXT_2, linewidth=0.8, linestyle="--", zorder=1)


def _finish(fig, path: str, title: str | None = None) -> str:
    if title:
        fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# training runs
# --------------------------------------------------------------------------- #


def plot_training(runs: list[Run], path: str, smooth: int = 10) -> str | None:
    """Per-update training metrics: raw (faint) and a ``smooth``-update
    rolling mean, one color per run."""
    panels = [(k, t) for k, t in TRAINING_PANELS if any(k in r.history for r in runs)]
    reward_modes = sorted({c for r in runs for c in r.history.columns if c.startswith("reward/")})
    if not panels:
        return None
    fig, axes = _grid(len(panels))
    for ax, (key, title) in zip(axes, panels, strict=True):
        for i, run in enumerate(runs):
            h = run.history
            if key not in h:
                continue
            y = h[key].astype(float)
            ax.plot(h["update"], y, color=color(i), alpha=0.2, linewidth=0.8)
            ax.plot(h["update"], y.rolling(smooth, min_periods=1).mean(), color=color(i),
                    linestyle=linestyle(i), label=run.label)
        if key == "mean_return":
            _ref_line(ax, 0.0)
        ax.set_title(title)
        _update_axis(ax)
    if len(runs) > 1:
        axes[0].legend(loc="best")
    note = f"thin: per update; bold: {smooth}-update rolling mean"
    if reward_modes:
        note += " | reward parts logged: " + ", ".join(reward_modes)
    fig.text(0.01, -0.01, note, color=TEXT_2, fontsize=8)
    return _finish(fig, path, "Training")


def plot_eval_curves(runs: list[Run], path: str) -> str | None:
    """Checkpoint evals over training: held-out solid, held-in dashed, one
    color per run x direction."""
    series = [(r, d) for r in runs if not r.evals.empty for d in eval_directions(r)]
    metrics = [m for m in KEY_METRICS if any(m in set(r.evals["metric"]) for r, _ in series)]
    if not metrics:
        return None
    fig, axes = _grid(len(metrics), ncols=2, w=5.0, h=3.0)
    multi_dir = any(len(eval_directions(r)) > 1 for r in runs)
    for ax, m in zip(axes, metrics, strict=True):
        for i, (run, direction) in enumerate(series):
            name = run.label + (f" · {direction.replace('_to_', '→')}" if multi_dir else "")
            for split, ls, mk in (("held-out", "-", "o"), ("held-in", "--", "s")):
                w = eval_wide(run, split, direction)
                if w.empty or m not in w:
                    continue
                ax.plot(w["update"], w[m], color=color(i), linestyle=ls, marker=mk,
                        markersize=3.5, label=f"{name} ({split})")
        if m in REFERENCE:
            _ref_line(ax, REFERENCE[m])
        ax.set_title(EVAL_TITLES.get(m, m))
        _update_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    if len(handles) > 1:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(handles), 3),
                   bbox_to_anchor=(0.5, -0.02 - 0.03 * (len(handles) // 3)))
    return _finish(fig, path, "Checkpoint evals (solid: held-out, dashed: held-in)")


def plot_by_function(run: Run, split: str, path: str) -> str | None:
    """Heatmap, function x checkpoint, of the AOCC gain over the prior; one
    panel per direction. Blue = translated better than the prior."""
    e = run.evals
    e = e[(e["split"] == split) & e["metric"].str.match(r"by_fn/[^/]+/reward/relative$")]
    dirs = [d for d in eval_directions(run) if d != "mean" and d in set(e["direction"])]
    if e.empty or not dirs:
        return None
    e = e.assign(function=e["metric"].str.split("/").str[1])
    vmax = float(np.nanpercentile(np.abs(e["value"]), 98)) or 1e-6
    n_upd = e["update"].nunique()
    n_fn = e["function"].nunique()
    fig, axes = plt.subplots(
        1, len(dirs), figsize=(max(5.0, 0.22 * n_upd + 2.5) * len(dirs), 0.32 * n_fn + 1.9),
        squeeze=False, layout="constrained",
    )
    for ax, direction in zip(axes[0], dirs, strict=True):
        t = e[e["direction"] == direction].pivot_table(
            index="function", columns="update", values="value"
        )
        im = ax.imshow(t.to_numpy(), aspect="auto", cmap=DIVERGING,
                       norm=TwoSlopeNorm(0.0, -vmax, vmax), interpolation="nearest")
        ax.set_yticks(range(len(t.index)), t.index)
        step = max(1, len(t.columns) // 12)
        ax.set_xticks(range(0, len(t.columns), step), t.columns[::step])
        ax.set_xlabel("update")
        ax.grid(False)
        ax.set_title(direction.replace("_to_", " → "))
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9)
    cb.set_label("AOCC gain over prior (blue: better)")
    cb.outline.set_visible(False)
    fig.suptitle(f"{run.label}: gain over the prior by function ({split})", x=0.01,
                 ha="left", color=TEXT, fontweight="bold")
    fig.savefig(path, bbox_inches=None)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# eval episodes
# --------------------------------------------------------------------------- #


def _panels(df: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    return [(lab, d, g) for (lab, d), g in df.groupby(["label", "direction"], sort=False)]


def plot_episode_gain(df: pd.DataFrame, summary: pd.DataFrame, path: str) -> str | None:
    """Per function: every episode's AOCC gain over the prior (dots) and the
    mean with its 95% CI (bar)."""
    if df.empty or "aocc_diff" not in df:
        return None
    panels = _panels(df)
    n_fn = df["function"].nunique() + 1
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 0.34 * n_fn + 1.4),
                             squeeze=False, sharey=True)
    rng = np.random.default_rng(0)
    for ax, (label, direction, g) in zip(axes[0], panels, strict=True):
        s = summary[(summary["label"] == label) & (summary["direction"] == direction)]
        order = [f for f in s["function"] if f != "all"] + ["all"]
        ypos = {f: len(order) - 1 - i for i, f in enumerate(order)}  # first on top
        for fn, gg in g.groupby("function"):
            y = ypos[fn] + rng.uniform(-0.18, 0.18, len(gg))
            ax.scatter(gg["aocc_diff"], y, s=9, color=TEXT_2, alpha=0.35, linewidths=0)
        for _, row in s.iterrows():
            y = ypos[row["function"]]
            ci = row["ci95"]
            mean = row["reward_relative"]
            if np.isnan(ci):  # one problem: no CI, so never colored as significant
                ci, c = 0.0, TEXT_2
            else:
                c = GOOD if mean - ci > 0 else BAD if mean + ci < 0 else TEXT_2
            ax.errorbar(row["reward_relative"], y, xerr=ci, fmt="o", color=c, markersize=5,
                        elinewidth=2, capsize=0, markeredgecolor=SURFACE, markeredgewidth=1)
        ax.axvline(0.0, color=TEXT_2, linewidth=0.8, linestyle="--")
        ax.axhline(0.5, color=GRID, linewidth=1.0)
        ax.set_yticks([ypos[f] for f in order], order)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("AOCC translated - prior")
        ax.set_title(f"{label}: {direction.replace('_to_', ' → ')}")
    fig.text(0.01, -0.02, "dots: episodes; marker and bar: mean and 95% CI "
             "(blue / red: CI entirely above / below zero, gray: includes zero)",
             color=TEXT_2, fontsize=8)
    return _finish(fig, path)


def plot_episode_outcomes(df: pd.DataFrame, path: str) -> str | None:
    """Win / tie / loss shares of the translated hand-off against each
    baseline hand-off, by AOCC."""
    baselines = [
        b
        for b in ("prior", "population", "cold", "source_only", "target_only")
        if f"aocc_{b}" in df
    ]
    if df.empty or "aocc_translated" not in df or not baselines:
        return None
    panels = _panels(df)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 0.55 * len(baselines)
                             + 1.3), squeeze=False, sharey=True)
    for ax, (label, direction, g) in zip(axes[0], panels, strict=True):
        for j, b in enumerate(baselines):
            known = g[g[f"aocc_{b}"].notna()]  # older CSVs lack some baselines
            if known.empty:
                continue
            out = outcome(known["aocc_translated"], known[f"aocc_{b}"])
            out = out.value_counts(normalize=True)
            left = 0.0
            for kind, c in (("win", GOOD), ("tie", NEUTRAL), ("loss", BAD)):
                w = float(out.get(kind, 0.0))
                if w <= 0:
                    continue
                ax.barh(-j, w, left=left, color=c, height=0.6, edgecolor=SURFACE, linewidth=2)
                if w >= 0.08:
                    ax.text(left + w / 2, -j, f"{kind} {w:.0%}", ha="center", va="center",
                            fontsize=8, color=SURFACE if kind != "tie" else TEXT)
                left += w
        ax.set_yticks([-j for j in range(len(baselines))], [f"vs {b}" for b in baselines])
        ax.set_xlim(0, 1)
        ax.axvline(0.5, color=TEXT_2, linewidth=0.8, linestyle="--")
        ax.grid(False)
        ax.set_xlabel(f"share of {len(g)} episodes")
        ax.set_title(f"{label}: {direction.replace('_to_', ' → ')}")
    return _finish(fig, path, "Translated hand-off vs baselines (AOCC)")


def plot_episode_precision(df: pd.DataFrame, path: str) -> str | None:
    """Distribution of the final log10 precision (best - optimum) per
    hand-off; lower is better."""
    handoffs = [
        k
        for k in ("translated", "prior", "population", "cold", "source_only", "target_only")
        if f"best_{k}" in df
    ]
    if df.empty or not handoffs or "optimum" not in df or not np.isfinite(df["optimum"]).any():
        return None
    panels = _panels(df)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.2), squeeze=False,
                             sharey=True)
    for ax, (label, direction, g) in zip(axes[0], panels, strict=True):
        g = g[np.isfinite(g["optimum"])]
        data = [
            np.log10(np.maximum(g[f"best_{k}"] - g["optimum"], 1e-8)).dropna() for k in handoffs
        ]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                        medianprops={"color": TEXT, "linewidth": 1.5})
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(color(i))
            patch.set_alpha(0.35)
            patch.set_edgecolor(color(i))
        for i, d in enumerate(data):
            ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-0.15, 0.15,
                       len(d)), d, s=6, color=color(i), alpha=0.5, linewidths=0)
        ax.set_xticks(range(1, len(handoffs) + 1), [k.replace("_", "\n") for k in handoffs])
        ax.set_ylabel("log10(best - optimum), floor -8")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{label}: {direction.replace('_to_', ' → ')}")
    return _finish(fig, path, "Final precision by hand-off (lower is better)")


def plot_ert(summary: pd.DataFrame, path: str) -> str | None:
    """ERT (FEs per dimension) and success rate against the precision target,
    over all episodes (``ert_summary``): each hand-off, and each optimizer alone (dashed)."""
    if summary.empty:
        return None
    panels = _panels(summary)
    names = ("translated", "prior", "population", "cold", "source_only", "target_only")
    runs = [k for k in names if f"ert_{k}" in summary]
    fig, axes = plt.subplots(2, len(panels), figsize=(4.6 * len(panels), 5.4), squeeze=False,
                             sharex=True, sharey="row")
    targets = sorted(summary["target"].unique(), reverse=True)
    for (top, bottom), (label, direction, g) in zip(axes.T, panels, strict=True):
        g = g.set_index("target").reindex(targets)
        x = np.arange(len(targets))
        for i, k in enumerate(runs):
            style = {"color": color(i), "marker": "o", "markersize": 4,
                     "linestyle": "--" if k.endswith("_only") else "-"}
            y = g[f"ert_{k}"].replace(np.inf, np.nan)  # never reached: no point
            top.plot(x, y, label=k, **style)
            bottom.plot(x, g[f"success_{k}"], **style)
        top.set_yscale("log")
        top.set_title(f"{label}: {direction.replace('_to_', ' → ')}")
        bottom.set_ylim(-0.03, 1.03)
        bottom.set_xticks(x, [f"{t:.0e}" for t in targets])
        bottom.set_xlabel("precision target")
    axes[0][0].set_ylabel("ERT (FEs / dimension)")
    axes[1][0].set_ylabel("success rate")
    axes[0][0].legend(loc="best")
    return _finish(fig, path, "Expected running time (lower is better; dashed: no switch)")


def plot_ert_by_function(table: pd.DataFrame, path: str) -> str | None:
    """Heatmap, function x target, of the ERT speedup over the prior
    (``ert_table`` by function). Blue = translated is faster."""
    if table.empty:
        return None
    panels = _panels(table)
    targets = sorted(table["target"].unique(), reverse=True)
    n_fn = table["function"].nunique()
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 0.32 * n_fn + 1.9),
                             squeeze=False, layout="constrained")
    for ax, (label, direction, g) in zip(axes[0], panels, strict=True):
        t = g.pivot(index="function", columns="target", values="speedup_vs_prior")
        t = t.reindex(columns=targets).sort_index()
        with np.errstate(divide="ignore"):
            z = np.log2(t.to_numpy(float))  # only one succeeded: +-inf, at the scale's ends
        im = ax.imshow(np.clip(z, -2, 2), aspect="auto", cmap=DIVERGING,
                       norm=TwoSlopeNorm(0.0, -2, 2), interpolation="nearest")
        for (i, j), v in np.ndenumerate(t.to_numpy(float)):
            if np.isnan(v):
                continue
            text = "only T" if np.isinf(v) else "only P" if v == 0 else f"{v:.2f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=7,
                    color=SURFACE if abs(z[i, j]) > 1.2 else TEXT)
        ax.set_yticks(range(len(t.index)), t.index)
        ax.set_xticks(range(len(targets)), [f"{x:.0e}" for x in targets])
        ax.set_xlabel("precision target (T / P: only translated / prior reached it)")
        ax.grid(False)
        ax.set_title(f"{label}: {direction.replace('_to_', ' → ')}")
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9, ticks=[-2, -1, 0, 1, 2])
    cb.ax.set_yticklabels(["≤1/4", "1/2", "1", "2", "≥4"])
    cb.set_label("ERT prior / translated (blue: translated faster)")
    cb.outline.set_visible(False)
    fig.savefig(path, bbox_inches=None)
    plt.close(fig)
    return path
