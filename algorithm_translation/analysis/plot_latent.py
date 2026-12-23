"""Latent-space analysis of the encoder's global vector g: the text report
(warp invariance, OOD distance vs advantage, linear probes) and its figure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from algorithm_translation.analysis.common import (
    COLORS,
    INK_PRIMARY,
    NEUTRAL,
    ORDINAL_BLUES,
    SURFACE,
    TREND,
    figure,
    hline,
    write,
)


def _probe_r2(X: np.ndarray, y: np.ndarray, seed: int = 0, lam: float = 10.0) -> float:
    """Held-out R^2 of a RIDGE linear probe g -> y (70/30 split, standardized
    features, centred target). High = the target is linearly decodable from the
    latent. Ridge (lam) is required: g has ~64 correlated dims, so an
    unregularized fit overfits and gives wildly negative held-out R^2."""
    m = np.isfinite(y)
    X, y = X[m], y[m]
    if len(y) < 30 or np.std(y) < 1e-12:
        return float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    cut = int(0.7 * len(y))
    tr, te = idx[:cut], idx[cut:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
    ymu = y[tr].mean()
    # ridge normal equations on standardized features, intercept = ymu.
    A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
    w = np.linalg.solve(A, Xtr.T @ (y[tr] - ymu))
    pred = Xte @ w + ymu
    ss_res = float(np.sum((y[te] - pred) ** 2))
    ss_tot = float(np.sum((y[te] - y[te].mean()) ** 2)) + 1e-12
    return 1.0 - ss_res / ss_tot


def _knn_mean_dist(q: np.ndarray, ref: np.ndarray, k: int = 10) -> np.ndarray:
    """Mean distance from each row of ``q`` to its ``k`` nearest rows in ``ref``."""
    out = np.empty(len(q))
    for i, v in enumerate(q):
        d = np.sort(np.linalg.norm(ref - v, axis=1))
        out[i] = d[:k].mean()
    return out


def latent_report(df: pd.DataFrame, trajs: list, g_train: np.ndarray) -> str:
    g = np.vstack([t["g"] for t in trajs])
    df["advantage"] = df.aocc_translated - df.aocc_prior
    ref = g_train if g_train.size else g
    mu, sd = ref.mean(0), ref.std(0) + 1e-9
    df["ood_dist"] = _knn_mean_dist((g - mu) / sd, (ref - mu) / sd, k=min(10, len(ref)))

    lines = ["\n## Latent space (encoder global vector g)\n"]
    # warp-invariance: does g ignore a monotone value rescaling?
    if "warp_dg" in df and df.warp_dg.notna().any():
        gi = (g - mu) / sd
        rng = np.random.default_rng(0)
        pairs = rng.integers(0, len(gi), size=(min(4000, len(gi) * 20), 2))
        base = np.median(
            [
                np.linalg.norm(gi[a] - gi[b]) / (np.linalg.norm(gi[a]) + 1e-9)
                for a, b in pairs
                if a != b
            ]
        )
        lines.append(
            f"- **Monotone-warp invariance of g:** median relative shift "
            f"**{df.warp_dg.median():.3f}** vs between-problem baseline "
            f"{base:.3f} (smaller ⇒ the representation ignores value scale)."
        )
        if "warp_dcond" in df and df.warp_dcond.notna().any():
            lines.append(
                f"- **Warp invariance of the decoded CMA-ES anisotropy:** "
                f"median relative change **{df.warp_dcond.median():.3f}**."
            )
    # OOD distance vs failure
    adv, ood = df.advantage.to_numpy(), df.ood_dist.to_numpy()
    good = np.isfinite(adv) & np.isfinite(ood)
    if good.sum() > 10:
        r = float(np.corrcoef(ood[good], adv[good])[0, 1])
        lines.append(
            f"- **Latent OOD distance vs advantage:** corr(ood_dist, "
            f"aocc_translated-aocc_prior) = **{r:+.3f}** "
            f"(negative ⇒ it does worse the further the state is from the "
            f"training manifold)."
        )
    # linear probes on g
    lines.append("- **Linear probes on g (held-out R²; high ⇒ linearly encoded):**")
    probes = {
        "log10 remaining gap (value scale)": np.log10(np.maximum(df.remaining_gap, 1e-12)),
        "dimension": df.dim.astype(float),
    }
    if "prior_condition" in df:
        probes["prior anisotropy"] = df.prior_condition.astype(float)
    for name, y in probes.items():
        lines.append(f"    - {name}: R² = {_probe_r2(g, y.to_numpy()):+.3f}")
    return "\n".join(lines) + "\n"


def fig_latent(df, trajs, g_train, out_dir):
    g = np.vstack([t["g"] for t in trajs])
    fig = figure(
        2,
        2,
        [
            "Latent g (PCA), by dimension",
            "Latent OOD distance vs advantage (line: binned median)",
            "Relative shift of g: warp vs between-problem",
            "Linear-probe decodability from g (held-out R²)",
        ],
        width=1300,
        height=950,
    )

    # (1) PCA of g, one ordinal blue step per dimension (light = small d).
    gc = g - g.mean(0)
    _, _, Vt = np.linalg.svd(gc, full_matrices=False)
    P = gc @ Vt[:2].T
    dims = sorted(df.dim.unique())
    steps = np.linspace(0, len(ORDINAL_BLUES) - 1, len(dims)).round().astype(int)
    dim_arr = df.dim.to_numpy()
    for d, s in zip(dims, steps, strict=True):
        m = dim_arr == d
        fig.add_trace(
            go.Scatter(
                x=P[m, 0],
                y=P[m, 1],
                mode="markers",
                name=f"d{d}",
                marker={
                    "color": ORDINAL_BLUES[s],
                    "size": 8,
                    "opacity": 0.75,
                    "line": {"color": SURFACE, "width": 1},
                },
                hovertemplate=f"d{d}<br>PC1 %{{x:.2f}}<br>PC2 %{{y:.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
    fig.update_xaxes(title_text="PC1", row=1, col=1)
    fig.update_yaxes(title_text="PC2", row=1, col=1)

    # (2) OOD distance vs advantage, with a binned-median trend.
    fig.add_trace(
        go.Scatter(
            x=df.ood_dist,
            y=df.advantage,
            mode="markers",
            name="episode",
            showlegend=False,
            marker={
                "color": COLORS["translated"],
                "size": 8,
                "opacity": 0.4,
                "line": {"color": SURFACE, "width": 1},
            },
            hovertemplate="ood %{x:.2f}<br>advantage %{y:+.3f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    try:
        q = pd.qcut(df.ood_dist, 8, duplicates="drop")
        gb = df.groupby(q, observed=True).advantage.median()
        fig.add_trace(
            go.Scatter(
                x=[iv.mid for iv in gb.index],
                y=gb.values,
                mode="lines+markers",
                name="binned median",
                showlegend=False,
                line={"color": TREND, "width": 2},
                marker={"size": 8, "line": {"color": SURFACE, "width": 2}},
                hovertemplate="bin %{x:.2f}<br>median %{y:+.3f}<extra></extra>",
            ),
            row=1,
            col=2,
        )
    except ValueError:
        pass  # too few distinct distances to bin
    hline(fig, 0.0, 1, 2)
    fig.update_xaxes(title_text="mean kNN distance to the training manifold", row=1, col=2)
    fig.update_yaxes(title_text="AOCC translated − prior", row=1, col=2)  # noqa: RUF001

    # (3) warp-invariance of g vs the between-problem baseline.
    if "warp_dg" in df and df.warp_dg.notna().any():
        ref = g_train if g_train.size else g
        mu, sd = ref.mean(0), ref.std(0) + 1e-9
        gi = (g - mu) / sd
        rng = np.random.default_rng(0)
        pairs = rng.integers(0, len(gi), size=(min(4000, len(gi) * 20), 2))
        base = [
            np.linalg.norm(gi[a] - gi[b]) / (np.linalg.norm(gi[a]) + 1e-9)
            for a, b in pairs
            if a != b
        ]
        warp = df.warp_dg.dropna().to_numpy()
        # Warp Δg (~1e-3) and the between-problem baseline (~1e0) differ by orders
        # of magnitude, so bin in log10 space -- shared bins keep the two
        # distributions comparable instead of collapsing the warp into one spike.
        lbase = np.log10(np.clip(base, 1e-6, None))
        lwarp = np.log10(np.clip(warp, 1e-6, None))
        lo = float(min(lbase.min(), lwarp.min()))
        hi = float(max(lbase.max(), lwarp.max()))
        pad = (hi - lo) * 0.05 or 0.1
        bins = {"start": lo - pad, "end": hi + pad, "size": (hi - lo + 2 * pad) / 40 or 1.0}
        for label, vals, color in (
            ("between-problem", lbase, NEUTRAL),
            ("monotone warp", lwarp, COLORS["translated"]),
        ):
            fig.add_trace(
                go.Histogram(
                    x=vals,
                    xbins=bins,
                    legend="legend2",
                    histnorm="probability density",
                    name=label,
                    marker={"color": color, "line": {"color": SURFACE, "width": 1}},
                    opacity=0.65,
                    hovertemplate=f"{label}<br>log10 %{{x:.2f}}<br>%{{y:.2f}}<extra></extra>",
                ),
                row=2,
                col=1,
            )
        fig.update_xaxes(title_text="relative ‖Δg‖ (log10)", row=2, col=1)
        fig.update_yaxes(title_text="density", row=2, col=1)

    # (4) linear-probe decodability.
    probes = {
        "value scale": np.log10(np.maximum(df.remaining_gap, 1e-12)),
        "dimension": df.dim.astype(float),
    }
    if "prior_condition" in df:
        probes["prior anisotropy"] = df.prior_condition.astype(float)
    names = list(probes)
    r2 = [_probe_r2(g, probes[n].to_numpy()) for n in names]
    fig.add_trace(
        go.Bar(
            x=names,
            y=r2,
            marker={"color": COLORS["translated"], "cornerradius": 4},
            text=[f"{v:+.2f}" if np.isfinite(v) else "n/a (too few episodes)" for v in r2],
            textposition="outside",
            textfont={"color": INK_PRIMARY},
            showlegend=False,
            hovertemplate="%{x}<br>R² %{y:+.3f}<extra></extra>",
        ),
        row=2,
        col=2,
    )
    hline(fig, 0.0, 2, 2)
    finite = [v for v in r2 if np.isfinite(v)]
    fig.update_yaxes(
        title_text="R²", range=[min(0.0, min(finite, default=0.0) - 0.05), 1.05], row=2, col=2
    )
    fig.update_layout(
        barmode="overlay",
        legend={"title": {"text": "dimension"}, "y": 1.08},
        legend2={  # inside the histogram panel's empty top-right corner
            "x": 0.44,
            "xanchor": "right",
            "y": 0.42,
            "yanchor": "top",
            "bgcolor": "rgba(255,255,255,0.85)",
            "font": {"color": INK_PRIMARY},
        },
    )
    write(fig, out_dir, "latent")
