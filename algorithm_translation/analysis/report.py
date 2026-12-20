"""Markdown summary tables for the behaviour analysis (held-out metrics and the
ERT-style FE-to-target table). The latent/OOD report lives in ``plot_latent.py``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from algorithm_translation.analysis.common import HANDOFFS, REFERENCES
from algorithm_translation.evaluation.anytime import ERT_TARGETS
from algorithm_translation.evaluation.heldout import heldout_metrics


def holistic_tables(df: pd.DataFrame) -> str:
    lines = ["# Holistic held-out evaluation\n", f"Episodes: {len(df)}\n"]
    blocks = [("ALL", df)] + [(d, df[df.direction == d]) for d in sorted(df.direction.unique())]
    for direction, sub in blocks:
        if len(df.direction.unique()) == 1 and direction == "ALL":
            continue  # single direction: the per-direction block already covers it
        m = heldout_metrics(sub.to_dict("records"))
        lines.append(f"\n## {direction}  (n={m.get('n_problems', 0)})\n")
        lines.append("| metric | value |\n|---|---|")
        for k in (
            "reward/relative",
            "win_rate/aocc_vs_prior",
            "tie_rate/aocc_vs_prior",
            "win_rate/aocc_vs_source_only",
            "win_rate/aocc_vs_target_only",
            "win_rate/translated_vs_lossy",
            "win_rate/translated_vs_cold",
            "win_rate/translated_vs_prior",
            "log10_prec/translated",
            "log10_prec/prior",
            "log10_prec/lossy",
            "log10_prec/cold",
            "log10_prec/source_only",
            "log10_prec/target_only",
        ):
            if k in m:
                lines.append(f"| {k} | {m[k]:+.4f} |")
        fns = sorted({k.split("/")[1] for k in m if k.startswith("by_fn/")})
        if fns:
            lines.append("\n### Per held-out function\n")
            lines.append("| function | reward/relative | win_rate aocc_vs_prior |\n|---|---|---|")
            for f in fns:
                lines.append(
                    f"| {f} | {m[f'by_fn/{f}/reward/relative']:+.4f} "
                    f"| {m[f'by_fn/{f}/win_rate/aocc_vs_prior']:.3f} |"
                )
    return "\n".join(lines) + "\n"


def ert_table(trajs: list) -> str:
    """FE-to-target (budget fraction) and success rate per hand-off, plus
    translated speedup over prior (prior median / translated median)."""
    runs = HANDOFFS + REFERENCES
    lines = ["\n## ERT-style FE-to-target (post-switch, budget fraction)\n"]
    lines.append(
        "Median budget fraction to reach each precision target (lower = "
        "faster), success rate in (), and translated speedup over prior.\n"
    )
    head = " | ".join(runs)
    lines.append(f"| target | {head} | speedup vs prior |")
    lines.append("|---|" + "---|" * (len(runs) + 1))
    for tau in ERT_TARGETS:
        cell = {}
        for k in runs:
            vals = np.array([t["ttt"][k][float(tau)] for t in trajs if k in t["ttt"]], dtype=float)
            succ = np.isfinite(vals).mean() if len(vals) else 0.0
            med = np.nanmedian(vals) if np.isfinite(vals).any() else float("nan")
            cell[k] = (med, succ)
        mt, mp = cell["translated"][0], cell["prior"][0]
        speed = (mp / mt) if (np.isfinite(mt) and np.isfinite(mp) and mt > 0) else float("nan")
        row = " | ".join(
            f"{cell[k][0]:.3f} ({cell[k][1]:.0%})"
            if np.isfinite(cell[k][0])
            else f"- ({cell[k][1]:.0%})"
            for k in runs
        )
        lines.append(
            f"| {tau:.0e} | {row} | {speed:.2f}x |"
            if np.isfinite(speed)
            else f"| {tau:.0e} | {row} | - |"
        )
    return "\n".join(lines) + "\n"
