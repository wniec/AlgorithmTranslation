"""Markdown summary tables for the behaviour analysis (held-out metrics and the
ERT table). The latent/OOD report lives in ``plot_latent.py``."""

from __future__ import annotations

import pandas as pd

from algorithm_translation.analysis.common import HANDOFFS, REFERENCES
from algorithm_translation.cli.analyze import ERT_NOTE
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


def ert_report(ert: pd.DataFrame) -> str:
    """ERT and success rate per run (hand-offs, then each optimizer alone)
    and precision target, plus the translated speedup over the prior
    (``analysis.data.ert_summary``)."""
    runs = HANDOFFS + REFERENCES
    lines = ["\n## Expected Running Time (ERT)\n", ERT_NOTE]
    lines.append("Cells: ERT in FEs per dimension (success rate).\n")
    lines.append(
        f"| target | {' | '.join(runs)} | before switch | speedup vs prior (cells) "
        "| only translated / only prior |"
    )
    lines.append("|---|" + "---|" * (len(runs) + 3))
    for r in ert.to_dict("records"):
        cells = " | ".join(f"{r[f'ert_{k}']:.0f} ({r[f'success_{k}']:.0%})" for k in runs)
        speed = f"{r['speedup_vs_prior']:.2f}x ({r['cells']})" if r["cells"] else "-"
        lines.append(
            f"| {r['target']:.0e} | {cells} | {r['before_switch']:.0%} | {speed} "
            f"| {r['only_translated']} / {r['only_prior']} |"
        )
    return "\n".join(lines) + "\n"
