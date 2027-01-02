"""Figures and tables from training runs and held-out evaluations.

    uv run analyze models/MADDE_CMAES_grpo.pt [more runs ...]
    uv run analyze --eval results/MADDE_CMAES.csv [--eval results/other.csv ...]
    uv run analyze --wandb ENTITY/PROJECT/RUN_ID

Inputs (any mix; several runs are overlaid in the same figures):

* **runs**: the ``--out`` path of a training run. Reads ``<stem>.metrics.jsonl``
  (written by every trainer) for the training curves and checkpoint evals; for
  runs older than that file it falls back to the held-out scores stored in
  the autosaves ``<stem>_upd#####.pt``.
* ``--wandb``: a W&B run path (the run page's ``entity/project/run_id``), for
  runs logged only there. Needs ``WANDB_API_KEY`` in ``.env``.
* ``--eval``: a CSV from ``uv run eval ... --save results/x.csv``: one row
  per held-out episode.

Writes to ``--out-dir`` (default ``analysis/out``) every figure as interactive HTML
and, when kaleido can render it (``uv run plotly_get_chrome`` once), as ``--format``:

* ``training.png``: reward, group reward std, policy std, KL, clip fraction,
  epochs run per update;
* ``eval_curves.png``: held-out (and held-in) checkpoint metrics over training;
* ``by_function_<run>_<split>.png``: gain over the prior per BBOB function
  and checkpoint;
* ``episodes_gain.png``, ``episodes_outcomes.png``,
  ``episodes_precision.png``: the eval CSVs, per function and hand-off;
* ``episodes_ert.png``, ``episodes_ert_by_function.png``: Expected Running Time
  per precision target, for each hand-off and each optimizer alone, and
  its speedup over the prior per function;
* ``summary.md`` plus ``runs.csv`` / ``episodes.csv`` / ``ert.csv``: the numbers
  behind them, and ``outcomes.csv``: wins, ties and losses against every other run.

Plain BBOB problems and MA-BBOB mixtures are reported apart everywhere (``set``).
"""

from __future__ import annotations

import argparse
import os
import re

import numpy as np
import pandas as pd

from algorithm_translation.analysis import plots
from algorithm_translation.analysis.data import (
    episode_summary,
    ert_summary,
    ert_table,
    load_episodes,
    load_run,
    load_wandb_run,
    outcome_counts,
    run_summary,
)

ERT_NOTE = (
    "ERT: FEs spent by all runs (failed runs their whole budget) / number of successful "
    "runs, in FEs per dimension, counted from the start of the run (warmup included); "
    "inf: no run reached the target. `before_switch`: share of runs already there "
    "at the hand-off. `speedup_vs_prior`: geometric mean of ERT prior / translated over "
    "the `cells` (function x dimension) where both reached the target, > 1 = translated "
    "faster; `only_*`: cells where just one did. Per cell: `ert.csv`.\n"
)


OUTCOME_NOTE = (
    "The translated hand-off against each other run (`vs`), by AOCC (ties within 1e-6). "
    "`wins` / `ties` / `losses` count problems, each averaged over its runs first; "
    "`episode_*` count single episodes.\n"
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("runs", nargs="*", help="training runs: their --out checkpoint path")
    p.add_argument("--wandb", action="append", default=[], metavar="ENTITY/PROJECT/RUN_ID",
                   help="a W&B run to include (repeatable)")
    p.add_argument("--eval", action="append", default=[], metavar="CSV",
                   help="episodes saved by `uv run eval --save` (repeatable)")
    p.add_argument("--label", action="append", default=[],
                   help="display names for the runs, then W&B runs, then eval CSVs, in "
                   "order (repeatable; default: file or run name)")
    p.add_argument("--out-dir", default="analysis/out")
    p.add_argument("--smooth", type=int, default=10,
                   help="rolling-mean window (updates) for the training curves")
    p.add_argument("--format", default="png", choices=("png", "pdf", "svg"))
    args = p.parse_args(argv)
    if not (args.runs or args.wandb or args.eval):
        p.error("give at least one run, --wandb run or --eval CSV")
    return args


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_") or "run"


def _unique_labels(runs, episodes: pd.DataFrame) -> None:
    """Suffix repeated display names (``x``, ``x#2``) so no two inputs merge."""
    seen: dict[str, int] = {}

    def fresh(name: str) -> str:
        seen[name] = seen.get(name, 0) + 1
        return name if seen[name] == 1 else f"{name}#{seen[name]}"

    for r in runs:
        r.label = fresh(r.label)
    if not episodes.empty:
        mapping = {}
        for src, lab in episodes[["_file", "label"]].drop_duplicates().itertuples(index=False):
            mapping[src] = fresh(lab)
        episodes["label"] = episodes["_file"].map(mapping)


def _figure_link(name: str) -> str:
    """An image for a static figure, a link for an HTML-only one."""
    return f"[{name}]({name})\n" if name.endswith(".html") else f"![{name}]({name})\n"


def markdown_table(df: pd.DataFrame, digits: int = 4) -> str:
    """A pipe table without the optional ``tabulate`` dependency."""
    if df.empty:
        return "_(none)_\n"

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{digits}g}"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body]) + "\n"


def main(argv=None) -> None:
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    labels = iter(args.label)

    runs = [load_run(path, next(labels, None)) for path in args.runs]
    runs += [load_wandb_run(path, next(labels, None)) for path in args.wandb]
    eval_labels = list(labels)
    episodes = load_episodes(args.eval, eval_labels)

    _unique_labels([*runs], episodes)

    where = {"out_dir": args.out_dir, "fmt": args.format}

    written: list[str] = []
    md = ["# Analysis\n"]

    if runs:
        for r in runs:
            print(f"run {r.label}: {len(r.history)} updates logged, "
                  f"{r.evals['update'].nunique() if not r.evals.empty else 0} checkpoint evals")
        written.append(plots.plot_training(runs, name="training", smooth=args.smooth, **where))
        written.append(plots.plot_eval_curves(runs, name="eval_curves", **where))
        for r in runs:
            for split in ("held-out", "held-in"):
                written.append(plots.plot_by_function(
                    r, split, name=f"by_function_{_slug(r.label)}_{split}", **where
                ))
        rs = run_summary(runs, tail=args.smooth)
        rs.to_csv(os.path.join(args.out_dir, "runs.csv"), index=False)
        md += ["## Training runs\n",
               "`last`: the final checkpoint, the one to report. "
               f"Training return: mean over the last {args.smooth} updates and the peak "
               f"of its {args.smooth}-update rolling mean.\n",
               markdown_table(rs)]

    if not episodes.empty:
        summary = episode_summary(episodes)
        summary.to_csv(os.path.join(args.out_dir, "episodes.csv"), index=False)
        written.append(plots.plot_episode_gain(episodes, summary, name="episodes_gain", **where))
        written.append(plots.plot_episode_outcomes(episodes, name="episodes_outcomes", **where))
        written.append(plots.plot_episode_precision(episodes, name="episodes_precision", **where))
        outcomes = outcome_counts(episodes, ["label", "direction", "set"])
        outcomes.to_csv(os.path.join(args.out_dir, "outcomes.csv"), index=False)
        md += ["## Held-out episodes\n",
               "BBOB problems and MA-BBOB mixtures of them (`set`) are reported apart. "
               "reward_relative: mean AOCC of translated - prior (the training reward "
               "under --reward-mode relative), ci95 its 95% half-width; win rate vs the "
               "prior counts ties as half.\n",
               markdown_table(summary),
               "### Wins, ties and losses\n", OUTCOME_NOTE, markdown_table(outcomes)]
        ert = ert_summary(episodes)
        if ert.empty:
            print("no ERT: the eval CSVs have no FE-to-target columns, re-run `uv run eval --save`")
        else:
            missing = set(episodes["label"]) - set(ert["label"])
            if missing:
                print(f"no ERT for {sorted(missing)}: saved without FE-to-target columns")
            ert_table(episodes).to_csv(os.path.join(args.out_dir, "ert.csv"), index=False)
            written.append(plots.plot_ert(ert, name="episodes_ert", **where))
            written.append(plots.plot_ert_by_function(
                ert_table(episodes, by=("function",)), name="episodes_ert_by_function", **where
            ))
            md += ["## Expected Running Time\n", ERT_NOTE, markdown_table(ert)]
        overall = summary[summary["function"] == "all"]
        for row in overall.itertuples(index=False):
            print(f"{row.label} {row.direction} [{row.set}]: "
                  f"reward/relative={row.reward_relative:+.4f} ± {row.ci95:.4f} | "
                  f"win rate vs prior {row.win_rate_vs_prior:.3f} ({row.episodes} episodes)")

    written = [w for w in written if w]
    md += ["## Figures\n", *(_figure_link(os.path.basename(w)) for w in written)]
    md_path = os.path.join(args.out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    for w in [*written, md_path]:
        print(f"wrote {w}")


if __name__ == "__main__":
    main()
