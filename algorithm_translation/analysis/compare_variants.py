#!/usr/bin/env python
"""Compare trained runs over pairs, variants and training seeds, from eval CSVs.

    uv run python -m algorithm_translation.analysis.compare_variants results/*.csv [--out-dir DIR]

``hpc/post_training.sh`` runs it on every model. ``--out-dir`` also writes
``report.md``, ``summary.csv`` and ``gain_sources.csv``.

A file name is ``<variant>_s<seed>``; without ``_s<seed>`` the seed is 42, the default
of ``hpc/train.slurm``. Gains are AOCC differences (positive = the translated hand-off
is better). Variants of one pair are comparable only on the same episodes, which is
checked.

The Wilcoxon test treats each held-out problem (averaged over seeds) as one sample,
with Holm correction over all rows. Problems of the same function are related, so
p-values are optimistic: also read how many functions improve and the seed spread.

"Where the gain comes from" splits the AOCC gain over a fresh target into the three
steps that add up to it: handing over the points (lossy - cold), the computed warm
start (prior - lossy) and learning (translated - prior). All four hand-offs run on the
same episode with the same seed. Intervals resample whole functions.

"Switching versus a single optimizer" compares the translated run with the source and
the target each running alone for the whole budget.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from algorithm_translation.analysis.data import add_references, outcome
from algorithm_translation.cli.analyze import markdown_table

DEFAULT_SEED = 42
# Step -> (hand-off with it, hand-off without it); the steps sum to translated - cold.
STEPS = {
    "points": ("lossy", "cold"),
    "warm_start": ("prior", "lossy"),
    "learning": ("translated", "prior"),
}
ALONE = ("source_only", "target_only")
N_BOOT = 2000


def load(paths: list[str]) -> pd.DataFrame:
    frames = []
    for path in paths:
        stem = Path(path).stem
        m = re.fullmatch(r"(.+)_s(\d+)((?:_.*)?)", stem)
        variant, seed = (m[1] + m[3], int(m[2])) if m else (stem, DEFAULT_SEED)
        df = add_references(pd.read_csv(path)).assign(variant=variant, train_seed=seed)
        df["pair"] = df["source"] + "->" + df["target"]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["vs_prior"] = df["aocc_translated"] - df["aocc_prior"]
    df["vs_lossy"] = df["aocc_translated"] - df["aocc_lossy"]
    for step, (with_it, without) in STEPS.items():
        df[step] = df[f"aocc_{with_it}"] - df[f"aocc_{without}"]
    for k in ALONE:
        if f"aocc_{k}" not in df:
            df[f"aocc_{k}"] = np.nan  # an older CSV; see add_references
        df[f"vs_{k}"] = df["aocc_translated"] - df[f"aocc_{k}"]
    return df


def mismatched_pairs(df: pd.DataFrame) -> list[str]:
    """Pairs whose runs were scored on different episodes. The source run before the
    switch does not depend on the model, so its result identifies the episode."""
    out = []
    for pair, g in df.groupby("pair"):
        episodes = {
            frozenset(zip(r["problem_id"], r["best_after_warmup"].round(6), strict=True))
            for _, r in g.groupby(["variant", "train_seed"])
        }
        if len(episodes) > 1:
            out.append(pair)
    return out


def p_value(x: np.ndarray) -> float:
    return float(wilcoxon(x, method="approx").pvalue) if np.any(x != 0) else 1.0


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values."""
    order = np.argsort(p)
    scaled = p[order] * np.arange(len(p), 0, -1)
    out = np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return out


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pair, variant), g in df.groupby(["pair", "variant"]):
        seeds = g.groupby("train_seed")["vs_prior"].mean()
        problems = g.groupby("problem_id")[["vs_prior", "vs_lossy"]].mean()
        by_fn = g.groupby("function")["vs_prior"].mean()
        rows.append(
            {
                "pair": pair,
                "variant": variant,
                "seeds": len(seeds),
                "problems": len(problems),
                "gain_vs_prior": problems["vs_prior"].mean(),
                "seed_sd": seeds.std(ddof=1) if len(seeds) > 1 else np.nan,
                "seeds_improved": f"{(seeds > 0).sum()}/{len(seeds)}",
                "functions_improved": f"{(by_fn > 0).sum()}/{len(by_fn)}",
                "p_holm": p_value(problems["vs_prior"].to_numpy()),
                "gain_vs_lossy": problems["vs_lossy"].mean(),
            }
        )
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_holm"].to_numpy())
    return out


def function_bootstrap(problems: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """95 % interval of each column's mean over problems, resampling functions.

    Problems of one function are related, so a function is drawn with all its problems.
    ``problems`` is indexed by (function, problem_id)."""
    by_fn = problems[cols].groupby("function")
    total, count = by_fn.sum().to_numpy(), by_fn.size().to_numpy()
    if len(count) < 2:
        return pd.DataFrame(np.nan, index=["lo", "hi"], columns=cols)
    draw = np.random.default_rng(0).integers(len(count), size=(N_BOOT, len(count)))
    means = total[draw].sum(axis=1) / count[draw].sum(axis=1)[:, None]
    return pd.DataFrame(np.percentile(means, [2.5, 97.5], axis=0), ["lo", "hi"], cols)


def gain_sources(df: pd.DataFrame, by: tuple[str, ...] = ()) -> pd.DataFrame:
    """Each step's AOCC gain with its interval, per pair and variant (and ``by``).

    ``learning_share`` is learning / (warm start + learning), in percent. It is left
    empty unless both are positive, as a share of mixed signs means nothing."""
    cols, rows = list(STEPS), []
    keys = ["pair", "variant", *by]
    for key, g in df.groupby(keys):
        problems = g.groupby(["function", "problem_id"])[cols].mean()
        mean, ci = problems.mean(), function_bootstrap(problems, cols)
        row = dict(zip(keys, key, strict=True)) | {"functions": g["function"].nunique()}
        for c in cols:
            row |= {c: mean[c], f"{c}_lo": ci.loc["lo", c], f"{c}_hi": ci.loc["hi", c]}
        warm, learned = mean["warm_start"], mean["learning"]
        both = warm > 0 and learned > 0
        row["learning_share"] = 100 * learned / (warm + learned) if both else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def gain_sources_table(sources: pd.DataFrame) -> str:
    """The same numbers with each interval next to its mean."""
    out = sources.drop(columns=[f"{c}_{e}" for c in STEPS for e in ("lo", "hi")])
    for c in STEPS:
        out[c] = [
            f"{m:+.4f}" + ("" if np.isnan(lo) else f" [{lo:+.4f}, {hi:+.4f}]")
            for m, lo, hi in zip(sources[c], sources[f"{c}_lo"], sources[f"{c}_hi"], strict=True)
        ]
    out["learning_share"] = ["-" if np.isnan(s) else f"{s:.0f}%" for s in sources["learning_share"]]
    return markdown_table(out)


def versus_alone(df: pd.DataFrame, by: tuple[str, ...] = ()) -> pd.DataFrame:
    """The translated run against each optimizer alone, per pair and variant (and
    ``by``): AOCC gain with its interval over functions, win rate over episodes (ties
    count half), and ``beats_both``, the share of problems (averaged over seeds) where
    it beats whichever of the two is better there. NaN where a run is missing."""
    rows = []
    for key, g in df.groupby(["pair", "variant", *by]):
        row = dict(zip(["pair", "variant", *by], key, strict=True))
        row["aocc_translated"] = g.groupby("problem_id")["aocc_translated"].mean().mean()
        for k in ALONE:
            col = f"vs_{k}"
            known = g[g[col].notna()]
            row |= dict.fromkeys((col, f"{col}_lo", f"{col}_hi", f"win_{k}"), np.nan)
            if known.empty:
                continue
            problems = known.groupby(["function", "problem_id"])[[col]].mean()
            ci = function_bootstrap(problems, [col])
            won = outcome(known["aocc_translated"], known[f"aocc_{k}"])
            row |= {
                col: problems[col].mean(),
                f"{col}_lo": ci.loc["lo", col],
                f"{col}_hi": ci.loc["hi", col],
                f"win_{k}": ((won == "win") + 0.5 * (won == "tie")).mean(),
            }
        both = g[[f"vs_{k}" for k in ALONE]].groupby(g["problem_id"]).mean().dropna()
        row["beats_both"] = (both > 0).all(axis=1).mean() if len(both) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def versus_alone_table(alone: pd.DataFrame) -> str:
    ends = [f"vs_{k}_{e}" for k in ALONE for e in ("lo", "hi")]
    out = alone.drop(columns=ends)

    def pct(v):
        return "-" if np.isnan(v) else f"{100 * v:.0f}%"

    for k in ALONE:
        col = f"vs_{k}"
        out[col] = [
            "-"
            if np.isnan(m)
            else f"{m:+.4f}" + ("" if np.isnan(lo) else f" [{lo:+.4f}, {hi:+.4f}]")
            for m, lo, hi in zip(alone[col], alone[f"{col}_lo"], alone[f"{col}_hi"], strict=True)
        ]
        out[f"win_{k}"] = alone[f"win_{k}"].map(pct)
    out["beats_both"] = alone["beats_both"].map(pct)
    return markdown_table(out)


def report(df: pd.DataFrame, summary: pd.DataFrame, note: str, missing: list[str]) -> str:
    md = ["# Post-training report\n"]
    if note:
        md.append(f"{note}\n")
    if missing:
        md.append(f"**Not evaluated (see the job logs):** {', '.join(missing)}\n")
    for pair in mismatched_pairs(df):
        md.append(
            f"**Warning, {pair}:** its runs were scored on different episodes (for example "
            "different `--switch-cdb`), so their gains are not directly comparable.\n"
        )
    md += [
        "Gains are AOCC differences; positive means the translation is better. "
        "`gain_vs_prior` is what learning adds; `gain_vs_lossy` also includes the computed "
        "prior. Targets without a prior (MadDE, PSO) have the population-only hand-off as "
        "their prior, so there the two agree.\n",
        markdown_table(summary),
        "## Where the gain comes from\n",
        "AOCC added by each step, with a 95 % interval over functions: handing over the "
        "`points`, the computed `warm_start`, and `learning`. They add up to the gain "
        "over a fresh target. `learning_share` is learning as a share of the last two, "
        "given only when both are positive. A `warm_start` near 0 is expected where the "
        "target computes the same estimate by itself from the points (UMDA, AMaLGaM) or "
        "has no prior (MadDE, PSO). Intervals over few functions are rough.\n",
        gain_sources_table(gain_sources(df)),
        "By dimension:\n",
        gain_sources_table(gain_sources(df, by=("dim",))),
        "## Switching versus a single optimizer\n",
        "The translated run against no switch at all: `source_only` is the same source run, "
        "not stopped at the switch; `target_only` is the target from the first evaluation, "
        "with the full budget (unlike the fresh target above, which only has the budget "
        "left after the switch). All are scored by AOCC on the evaluations after the "
        "switch. `win_*` are win rates over episodes; `beats_both` is the share of "
        "problems where switching beats the better of the two.\n",
    ]
    if df["vs_source_only"].isna().any():
        old = sorted(df.loc[df["vs_source_only"].isna(), "variant"].unique())
        md.append(
            f"**`source_only` is missing for:** {', '.join(old)} (evaluated before it was "
            "recorded). Rerun `hpc/post_training.sh` with `FORCE=1` to add it.\n"
        )
    md += [
        versus_alone_table(versus_alone(df)),
        "By dimension:\n",
        versus_alone_table(versus_alone(df, by=("dim",))),
    ]
    for pair, g in df.groupby("pair"):
        md.append(f"## {pair}\n")
        for title, key in (
            ("training seed", "train_seed"),
            ("function", "function"),
            ("dimension", "dim"),
        ):
            # Average a problem over seeds first, so every problem counts once.
            by = ["variant", key, "problem_id"]
            t = g.groupby(by)["vs_prior"].mean().groupby(["variant", key]).mean().unstack("variant")
            md += [f"Gain over the prior by {title}:\n", markdown_table(t.reset_index())]
    return "\n".join(md)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("csv", nargs="+")
    p.add_argument("--out-dir", default=None, help="write report.md and the CSVs here")
    p.add_argument("--note", default="", help="a line for the top of the report")
    p.add_argument("--missing", nargs="+", default=[], help="runs to list as not evaluated")
    args = p.parse_args()
    df = load(args.csv)
    summary = summarize(df)
    text = report(df, summary, args.note, args.missing)
    print(text)
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(text, encoding="utf-8")
        summary.to_csv(out / "summary.csv", index=False)
        gain_sources(df).to_csv(out / "gain_sources.csv", index=False)
        versus_alone(df).to_csv(out / "versus_alone.csv", index=False)


if __name__ == "__main__":
    main()
