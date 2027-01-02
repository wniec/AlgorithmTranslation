#!/usr/bin/env python
"""Compare trained runs over pairs, variants and training seeds, from eval CSVs.

    uv run python -m algorithm_translation.analysis.compare_variants results/*.csv [--out-dir DIR]

``hpc/post_training.sh`` runs it on every model. ``--out-dir`` also writes
``report.md``, ``summary.csv`` and ``gain_sources.csv``.

A file name is ``<variant>_s<seed>``; without ``_s<seed>`` the seed is 42, the default
of ``hpc/train.slurm``. Gains are AOCC differences (positive = the translated hand-off
is better). Variants of one pair are comparable only on the same episodes, which is
checked per training seed (with cross-validation different seeds can be different
folds, which hold out different functions).

Models of one variant that were tested on the same problems form a fold; a fixed split is
one fold. ``seeds`` counts the trained models over all ``folds``. Two spreads of the gain
are reported: ``seed_sd`` between the seeds of one fold (pooled over folds; empty with one
seed per fold), which is training randomness, and ``fold_sd`` between the folds' means,
which also contains how much their functions differ.

Two Wilcoxon signed-rank tests of the gain over the prior, Holm-corrected over all
rows: ``p_holm`` treats each held-out problem (averaged over seeds) as one sample;
problems of the same function are related, so it is optimistic. ``p_fn_holm`` treats
each BBOB function as one sample (its problems averaged), the more honest unit. It has
few samples on a fixed split (8 functions), but all 24 with ``--split cv`` folds.

``--reference VARIANT`` compares every other variant with that one: the difference in
gain over the prior on each problem set, and for BBOB a paired Wilcoxon test over the functions
(``p_vs_ref_holm``, Holm over all rows; written to ``versus_reference.csv``). Training
seeds are too few to be the test's samples (3 seeds can never reach p < 0.05), so
seeds enter as an average, and their spread is reported (``seed_sd``).

A test set with mixtures (``--mixture-fraction``) is reported as two: ``set`` is ``BBOB``
or ``MA-BBOB``. Mixtures are blends of the same few held-out functions, so they are not
independent samples of anything: they get means and the optimistic ``p_holm``, but no
test or interval over functions.

"Where the gain comes from" splits the AOCC gain over a fresh target into the three
steps that add up to it: handing over the points (population - cold), the computed warm
start (prior - population) and learning (translated - prior). All four hand-offs run on the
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

from algorithm_translation.analysis.data import BBOB, outcome, outcome_counts, read_episodes
from algorithm_translation.cli.analyze import OUTCOME_NOTE, markdown_table
from algorithm_translation.evaluation.heldout import REFERENCES

DEFAULT_SEED = 42
# Step -> (hand-off with it, hand-off without it); the steps sum to translated - cold.
STEPS = {
    "points": ("population", "cold"),
    "warm_start": ("prior", "population"),
    "learning": ("translated", "prior"),
}
N_BOOT = 2000


def load(paths: list[str]) -> pd.DataFrame:
    frames = []
    for path in paths:
        stem = Path(path).stem
        m = re.fullmatch(r"(.+)_s(\d+)((?:_.*)?)", stem)
        variant, seed = (m[1] + m[3], int(m[2])) if m else (stem, DEFAULT_SEED)
        df = read_episodes(path).assign(variant=variant, train_seed=seed)
        df["pair"] = df["source"] + "->" + df["target"]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["vs_prior"] = df["aocc_translated"] - df["aocc_prior"]
    df["vs_population"] = df["aocc_translated"] - df["aocc_population"]
    for step, (with_it, without) in STEPS.items():
        df[step] = df[f"aocc_{with_it}"] - df[f"aocc_{without}"]
    for k in REFERENCES:
        df[f"vs_{k}"] = df["aocc_translated"] - df[f"aocc_{k}"]
    return df


def mismatched_pairs(df: pd.DataFrame) -> list[str]:
    """Pairs whose variants were scored on different episodes for the same training
    seed. The source run before the switch does not depend on the model, so its result
    identifies the episode. Different seeds may differ (cross-validation folds hold
    out different functions); the variants of one seed must agree."""
    out = []
    for pair, g in df.groupby("pair"):
        for _, s in g.groupby("train_seed"):
            episodes = {
                frozenset(zip(r["problem_id"], r["best_after_warmup"].round(6), strict=True))
                for _, r in s.groupby("variant")
            }
            if len(episodes) > 1:
                out.append(pair)
                break
    return out


def p_value(x: np.ndarray) -> float:
    return float(wilcoxon(x, method="approx").pvalue) if np.any(x != 0) else 1.0


def p_value_small(x: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value for a few samples (exact when scipy
    can); 1 when there are fewer than two non-zero ones."""
    x = np.asarray(x, dtype=float)
    return float(wilcoxon(x).pvalue) if np.count_nonzero(x) >= 2 else 1.0


def function_gains(g: pd.DataFrame, col: str = "vs_prior") -> pd.Series:
    """Mean of ``col`` per BBOB function: each problem averaged over seeds first,
    then the problems of a function averaged. One sample per function, the unit
    the function-level tests treat as independent."""
    return g.groupby(["function", "problem_id"])[col].mean().groupby("function").mean()


def problem_gains(g: pd.DataFrame) -> pd.Series:
    """Mean gain over the prior per problem, over its seeds."""
    return g.groupby("problem_id")["vs_prior"].mean()


def versus_reference(df: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Each variant against ``reference`` (a variant name), per pair: the mean over
    the problems both were scored on, per problem set.

    BBOB: the difference in gain over the prior averaged over functions, how many
    functions it is better on, and a paired two-sided Wilcoxon test over them,
    Holm-corrected over all rows. MA-BBOB: averaged over problems, without a test, as
    mixtures of the same few functions are not independent."""
    rows = []
    for (pair, problem_set), g in df.groupby(["pair", "set"]):
        if reference not in set(g["variant"]):
            continue
        bbob = problem_set == BBOB
        gains = function_gains if bbob else problem_gains
        ref_rows = g[g["variant"] == reference]
        for variant, v in g.groupby("variant"):
            if variant == reference:
                continue
            by_problem = (problem_gains(v) - problem_gains(ref_rows)).dropna()
            diff = (gains(v) - gains(ref_rows)).dropna()
            rows.append(
                {
                    "pair": pair,
                    "variant": variant,
                    "set": problem_set,
                    "functions": len(diff) if bbob else "-",
                    "diff_vs_ref": diff.mean() if len(diff) else np.nan,
                    "functions_better": f"{(diff > 0).sum()}/{len(diff)}" if bbob else "-",
                    "problems_better": f"{(by_problem > 0).sum()}/{len(by_problem)}",
                    "p_vs_ref_holm": p_value_small(diff.to_numpy()) if bbob else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    if len(out):
        out["p_vs_ref_holm"] = holm(out["p_vs_ref_holm"].to_numpy())
    return out


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values; NaN (no test) stays NaN and does not count."""
    out = np.full(len(p), np.nan)
    order = np.argsort(p)[: np.count_nonzero(~np.isnan(p))]
    scaled = p[order] * np.arange(len(order), 0, -1)
    out[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return out


def spread(g: pd.DataFrame) -> dict:
    """Folds of one variant's models, and the spread of their mean gain over the prior
    between the seeds of a fold (pooled) and between folds."""
    models = g.groupby("train_seed").agg(
        gain=("vs_prior", "mean"), problems=("problem_id", lambda ids: frozenset(ids))
    )
    folds = models.groupby("problems")["gain"]
    dof = len(models) - folds.ngroups
    squares = ((models["gain"] - folds.transform("mean")) ** 2).sum()
    return {
        "folds": folds.ngroups,
        "seed_sd": np.sqrt(squares / dof) if dof else np.nan,
        "fold_sd": folds.mean().std(ddof=1) if folds.ngroups > 1 else np.nan,
    }


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pair, variant, problem_set), g in df.groupby(["pair", "variant", "set"]):
        bbob = problem_set == BBOB
        seeds = g.groupby("train_seed")["vs_prior"].mean()
        problems = g.groupby("problem_id")[["vs_prior", "vs_population"]].mean()
        by_fn = function_gains(g)
        sd = spread(g)
        rows.append(
            {
                "pair": pair,
                "variant": variant,
                "set": problem_set,
                "seeds": len(seeds),
                "folds": sd["folds"],
                "problems": len(problems),
                "gain_vs_prior": problems["vs_prior"].mean(),
                "seed_sd": sd["seed_sd"],
                "fold_sd": sd["fold_sd"],
                "seeds_improved": f"{(seeds > 0).sum()}/{len(seeds)}",
                "functions_improved": f"{(by_fn > 0).sum()}/{len(by_fn)}" if bbob else "-",
                "p_holm": p_value(problems["vs_prior"].to_numpy()),
                "p_fn_holm": p_value_small(by_fn.to_numpy()) if bbob else np.nan,
                "gain_vs_population": problems["vs_population"].mean(),
            }
        )
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_holm"].to_numpy())
    out["p_fn_holm"] = holm(out["p_fn_holm"].to_numpy())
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
    """Each step's AOCC gain with its interval, per pair, variant and set (and ``by``).

    ``learning_share`` is learning / (warm start + learning), in percent. It is left
    empty unless both are positive, as a share of mixed signs means nothing."""
    cols, rows = list(STEPS), []
    keys = ["pair", "variant", "set", *by]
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
    """The translated run against each optimizer alone, per pair, variant and set
    (and ``by``): AOCC gain with its interval over functions, win rate over episodes (ties
    count half), and ``beats_both``, the share of problems (averaged over seeds) where
    it beats whichever of the two is better there. NaN where a run is missing."""
    rows = []
    keys = ["pair", "variant", "set", *by]
    for key, g in df.groupby(keys):
        row = dict(zip(keys, key, strict=True))
        row["aocc_translated"] = g.groupby("problem_id")["aocc_translated"].mean().mean()
        for k in REFERENCES:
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
        both = g[[f"vs_{k}" for k in REFERENCES]].groupby(g["problem_id"]).mean().dropna()
        row["beats_both"] = (both > 0).all(axis=1).mean() if len(both) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def versus_alone_table(alone: pd.DataFrame) -> str:
    ends = [f"vs_{k}_{e}" for k in REFERENCES for e in ("lo", "hi")]
    out = alone.drop(columns=ends)

    def pct(v):
        return "-" if np.isnan(v) else f"{100 * v:.0f}%"

    for k in REFERENCES:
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


def report(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    note: str,
    missing: list[str],
    versus_ref: pd.DataFrame | None = None,
    reference: str | None = None,
) -> str:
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
        "`gain_vs_prior` is what learning adds; `gain_vs_population` also includes the computed "
        "prior. Targets without a prior (PSO) have the population-only hand-off as "
        "their prior, so there the two agree. `p_holm` tests the gain over the prior with "
        "each held-out problem as a sample (optimistic: problems of one function are "
        "related), `p_fn_holm` with each function as a sample. `seeds` counts the trained models; "
        "`seed_sd` is the spread between seeds of the same fold (empty with one seed per "
        "fold), `fold_sd` the spread between folds, which test different functions. `set`: the "
        "plain BBOB problems and the mixtures of them are scored apart; mixtures blend the same "
        "few functions, so they have no test or interval over functions.\n",
        markdown_table(summary),
    ]
    if versus_ref is not None and len(versus_ref):
        md += [
            f"## Versus the reference `{reference}`\n",
            "Difference in gain over the prior (positive = better than the reference), on "
            "BBOB problems (averaged over functions, with a paired Wilcoxon test over them, "
            "Holm-corrected over all rows) and on MA-BBOB mixtures (averaged over problems, "
            "without a test).\n",
            markdown_table(versus_ref),
        ]
    elif reference:
        md.append(f"**Reference `{reference}` not found among the variants.**\n")
    md += [
        "## Wins, ties and losses\n",
        OUTCOME_NOTE,
        markdown_table(outcome_counts(df, ["pair", "variant", "set"])),
        "## Where the gain comes from\n",
        "AOCC added by each step, with a 95 % interval over functions: handing over the "
        "`points`, the computed `warm_start`, and `learning`. They add up to the gain "
        "over a fresh target. `learning_share` is learning as a share of the last two, "
        "given only when both are positive. A `warm_start` near 0 is expected where the "
        "target computes the same estimate by itself from the points (UMDA, AMaLGaM) or "
        "has no prior (PSO), and for MadDE, whose prior only copies the points into its "
        "archive. Intervals over few functions are rough.\n",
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
            keys = ["set", key] if key != "function" else [key]
            t = g.groupby(["variant", *keys, "problem_id"])["vs_prior"].mean()
            t = t.groupby(["variant", *keys]).mean().unstack("variant")
            md += [f"Gain over the prior by {title}:\n", markdown_table(t.reset_index())]
    return "\n".join(md)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("csv", nargs="+")
    p.add_argument("--out-dir", default=None, help="write report.md and the CSVs here")
    p.add_argument("--note", default="", help="a line for the top of the report")
    p.add_argument("--missing", nargs="+", default=[], help="runs to list as not evaluated")
    p.add_argument(
        "--reference",
        default=None,
        help="a variant to test every other one against (paired Wilcoxon over functions)",
    )
    args = p.parse_args()
    df = load(args.csv)
    summary = summarize(df)
    vref = versus_reference(df, args.reference) if args.reference else None
    text = report(df, summary, args.note, args.missing, vref, args.reference)
    print(text)
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(text, encoding="utf-8")
        summary.to_csv(out / "summary.csv", index=False)
        gain_sources(df).to_csv(out / "gain_sources.csv", index=False)
        outcome_counts(df, ["pair", "variant", "set"]).to_csv(out / "outcomes.csv", index=False)
        versus_alone(df).to_csv(out / "versus_alone.csv", index=False)
        if vref is not None and len(vref):
            vref.to_csv(out / "versus_reference.csv", index=False)


if __name__ == "__main__":
    main()
