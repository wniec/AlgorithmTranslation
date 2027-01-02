"""Load training runs and evaluation episodes into tidy tables.

Three sources:

* a **training run** on disk, named by its ``--out`` checkpoint (or that path
  without ``.pt``): the per-update metrics in ``<stem>.metrics.jsonl`` (written
  by the trainer) and, for runs older than that file, the held-out scores
  stored in each autosave ``<stem>_upd#####.pt``;
* a **W&B run** (``entity/project/run_id``), for runs only logged there;
* an **eval CSV** written by ``uv run eval --save``: one row per episode.

Update numbers are *updates completed* (1-based), the numbering of the
autosave file names, for both the training curves and the checkpoint evals.
"""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from algorithm_translation.evaluation.ert import ert
from algorithm_translation.evaluation.heldout import AOCC_TIE_TOL, HANDOFFS, REFERENCES

# Logged key prefix -> split name used in the tables.
EVAL_SPLITS = {"eval": "held-out", "eval_train": "held-in"}
_CKPT_RE = re.compile(r"_upd(\d+)\.pt$")
_FE_RE = re.compile(rf"^fe_({'|'.join(HANDOFFS + REFERENCES)})_(\d+e[+-]\d+)$")


@dataclass
class Run:
    """One training run. ``history``: one row per update, a column per
    training metric. ``evals``: long format, columns ``update``, ``split``
    (held-out / held-in), ``direction`` (``MADDE_to_CMAES`` or ``mean``),
    ``metric`` (e.g. ``reward/relative``, ``by_fn/f02/reward/relative``) and
    ``value``."""

    label: str
    history: pd.DataFrame
    evals: pd.DataFrame
    config: dict = field(default_factory=dict)
    source: str = ""


def run_stem(path: str) -> str:
    """``models/x.pt``, ``models/x`` and ``models/x.metrics.jsonl`` -> ``models/x``."""
    for ext in (".metrics.jsonl", ".pt"):
        if path.endswith(ext):
            return path[: -len(ext)]
    return path


def _is_eval_record(rec: dict) -> bool:
    return any(k.split("/", 1)[0] in EVAL_SPLITS for k in rec if "/" in k)


def split_records(records: list[dict], step_key: str = "update"):
    """Logged records -> (training history, long eval table). The loggers store
    the 0-based update index; both outputs are shifted to updates completed."""
    train, evals = [], []
    for rec in records:
        step = rec.get(step_key)
        if step is None:
            continue
        done = int(step) + 1
        if _is_eval_record(rec):
            evals.extend(_eval_rows(rec, done))
        else:
            row = {k: v for k, v in rec.items() if _is_number(v)}
            row["update"] = done
            train.append(row)
    history = pd.DataFrame(train)
    if not history.empty:
        history = history.groupby("update", as_index=False).last().sort_values("update")
    return history, _evals_frame(evals)


def _is_number(v) -> bool:
    return isinstance(v, (int, float, np.number)) and not isinstance(v, bool)


def _eval_rows(rec: dict, update: int) -> list[dict]:
    """``eval/MADDE_to_CMAES/reward/relative`` -> one long-format row."""
    rows = []
    for key, value in rec.items():
        prefix, _, rest = key.partition("/")
        if prefix not in EVAL_SPLITS or "/" not in rest or not _is_number(value):
            continue  # also skips eval/seconds
        direction, _, metric = rest.partition("/")
        rows.append(
            {
                "update": update,
                "split": EVAL_SPLITS[prefix],
                "direction": direction,
                "metric": current_names(metric),
                "value": float(value),
            }
        )
    return rows


def _evals_frame(rows: list[dict]) -> pd.DataFrame:
    cols = ["update", "split", "direction", "metric", "value"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(["split", "direction", "metric", "update"], ignore_index=True)


def read_metrics_jsonl(path: str) -> tuple[dict, list[dict]]:
    config, records = {}, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "_config" in rec:
                config = rec["_config"]
            else:
                records.append(rec)
    return config, records


def checkpoint_paths(stem: str) -> list[tuple[int, str]]:
    """The autosaves ``<stem>_upd#####.pt``, sorted by update."""
    out = []
    for p in glob.glob(glob.escape(stem) + "_upd*.pt"):
        m = _CKPT_RE.search(p)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def checkpoint_evals(stem: str) -> pd.DataFrame:
    """The held-out scores each autosave stores under ``ckpt["eval"]``."""
    import torch

    rows = []
    for update, path in checkpoint_paths(stem):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ev = ckpt.get("eval") if isinstance(ckpt, dict) else None
        if ev:
            rows.extend(_eval_rows(ev, int(ev.get("update", update))))
    return _evals_frame(rows)


def load_run(path: str, label: str | None = None) -> Run:
    """A training run from its ``--out`` path (see the module docstring)."""
    stem = run_stem(path)
    jsonl = stem + ".metrics.jsonl"
    config, history, evals = {}, pd.DataFrame(), _evals_frame([])
    if os.path.exists(jsonl):
        config, records = read_metrics_jsonl(jsonl)
        history, evals = split_records(records)
    if evals.empty:
        evals = checkpoint_evals(stem)
    if history.empty and evals.empty:
        raise FileNotFoundError(
            f"no metrics for run {path!r}: expected {jsonl} or autosaves {stem}_upd*.pt"
        )
    return Run(label or os.path.basename(stem), history, evals, config, source=path)


def load_wandb_run(run_path: str, label: str | None = None) -> Run:
    """A run's full history from W&B (``entity/project/run_id``); needs the
    credentials in ``.env``."""
    import wandb

    from algorithm_translation import tracking  # noqa: F401  (loads .env)

    run = wandb.Api().run(run_path)
    history, evals = split_records(list(run.scan_history()))
    return Run(label or run.name, history, evals, dict(run.config), source=run_path)


# --------------------------------------------------------------------------- #
# eval episodes (uv run eval --save)
# --------------------------------------------------------------------------- #


# The two kinds of held-out problems, always reported apart: mixtures are blends of the
# same few functions and outnumber the plain problems at a high --mixture-fraction.
BBOB, MA_BBOB = "BBOB", "MA-BBOB"


def with_set(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` with the problem set of each episode (``set``), from its ``function``."""
    if "set" in df or "function" not in df:
        return df
    return df.assign(set=np.where(df["function"] == "mix", MA_BBOB, BBOB))


def current_names(name: str) -> str:
    """The **population** hand-off was called ``lossy`` in older files."""
    return name.replace("lossy", "population")


def read_episodes(path: str) -> pd.DataFrame:
    """One eval CSV (``uv run eval --save``), with the ``set`` of each episode."""
    return with_set(pd.read_csv(path).rename(columns=current_names))


def load_episodes(paths: list[str], labels: list[str] | None = None) -> pd.DataFrame:
    """Concatenate eval CSVs, adding ``label`` (the file name unless given),
    ``direction`` and the per-episode differences used by the summaries."""
    frames = []
    for i, path in enumerate(paths):
        df = read_episodes(path)
        label = labels[i] if labels and i < len(labels) else os.path.splitext(
            os.path.basename(path)
        )[0]
        df.insert(0, "label", label)
        df["_file"] = i  # which input file: tells apart two files with one label
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["direction"] = df["source"] + "_to_" + df["target"]
    if {"aocc_translated", "aocc_prior"} <= set(df.columns):
        df["aocc_diff"] = df["aocc_translated"] - df["aocc_prior"]
    return df


def outcome(a: pd.Series, b: pd.Series) -> pd.Series:
    """Per episode ``win`` / ``tie`` / ``loss`` of AOCC ``a`` against ``b``
    (higher AOCC is better; ties within ``AOCC_TIE_TOL``, as in training)."""
    d = a - b
    return pd.Series(
        np.where(d.abs() <= AOCC_TIE_TOL, "tie", np.where(d > 0, "win", "loss")), index=a.index
    )


def outcome_counts(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Wins, ties and losses of the translated hand-off by AOCC, per ``keys`` and
    baseline run (``vs``).

    ``wins`` / ``ties`` / ``losses`` count problems, each by its mean AOCC difference
    over all its episodes (optimizer seeds and trained models), so a problem counts once
    however often it was run; ``episode_*`` count the single episodes."""
    rows = []
    for key, g in df.groupby(keys, sort=False):
        for k in (*HANDOFFS, *REFERENCES):
            if k == "translated" or f"aocc_{k}" not in g:
                continue
            known = g[g[f"aocc_{k}"].notna()]
            if known.empty:
                continue
            means = known.groupby("problem_id")[["aocc_translated", f"aocc_{k}"]].mean()
            row = dict(zip(keys, key, strict=True)) | {"vs": k}
            for prefix, t in (("", means), ("episode_", known)):
                n = outcome(t["aocc_translated"], t[f"aocc_{k}"]).value_counts()
                for kind, name in (("win", "wins"), ("tie", "ties"), ("loss", "losses")):
                    row[f"{prefix}{name}"] = int(n.get(kind, 0))
            rows.append(row)
    return pd.DataFrame(rows)


def episode_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per (label, direction, BBOB function) and over each problem set (``all``, with
    the ``set``; BBOB and mixtures are never pooled): the
    episode and problem counts, mean AOCC gain over the prior with a 95% CI
    half-width (over problems, each averaged over its seeds),
    win rate against the prior (ties count half, as ``win_rate/aocc_vs_prior``)
    and the tie rate."""
    if df.empty or "aocc_diff" not in df:
        return pd.DataFrame()
    df = df.assign(
        _out=outcome(df["aocc_translated"], df["aocc_prior"]),
    )
    rows = []
    for (label, direction), g in df.groupby(["label", "direction"], sort=False):
        plain = g[g["set"] == BBOB]
        groups = [(BBOB, fn, gg) for fn, gg in plain.groupby("function")]
        groups += [(name, "all", gg) for name, gg in g.groupby("set")]  # BBOB, MA-BBOB
        for name, fn, gg in groups:
            d = gg["aocc_diff"].to_numpy(float)
            n = len(d)
            # Seeds of one problem share its switch point: the CI treats the
            # problem (its mean over seeds) as the independent unit.
            per_problem = gg.groupby("problem_id")["aocc_diff"].mean().to_numpy(float)
            k = len(per_problem)
            se = per_problem.std(ddof=1) / np.sqrt(k) if k > 1 else np.nan
            out = gg["_out"]
            rows.append(
                {
                    "label": label,
                    "direction": direction,
                    "set": name,
                    "function": fn,
                    "episodes": n,
                    "problems": k,
                    "reward_relative": d.mean(),
                    "ci95": 1.96 * se,
                    "win_rate_vs_prior": ((out == "win") + 0.5 * (out == "tie")).mean(),
                    "tie_rate_vs_prior": (out == "tie").mean(),
                }
            )
    return pd.DataFrame(rows)


def ert_table(df: pd.DataFrame, by: tuple[str, ...] = ("function", "dim")) -> pd.DataFrame:
    """Expected Running Time per (label, direction, set, *by, target), one row per
    group and target, coarsest target first.

    ``ert_<run>`` (each hand-off, and each optimizer alone) is in FEs per
    dimension, so dimensions can be pooled: the FEs spent by all runs (failed
    runs their whole budget) over the number of successes, ``inf`` when no run
    succeeded. ``success_<run>`` is the share of runs that succeeded, ``before_switch``
    the share that had reached the target before the hand-off, where the hand-offs
    cannot differ, and
    ``speedup_vs_prior`` is ``ert_prior / ert_translated`` (> 1: translated is
    faster; ``inf`` / 0: only translated / only the prior succeeded; NaN: neither).
    The optimizers alone are NaN for episodes evaluated without them.
    Empty for eval CSVs saved before the FE columns existed."""
    cols = {}  # target -> {run: column}
    for c in df.columns:
        if m := _FE_RE.match(c):
            cols.setdefault(float(m.group(2)), {})[m.group(1)] = c
    if df.empty or not cols:
        return pd.DataFrame()
    df = with_set(df)
    rows = []
    keys = ["label", "direction", "set", *by]
    for key, g in df.groupby(keys, sort=False):
        for target in sorted(cols, reverse=True):
            # An input without the columns (older CSV) or without an optimum is NaN.
            gg = g.dropna(subset=[c for k, c in cols[target].items() if k in HANDOFFS])
            if gg.empty:
                continue
            dim = gg["dim"].to_numpy(float)
            row = {**dict(zip(keys, key, strict=True)), "target": target, "runs": len(gg)}
            fe = {k: gg[c].to_numpy(float) for k, c in cols[target].items()}
            for k, v in fe.items():
                if np.isnan(v).any():
                    row[f"ert_{k}"] = row[f"success_{k}"] = np.nan
                    continue
                row[f"ert_{k}"], n_succ = ert(v / dim, gg["max_fe"].to_numpy(float) / dim)
                row[f"success_{k}"] = n_succ / len(gg)
            row["before_switch"] = (fe["translated"] <= gg["switch_fe"].to_numpy(float)).mean()
            row["speedup_vs_prior"] = _speedup(row["ert_prior"], row["ert_translated"])
            rows.append(row)
    return pd.DataFrame(rows)


def _speedup(prior: float, translated: float) -> float:
    if np.isinf(translated):
        return np.nan if np.isinf(prior) else 0.0
    return prior / translated


def ert_summary(df: pd.DataFrame) -> pd.DataFrame:
    """``ert_table`` over all episodes of each (label, direction, set), with the
    speedup taken per function and dimension instead of from the pooled ERTs,
    which the hardest functions dominate: ``speedup_vs_prior`` is the geometric
    mean over the ``cells`` (function x dimension) where both hand-offs reached
    the target; ``only_translated`` / ``only_prior`` count the cells where just
    one of them did."""
    pooled = ert_table(df, by=())
    if pooled.empty:
        return pooled
    rows = []
    for (label, direction, problem_set, target), g in ert_table(df).groupby(
        ["label", "direction", "set", "target"], sort=False
    ):
        s = g["speedup_vs_prior"].to_numpy(float)
        both = s[np.isfinite(s) & (s > 0)]
        rows.append(
            {
                "label": label,
                "direction": direction,
                "set": problem_set,
                "target": target,
                "speedup_vs_prior": np.exp(np.log(both).mean()) if len(both) else np.nan,
                "cells": len(both),
                "only_translated": int(np.isposinf(s).sum()),
                "only_prior": int((s == 0).sum()),
            }
        )
    return pooled.drop(columns="speedup_vs_prior").merge(
        pd.DataFrame(rows), on=["label", "direction", "set", "target"]
    )


# --------------------------------------------------------------------------- #
# run summaries
# --------------------------------------------------------------------------- #

KEY_METRICS = (
    "reward/relative",
    "win_rate/aocc_vs_prior",
    "win_rate/translated_vs_population",
    "log10_prec/translated",
)


def eval_wide(run: Run, split: str, direction: str) -> pd.DataFrame:
    """One split/direction's checkpoint evals: a row per update, a column per
    metric."""
    e = run.evals
    e = e[(e["split"] == split) & (e["direction"] == direction)]
    if e.empty:
        return pd.DataFrame()
    return e.pivot_table(index="update", columns="metric", values="value").reset_index()


def eval_directions(run: Run) -> list[str]:
    """The directions with evals; ``mean`` (the average over two directions, in
    older runs that trained both) last."""
    dirs = sorted(set(run.evals["direction"]))
    return [d for d in dirs if d != "mean"] + (["mean"] if "mean" in dirs else [])


def run_summary(runs: list[Run], tail: int = 10) -> pd.DataFrame:
    """Per run x split x direction: the last checkpoint's key metrics. (Not the
    best checkpoint's: picking it by its held-out score would make that score optimistic,
    as nothing else is held out to judge the pick.) Training columns: the mean return
    over the last ``tail`` updates and its peak (``tail``-update rolling mean)."""
    rows = []
    for run in runs:
        h = run.history
        train = {"updates": int(h["update"].max()) if not h.empty else 0}
        if "mean_return" in h:
            r = h["mean_return"].astype(float)
            train["train_return_last"] = r.tail(tail).mean()
            roll = r.rolling(tail, min_periods=1).mean()
            train["train_return_peak"] = roll.max()
            train["train_return_peak_update"] = int(h["update"].iloc[int(roll.to_numpy().argmax())])
        if run.evals.empty:
            rows.append({"run": run.label, **train})
            continue
        for split in sorted(set(run.evals["split"]), reverse=True):  # held-out first
            for direction in eval_directions(run):
                w = eval_wide(run, split, direction)
                if w.empty:
                    continue
                last = w.iloc[-1]
                row = {"run": run.label, **train, "split": split, "direction": direction}
                row["checkpoints"] = len(w)
                for m in KEY_METRICS:
                    if m in w:
                        row[f"last {m}"] = last[m]
                rows.append(row)
    return pd.DataFrame(rows)
