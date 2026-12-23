"""Evaluate a trained translator: does the learned hand-off beat the default?

    uv run eval PSO CMAES --model models/PSO_CMAES_grpo.pt [options]

On each held-out problem the source optimizer warms up to a switch point drawn
as in training, then the target runs the rest of the budget under four
hand-offs (see ``algorithm_translation.evaluation.heldout``):

* **translated** — the source state run through the trained translator;
* **prior**      — the hand-off available without a network: the computed warm start
  for a target that has one, the population only otherwise;
* **population** — only the shared population (positions / values / best);
* **cold**       — a fresh target that ignores the source, with the budget left.

Two runs without a switch show whether switching pays off at all: **source_only**
(the source run simply goes on) and **target_only** (the target from the start).

Success = translated beats the prior: what the network adds, by the AOCC it is trained
on. With ``--save results/run.csv`` every
episode (one row per problem x seed) is also written to a CSV that
``uv run analyze --eval results/run.csv`` turns into figures and tables.

``--analyze DIR`` does the whole analysis in one command. After the evaluation it
writes to DIR the episodes CSV and the ``uv run analyze`` output (with the training
curves, when the run's metrics are next to the checkpoint), and to DIR/behaviour the
output of ``algorithm_translation.analysis.behaviour_analysis`` on the same
episodes: convergence dynamics, decoded CMA-ES geometry and the latent
space. The latter needs the ``analysis`` dependency group:
``uv run --group analysis eval ... --analyze DIR``.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from algorithm_translation.analysis.data import load_run
from algorithm_translation.cli import (
    ALGO_CHOICES,
    add_population_args,
    analyze,
    make_parser,
    population_sizes,
)
from algorithm_translation.cli.scenario import add_scenario_args, resolve_test_ids
from algorithm_translation.evaluation.heldout import (
    HANDOFFS,
    REFERENCES,
    evaluate_heldout,
    function_label,
    heldout_metrics,
)
from algorithm_translation.suite import problem_dim
from algorithm_translation.train_loop import (
    load_checkpoint_split,
    load_translator,
    resolve_model_path,
)

BEHAVIOUR_MODULE = "algorithm_translation.analysis.behaviour_analysis"


def summarize(rows, translator):
    if not rows:
        print("no evaluable problems")
        return
    runs = HANDOFFS + REFERENCES
    print(f"\n=== {translator.algo_a} -> {translator.algo_b}  ({len(rows)} episodes) ===")
    for k in runs:
        best = np.array([r[f"best_{k}"] for r in rows])
        print(f"  {k:11s} best_y: mean={best.mean():.4g}  median={np.median(best):.4g}")
    # What training optimizes: AOCC against the prior (ties count half).
    m = heldout_metrics(rows)
    print(
        f"  AOCC vs prior: reward/relative={m['reward/relative']:+.4f}  "
        f"win_rate={m['win_rate/aocc_vs_prior']:.3f}  "
        f"ties={m['tie_rate/aocc_vs_prior']:.3f}"
    )
    for k in ("population", "cold", *REFERENCES):
        gain = np.mean([r["aocc_translated"] - r[f"aocc_{k}"] for r in rows])
        print(f"  AOCC vs {k}: gain={gain:+.4f}  win_rate={m[f'win_rate/aocc_vs_{k}']:.3f}")
    for f in sorted({k.split("/")[1] for k in m if k.startswith("by_fn/")}):
        print(
            f"    {f}: reward/relative={m[f'by_fn/{f}/reward/relative']:+.4f}  "
            f"win_rate={m[f'by_fn/{f}/win_rate/aocc_vs_prior']:.3f}"
        )


def rows_frame(rows, translator, model: str) -> pd.DataFrame:
    """All episodes as one table: the ``play_episode`` row fields plus
    ``source``, ``target``, ``model``, ``function`` (fNN / mix) and ``dim``."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.insert(0, "target", translator.algo_b)
    df.insert(0, "source", translator.algo_a)
    df["model"] = model
    df["function"] = [function_label(p) for p in df["problem_id"]]
    df["dim"] = [problem_dim(p) for p in df["problem_id"]]
    return df


def analyze_episodes(model: str, csv: str, out_dir: str) -> None:
    """``uv run analyze`` on the saved episodes, plus the training run itself
    when its metrics are next to the checkpoint."""
    runs = [model]
    try:
        load_run(model)
    except FileNotFoundError as exc:
        print(f"no training curves: {exc}")
        runs = []
    analyze.main([*runs, "--eval", csv, "--out-dir", out_dir])


def behaviour_command(args, model: str) -> list[str]:
    """The ``analysis.behaviour_analysis`` call that covers the same episodes as this
    evaluation (both take the same option names, except ``--reps``)."""
    cmd = [sys.executable, "-m", BEHAVIOUR_MODULE, args.algo_a, args.algo_b, "--model", model]
    cmd += ["--eval-reps", str(args.reps), "--out-dir", os.path.join(args.analyze, "behaviour")]
    not_shared = {"algo_a", "algo_b", "model", "reps", "save", "analyze"}
    for name, value in vars(args).items():
        if name in not_shared or value is None:
            continue
        values = value if isinstance(value, (list, tuple)) else [value]
        cmd += ["--" + name.replace("_", "-"), *map(str, values)]
    return cmd


def parse_args(argv=None):
    p = make_parser(description=__doc__)
    p.add_argument("algo_a", choices=ALGO_CHOICES)
    p.add_argument("algo_b", choices=ALGO_CHOICES)
    p.add_argument(
        "--model",
        default=None,
        help="translator checkpoint (default: models/<A>_<B>_grpo.pt)",
    )
    add_scenario_args(p, for_eval=True)
    p.add_argument(
        "--fe-multiplier", type=int, default=1000, help="budget in FEs per dimension, as trained"
    )
    add_population_args(p)
    p.add_argument(
        "--max-problems",
        type=int,
        default=0,
        help="score only a random subset of this many held-out problems (fixed by "
        "--seed); default 0 = the whole test set",
    )
    p.add_argument(
        "--switch-cdb",
        type=float,
        default=None,
        help="switch-point warp, as the trainer's --switch-cdb. Default: the "
        "value stored in the checkpoint (1.0 if it has none)",
    )
    p.add_argument(
        "--reps",
        type=int,
        default=5,
        help="optimizer seeds each episode is re-run with (same problem and "
        "switch point); all runs are reported and saved (default: 5)",
    )
    p.add_argument(
        "--save",
        default=None,
        metavar="CSV",
        help="write every episode to this CSV, the input of `uv run analyze --eval`",
    )
    p.add_argument(
        "--analyze",
        default=None,
        metavar="DIR",
        help="then run `uv run analyze` on these episodes and the training run, and "
        "the behaviour analysis (dynamics, geometry, latent space), writing to "
        "DIR and DIR/behaviour (episodes go to DIR/eval.csv unless --save is given). "
        "Needs the analysis group: `uv run --group analysis eval ...`",
    )
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    if args.analyze is not None:
        if importlib.util.find_spec("plotly") is None:
            p.error("--analyze needs plotly: use `uv run --group analysis eval ...`")
        if args.save is None:
            args.save = os.path.join(args.analyze, "eval.csv")
    return args


def main(argv=None):
    args = parse_args(argv)
    # Create the output folders first: a bad path should fail before the evaluation.
    for folder in (args.analyze, args.save and os.path.dirname(args.save)):
        if folder:
            os.makedirs(folder, exist_ok=True)
    model = resolve_model_path(args.model, args.algo_a, args.algo_b)
    translator = load_translator(model, device=args.device)
    if (translator.algo_a, translator.algo_b) != (args.algo_a, args.algo_b):
        raise SystemExit(f"{model} translates {translator.algo_a} -> {translator.algo_b}")
    print(f"loaded translator {translator.algo_a}->{translator.algo_b} from {model}")

    ckpt_split = load_checkpoint_split(model)
    test_ids = resolve_test_ids(args, ckpt_split)
    switch_cdb = args.switch_cdb
    if switch_cdb is None:
        switch_cdb = float((ckpt_split or {}).get("switch_cdb") or 1.0)

    n_source, n_target = population_sizes(args)
    _, rows = evaluate_heldout(
        translator,
        test_ids,
        seed=args.seed,
        max_problems=args.max_problems or None,
        progress=True,
        seed_reps=args.reps,
        fe_multiplier=args.fe_multiplier,
        n_source=n_source,
        n_target=n_target,
        switch_cdb=switch_cdb,
        source_only=True,
    )
    summarize(rows, translator)
    if args.save:
        df = rows_frame(rows, translator, str(model))
        df.to_csv(args.save, index=False)
        print(f"\nsaved {len(df)} episodes to {args.save}")
        if args.analyze is not None and not df.empty:
            analyze_episodes(str(model), args.save, args.analyze)
            print("\nbehaviour analysis (re-runs the episodes, recording trajectories)", flush=True)
            subprocess.run(behaviour_command(args, str(model)), check=True)


if __name__ == "__main__":
    main()
