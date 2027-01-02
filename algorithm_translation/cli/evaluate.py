"""Evaluate a trained translator: does the learned hand-off beat the default?

    uv run eval PSO CMAES --model models/PSO_CMAES_grpo.pt [options]

Episodes are run as in training: the budget, population sizes, switch-point warp and
AOCC scale stored in the checkpoint are the defaults, and each flag overrides one.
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

``--n-workers N`` runs the episodes over N processes. With ``--save``, finished episodes
are kept in ``<CSV>.partial`` until the end: the same command continues an interrupted
evaluation.

``--analyze DIR`` does the whole analysis in one command. After the evaluation it
writes to DIR the episodes CSV and the ``uv run analyze`` output (with the training
curves, when the run's metrics are next to the checkpoint), and to DIR/behaviour the
output of ``algorithm_translation.analysis.behaviour_analysis`` on the same
episodes: convergence dynamics, decoded CMA-ES geometry and the latent
space. Static figures need kaleido's Chrome (``uv run plotly_get_chrome`` once); without it
only the interactive HTML is written.
"""

from __future__ import annotations

import os

import pandas as pd

from algorithm_translation.analysis import behaviour_analysis
from algorithm_translation.analysis.data import load_run, outcome_counts, with_set
from algorithm_translation.analysis.episode import run_episode, split_results
from algorithm_translation.checkpoint import (
    checkpoint_episode,
    load_translator,
    read_checkpoint,
    resolve_model_path,
)
from algorithm_translation.cli import analyze, make_parser
from algorithm_translation.cli.common import (
    add_algo_args,
    add_episode_args,
    add_heldout_args,
    episode_config,
)
from algorithm_translation.cli.scenario import add_scenario_args, resolve_test_ids
from algorithm_translation.evaluation.heldout import (
    HANDOFFS,
    REFERENCES,
    function_label,
    heldout_metrics,
    heldout_tasks,
    play_row,
)
from algorithm_translation.evaluation.runner import EpisodeStore, run_tasks, store_header
from algorithm_translation.suite import problem_dim


def summarize(rows, translator):
    """Print the results of each problem set, BBOB and MA-BBOB, on its own."""
    if not rows:
        print("no evaluable problems")
        return
    df = pd.DataFrame(rows)
    df = with_set(df.assign(function=df["problem_id"].map(function_label)))
    for problem_set, g in df.groupby("set"):
        _summarize_set(g, f"{translator.algo_a} -> {translator.algo_b} on {problem_set}")


def _summarize_set(df: pd.DataFrame, title: str) -> None:
    print(f"\n=== {title}  ({df['problem_id'].nunique()} problems, {len(df)} episodes) ===")
    for k in HANDOFFS + REFERENCES:
        best = df[f"best_{k}"]
        print(f"  {k:11s} best_y: mean={best.mean():.4g}  median={best.median():.4g}")
    # What training optimizes is the AOCC against the prior.
    print("  AOCC vs      gain     wins/ties/losses (problems)   (episodes)")
    for r in outcome_counts(df, ["set"]).itertuples(index=False):
        gain = (df["aocc_translated"] - df[f"aocc_{r.vs}"]).mean()
        print(
            f"  {r.vs:11s} {gain:+.4f}  {f'{r.wins}/{r.ties}/{r.losses}':28s}  "
            f"{r.episode_wins}/{r.episode_ties}/{r.episode_losses}"
        )
    m = heldout_metrics(df.to_dict("records"))
    functions = sorted({k.split("/")[1] for k in m if k.startswith("by_fn/")} - {"mix"})
    for f in functions:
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


def parse_args(argv=None):
    p = make_parser(description=__doc__)
    add_algo_args(p)
    p.add_argument(
        "--model",
        default=None,
        help="translator checkpoint (default: models/<A>_<B>_grpo.pt)",
    )
    add_scenario_args(p, for_eval=True)
    add_episode_args(p, for_eval=True)
    add_heldout_args(p)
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
        "DIR and DIR/behaviour (episodes go to DIR/eval.csv unless --save is given).",
    )
    args = p.parse_args(argv)
    if args.analyze is not None and args.save is None:
        args.save = os.path.join(args.analyze, "eval.csv")
    return args


def main(argv=None):
    args = parse_args(argv)
    # Create the output folders first: a bad path should fail before the evaluation.
    for folder in (args.analyze, args.save and os.path.dirname(args.save)):
        if folder:
            os.makedirs(folder, exist_ok=True)
    model = resolve_model_path(args.model, args.algo_a, args.algo_b)
    ckpt = read_checkpoint(model)
    translator = load_translator(ckpt)
    if (translator.algo_a, translator.algo_b) != (args.algo_a, args.algo_b):
        raise SystemExit(f"{model} translates {translator.algo_a} -> {translator.algo_b}")
    config = episode_config(args, checkpoint_episode(ckpt))
    print(f"loaded translator {translator.algo_a}->{translator.algo_b} from {model}")
    print(f"episodes: {config}")

    test_ids = resolve_test_ids(args, ckpt["split"])
    tasks = heldout_tasks(
        test_ids,
        args.seed,
        args.reps,
        max_problems=args.max_problems or None,
        max_mixtures=args.max_mixtures,
    )
    # With --analyze each episode also records what the behaviour analysis needs, so that
    # nothing is run twice.
    options = {"seed": args.seed, "source_only": True}
    play = play_row
    if args.analyze is not None:
        play, options = run_episode, {**options, "warp_seeds": (0, 1)}
    store = None
    if args.save:
        header = store_header(str(model), config, kind=play.__name__, **options)
        store = EpisodeStore(args.save + ".partial", header)
    try:
        results = run_tasks(
            play, translator, tasks, config,
            n_workers=args.n_workers, store=store, progress=True, **options,
        )  # fmt: skip
    finally:
        if store is not None:
            store.close()
    if args.analyze is not None:
        rows, behaviour, trajs = split_results(results)
    else:
        rows = [r for r in results if r is not None]
    summarize(rows, translator)
    if args.save:
        df = rows_frame(rows, translator, str(model))
        df.to_csv(args.save, index=False)
        print(f"\nsaved {len(df)} episodes to {args.save}", flush=True)
        if args.analyze is not None and not df.empty:
            analyze_episodes(str(model), args.save, args.analyze)
            print("\nbehaviour analysis", flush=True)
            behaviour_analysis.write_behaviour(
                behaviour, trajs, translator, config, ckpt["split"]["train_ids"],
                os.path.join(args.analyze, "behaviour"), seed=args.seed,
            )  # fmt: skip
        store.remove()  # everything it held is written


if __name__ == "__main__":
    main()
