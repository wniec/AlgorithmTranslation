#!/usr/bin/env python
"""Behaviour analysis of a trained translator, run locally on a checkpoint.

The holistic, post-hoc evaluation the training job does NOT do (`train.slurm`
only trains and saves; the in-training eval sees ~20 problems). Runs the full
held-out set (the checkpoint's stored test problems) and reports:

  OUTCOME   -- AOCC-vs-prior / final win rates and precision per hand-off, per
               BBOB function (heldout_metrics), and a function x dimension
               win-rate heatmap.
  DYNAMICS  -- post-switch convergence curves (median fraction of the log-gap
               closed vs budget, per hand-off) with a transient zoom, and the
               Expected Running Time (ERT) per precision target with its
               speedup over the prior.
  GEOMETRY  -- what the decoder emits vs the analytic prior: action magnitude,
               and for a CMA-ES target the full picture of Sigma = sigma^2 C and
               the CMA-ES state -- step scale, anisotropy (condition number),
               eigenvalue spectrum, principal-axis orientation vs the source
               swarm and vs the prior, mean re-centring, and evolution-path
               norms (p_c, p_s).

Usage (after copying the checkpoint off the cluster):

    uv run python -m algorithm_translation.analysis.behaviour_analysis \
        MADDE CMAES --model models/MADDE_CMAES_grpo.pt

Episodes are run as in training (the checkpoint's budget, populations, switch-point
warp and AOCC scale), unless a flag overrides one.

With MA-BBOB mixtures among the problems, they and the plain BBOB problems are analysed
apart, in --out-dir/BBOB and --out-dir/MA-BBOB.

Outputs to --out-dir: rows.csv, g_held.npy (+ g_train.npy), and per problem set summary.md
and the figures dynamics / geometry (only when the target is CMA-ES) / latent as
interactive HTML (plotly; plotly.min.js is written once beside them). A PNG of
each is also written when kaleido can render it (it needs a Chrome install:
`uv run plotly_get_chrome`).
"""

from __future__ import annotations

import os

import numpy as np

# Compute lives in episode/geometry/latent/report; the figures in plot_*.
from algorithm_translation.analysis.data import ert_summary, with_set
from algorithm_translation.analysis.episode import (
    collect_train_latents,
    run_episode,
    split_results,
)
from algorithm_translation.analysis.plot_dynamics import fig_dynamics
from algorithm_translation.analysis.plot_geometry import fig_geometry
from algorithm_translation.analysis.plot_latent import fig_latent, latent_report
from algorithm_translation.analysis.report import ert_report, holistic_tables
from algorithm_translation.checkpoint import (
    checkpoint_episode,
    load_translator,
    read_checkpoint,
    resolve_model_path,
)
from algorithm_translation.cli import make_parser
from algorithm_translation.cli.common import (
    add_algo_args,
    add_episode_args,
    add_heldout_args,
    episode_config,
)
from algorithm_translation.cli.scenario import add_scenario_args, resolve_test_ids
from algorithm_translation.evaluation.heldout import heldout_tasks
from algorithm_translation.evaluation.runner import run_tasks

# --------------------------------------------------------------------------- #
# command line                                                                #
# --------------------------------------------------------------------------- #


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
    p.add_argument("--eval-reps", type=int, default=1)
    p.add_argument("--out-dir", default="analysis/out")
    p.add_argument(
        "--warp-seeds",
        type=int,
        default=2,
        help="monotone value-warps per episode for the latent/decoded invariance test (0 disables)",
    )
    p.add_argument(
        "--train-latent-n",
        type=int,
        default=300,
        help="training problems sampled to build the latent reference "
        "manifold for the OOD-distance analysis (0 disables)",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    model = resolve_model_path(args.model, args.algo_a, args.algo_b)
    ckpt = read_checkpoint(model)
    translator = load_translator(ckpt)
    config = episode_config(args, checkpoint_episode(ckpt))
    print(f"loaded {translator.algo_a}->{translator.algo_b} from {model}")

    ckpt_split = ckpt["split"]
    test_ids = resolve_test_ids(args, ckpt_split)
    print(f"[split] {len(test_ids)} held-out problems; episodes: {config}")

    tasks = heldout_tasks(
        test_ids,
        args.seed,
        args.eval_reps,
        max_problems=args.max_problems or None,
        max_mixtures=args.max_mixtures,
    )
    results = run_tasks(
        run_episode,
        translator,
        tasks,
        config,
        n_workers=args.n_workers,
        progress=True,
        seed=args.seed,
        source_only=True,
        warp_seeds=tuple(range(args.warp_seeds)),
    )
    _, df, trajs = split_results(results)
    if df.empty:
        print("no evaluable episodes")
        return
    write_behaviour(
        df, trajs, translator, config, ckpt_split["train_ids"], args.out_dir,
        seed=args.seed, train_latent_n=args.train_latent_n,
    )  # fmt: skip


def write_behaviour(
    df, trajs, translator, config, train_ids, out_dir: str, *, seed: int, train_latent_n: int = 300
) -> None:
    """Every output of the analysis for episodes already run (``run_episode``)."""
    os.makedirs(out_dir, exist_ok=True)
    # Latent reference manifold from a sample of TRAINING problems, for the
    # OOD-distance analysis.
    g_train = np.empty((0, 0))
    if train_latent_n and train_ids:
        print("building training-latent reference manifold...")
        g_train = collect_train_latents(translator, train_ids, config, train_latent_n, seed)

    np.save(os.path.join(out_dir, "g_held.npy"), np.vstack([t["g"] for t in trajs]))
    if g_train.size:
        np.save(os.path.join(out_dir, "g_train.npy"), g_train)
    df = with_set(df)
    df.to_csv(os.path.join(out_dir, "rows.csv"), index=False)
    sets = list(df["set"].unique())
    for name in sets:
        keep = (df["set"] == name).to_numpy()
        # With both problem sets, each gets its own folder: they are never pooled.
        out = out_dir if len(sets) == 1 else os.path.join(out_dir, name)
        os.makedirs(out, exist_ok=True)
        part = df[keep].reset_index(drop=True)
        analyse_set(part, [t for t, k in zip(trajs, keep, strict=True) if k], g_train, out)


def analyse_set(df, trajs, g_train, out_dir: str) -> None:
    """The report and the figures of one problem set's episodes."""
    ert = ert_summary(df.assign(label=""))
    report = f"Problem set: {df['set'].iloc[0]}\n\n"
    report += holistic_tables(df) + ert_report(ert) + latent_report(df, trajs, g_train)
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write(report)
    print("\n" + report)
    fig_dynamics(df, trajs, ert, out_dir)
    fig_geometry(df, trajs, out_dir)
    fig_latent(df, trajs, g_train, out_dir)


if __name__ == "__main__":
    main()
