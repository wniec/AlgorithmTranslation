#!/usr/bin/env python
"""Behaviour analysis of a trained translator, run locally on a checkpoint.

The holistic, post-hoc evaluation the training job does NOT do (`train.slurm`
only trains and saves; the in-training eval sees ~20 problems). Runs the full
held-out set (the checkpoint's stored lopo test functions) in the trained
direction only (env start is deterministic algo_a -> algo_b) and reports:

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

    uv run --group analysis python -m algorithm_translation.analysis.behaviour_analysis \
        MADDE CMAES --model models/MADDE_CMAES_grpo.pt --fe-multiplier 1000

Outputs to --out-dir: rows.csv, summary.md, g_held.npy (+ g_train.npy), and the
figures dynamics / geometry (only when the target is CMA-ES) / latent as
interactive HTML (plotly; plotly.min.js is written once beside them). A PNG of
each is also written when kaleido can render it (it needs a Chrome install:
`uv run --group analysis plotly_get_chrome`).

Needs the `analysis` dependency group (plotly, kaleido).
"""

from __future__ import annotations

import os

import numpy as np

# Compute lives in episode/geometry/latent/report; the figures in plot_*.
from algorithm_translation.analysis.data import ert_summary
from algorithm_translation.analysis.episode import collect, collect_train_latents
from algorithm_translation.analysis.plot_dynamics import fig_dynamics
from algorithm_translation.analysis.plot_geometry import fig_geometry
from algorithm_translation.analysis.plot_latent import fig_latent, latent_report
from algorithm_translation.analysis.report import ert_report, holistic_tables
from algorithm_translation.cli import ALGO_CHOICES, make_parser
from algorithm_translation.cli.scenario import add_scenario_args, resolve_test_ids
from algorithm_translation.train_loop import (
    load_checkpoint_split,
    load_translator,
    resolve_model_path,
)

# --------------------------------------------------------------------------- #
# command line                                                                #
# --------------------------------------------------------------------------- #


def parse_args():
    p = make_parser(description=__doc__)
    p.add_argument("algo_a", choices=ALGO_CHOICES)
    p.add_argument("algo_b", choices=ALGO_CHOICES)
    p.add_argument(
        "--model",
        default=None,
        help="translator checkpoint (default: models/<A>_<B>_{ppo,grpo}.pt)",
    )
    add_scenario_args(p, for_eval=True)
    p.add_argument("--fe-multiplier", type=int, default=2000)
    p.add_argument("--n-individuals", type=int, default=None)
    p.add_argument("--n-individuals-a", type=int, default=None)
    p.add_argument("--n-individuals-b", type=int, default=None)
    p.add_argument("--max-problems", type=int, default=0, help="cap problems per direction (0=all)")
    p.add_argument("--eval-reps", type=int, default=1)
    p.add_argument(
        "--switch-cdb",
        type=float,
        default=None,
        help="switch-point warp; default: the checkpoint's stored value",
    )
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", default="cpu")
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
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    model = resolve_model_path(args.model, args.algo_a, args.algo_b)
    pair = load_translator(model, device=args.device)
    print(f"loaded {pair.algo_a}<->{pair.algo_b} from {model}")

    ckpt_split = load_checkpoint_split(model)
    test_ids = resolve_test_ids(args, ckpt_split)
    switch_cdb = args.switch_cdb
    if switch_cdb is None:
        switch_cdb = float((ckpt_split or {}).get("switch_cdb") or 1.0)
    print(f"[split] {len(test_ids)} held-out problems; switch_cdb={switch_cdb}")

    directions = [(args.algo_a, args.algo_b)]

    df, trajs = collect(pair, args, test_ids, directions, switch_cdb)
    if df.empty:
        print("no evaluable episodes")
        return

    # Latent reference manifold from a sample of TRAINING problems (the trained
    # direction), for the OOD-distance analysis.
    g_train = np.empty((0, 0))
    if args.train_latent_n and ckpt_split and ckpt_split.get("train_ids"):
        print("building training-latent reference manifold...")
        g_train = collect_train_latents(
            pair,
            args,
            ckpt_split["train_ids"],
            switch_cdb,
            args.algo_a,
            args.algo_b,
            args.train_latent_n,
        )

    ert = ert_summary(df.assign(label=""))
    report = holistic_tables(df) + ert_report(ert) + latent_report(df, trajs, g_train)
    np.save(os.path.join(args.out_dir, "g_held.npy"), np.vstack([t["g"] for t in trajs]))
    if g_train.size:
        np.save(os.path.join(args.out_dir, "g_train.npy"), g_train)
    df.to_csv(os.path.join(args.out_dir, "rows.csv"), index=False)
    with open(os.path.join(args.out_dir, "summary.md"), "w") as fh:
        fh.write(report)
    print("\n" + report)

    fig_dynamics(df, trajs, ert, args.out_dir)
    fig_geometry(df, trajs, args.out_dir)
    fig_latent(df, trajs, g_train, args.out_dir)


if __name__ == "__main__":
    main()
