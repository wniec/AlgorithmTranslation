"""Evaluate a trained translator: does the learned hand-off beat the default?

    uv run eval PSO CMAES --model models/PSO_CMAES_ppo.pt [options]

On each held-out problem the source optimizer warms up to a switch point drawn
as in training, then the target runs the rest of the budget under three
hand-offs (see ``algorithm_translation.evaluation.heldout``):

* **translated** — the source state run through the trained translator;
* **lossy**      — only the shared population (positions / values / best);
* **cold**       — a fresh target that ignores the source.

Reports the best objective value each hand-off reaches. Success = translated is
at least as good as lossy on average. With ``--save results/run.csv`` every
episode (one row per problem x seed x direction) is also written to a CSV that
``uv run analyze --eval results/run.csv`` turns into figures and tables.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from algorithm_translation.cli import ALGO_CHOICES, make_parser, population_sizes
from algorithm_translation.cli.scenario import add_scenario_args, resolve_test_ids
from algorithm_translation.evaluation.heldout import (
    HANDOFFS,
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


def summarize(rows, source, target):
    if not rows:
        print("no evaluable problems")
        return
    best = {k: np.array([r[f"best_{k}"] for r in rows]) for k in HANDOFFS}
    print(f"\n=== {source} -> {target}  ({len(rows)} problems) ===")
    for k in HANDOFFS:
        print(f"  {k:11s} best_y: mean={best[k].mean():.4g}  median={np.median(best[k]):.4g}")
    # Lower best_y is better. Win = translated strictly better than lossy.
    wins = int((best["translated"] < best["lossy"]).sum())
    ties = int(np.isclose(best["translated"], best["lossy"]).sum())
    print(f"  translated beats lossy on {wins}/{len(rows)} problems ({ties} ties)")
    # What training optimizes: AOCC against the prior (ties count half).
    m = heldout_metrics(rows)
    if "reward/relative" in m:
        print(
            f"  AOCC vs prior: reward/relative={m['reward/relative']:+.4f}  "
            f"win_rate={m['win_rate/aocc_vs_prior']:.3f}  "
            f"ties={m['tie_rate/aocc_vs_prior']:.3f}"
        )
        fns = sorted({k.split("/")[1] for k in m if k.startswith("by_fn/")})
        for f in fns:
            print(
                f"    {f}: reward/relative={m[f'by_fn/{f}/reward/relative']:+.4f}  "
                f"win_rate={m[f'by_fn/{f}/win_rate/aocc_vs_prior']:.3f}"
            )


def rows_frame(rows_by_direction, model: str) -> pd.DataFrame:
    """All episodes as one table: the ``evaluate_problem`` row fields plus
    ``source``, ``target``, ``model``, ``function`` (fNN / mix) and ``dim``."""
    frames = []
    for (source, target), rows in rows_by_direction.items():
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df.insert(0, "target", target)
        df.insert(0, "source", source)
        df["model"] = model
        df["function"] = [function_label(p) for p in df["problem_id"]]
        df["dim"] = [problem_dim(p) for p in df["problem_id"]]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def parse_args():
    p = make_parser(description=__doc__)
    p.add_argument("algo_a", choices=ALGO_CHOICES)
    p.add_argument("algo_b", choices=ALGO_CHOICES)
    p.add_argument(
        "--model",
        default=None,
        help="translator checkpoint (default: models/<A>_<B>_ppo.pt or "
        "models/<A>_<B>_grpo.pt, whichever exists)",
    )
    add_scenario_args(p, for_eval=True)
    p.add_argument("--fe-multiplier", type=int, default=2000)
    p.add_argument("--n-individuals", type=int, default=None)
    p.add_argument("--n-individuals-a", type=int, default=None)
    p.add_argument("--n-individuals-b", type=int, default=None)
    p.add_argument("--max-problems", type=int, default=60)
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
        default=1,
        help="optimizer seeds each episode is re-run with (same problem and "
        "switch point); all runs are reported and saved",
    )
    p.add_argument(
        "--save",
        default=None,
        metavar="CSV",
        help="write every episode to this CSV, the input of `uv run analyze --eval`",
    )
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main():
    args = parse_args()
    model = resolve_model_path(args.model, args.algo_a, args.algo_b)
    pair = load_translator(model, device=args.device)
    print(f"loaded translator {pair.algo_a}<->{pair.algo_b} from {model}")

    ckpt_split = load_checkpoint_split(model)
    test_ids = resolve_test_ids(args, ckpt_split)
    switch_cdb = args.switch_cdb
    if switch_cdb is None:
        switch_cdb = float((ckpt_split or {}).get("switch_cdb") or 1.0)

    # Training always switches algo_a -> algo_b, so only that direction is scored.
    directions = [(args.algo_a, args.algo_b)]
    _, rows = evaluate_heldout(
        pair,
        test_ids,
        directions,
        fe_multiplier=args.fe_multiplier,
        n_for=population_sizes(args).get,
        seed=args.seed,
        max_problems=args.max_problems,
        progress=True,
        switch_cdb=switch_cdb,
        seed_reps=args.reps,
    )
    for (source, target), r in rows.items():
        summarize(r, source, target)
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        df = rows_frame(rows, str(model))
        df.to_csv(args.save, index=False)
        print(f"\nsaved {len(df)} episodes to {args.save}")


if __name__ == "__main__":
    main()
