"""Train/test generalization scenarios shared by the trainers and evaluators.

Every run is either

* **lopo** — leave-some-problems-out: test BBOB *functions* never trained on;
* **loio** — leave-some-instances-out: same functions, held-out *instances*.

The trainers build their envs from the train IDs only, evaluate checkpoints on
the test IDs, and store both lists in the checkpoint (``ckpt["split"]``) so the
standalone evaluators default to exactly that held-out set and never score a
problem the model was trained on.
"""

from __future__ import annotations

import argparse

from algorithm_translation.suite.bbob_splits import SCENARIOS, problem_dim, scenario_split
from algorithm_translation.suite.mixtures import add_mixtures
from algorithm_translation.suite.rubber_ruler import add_rubber_ruler


def add_scenario_args(p: argparse.ArgumentParser, *, for_eval: bool = False) -> None:
    """Add the split flags. With ``for_eval`` the scenario/dims default to None
    (meaning: reuse the split stored in the checkpoint)."""
    p.add_argument("-d", "--dims", type=int, nargs="+", default=None if for_eval else [2, 3, 5])
    p.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default=None if for_eval else "lopo",
        help="lopo = leave-some-problems-out (held-out BBOB functions); "
        "loio = leave-some-instances-out (held-out instances of the same "
        "functions)." + (" Default: the split stored in the checkpoint." if for_eval else ""),
    )
    p.add_argument(
        "--split",
        choices=["easy", "hard", "random", "cv"],
        default="easy",
        help="lopo only: how functions are partitioned (easy = train on the "
        "easy set, test on the rest; hard = inverse; random = seeded 2/3-1/3; "
        "cv = hold out fold --fold of --n-folds, stratified by BBOB group and "
        "seeded by --split-seed, so the folds together hold out every function once)",
    )
    p.add_argument("--fold", type=int, default=0, help="--split cv: the held-out fold (0-based)")
    p.add_argument("--n-folds", type=int, default=3, help="--split cv: number of folds")
    p.add_argument(
        "--functions",
        type=int,
        nargs="+",
        default=None,
        help="loio: the function pool (default all 24); lopo: restrict both sides to these",
    )
    p.add_argument(
        "--instances",
        type=int,
        nargs="+",
        default=None,
        help="training instances (lopo default: all 15, the split ignores instances; "
        "loio default: 1-5 71-75)",
    )
    p.add_argument(
        "--test-instances",
        type=int,
        nargs="+",
        default=None,
        help="held-out instances (lopo default: = --instances, i.e. all 15; "
        "loio default: every BBOB instance not in --instances, i.e. 76-80)",
    )
    p.add_argument("--split-seed", type=int, default=0, help="seed for --split random")
    if not for_eval:
        p.add_argument(
            "--mixture-fraction",
            type=float,
            default=0.0,
            help="fraction of the training problems that are MA-BBOB-style "
            "mixtures of 2-4 *training* functions (suite/mixtures.py); held-out "
            "functions never get weight. 0.5 adds one mixture per BBOB problem",
        )
        p.add_argument("--mixture-seed", type=int, default=0, help="seed for the mixtures")
        p.add_argument(
            "--rubber-ruler-fraction",
            type=float,
            default=0.0,
            help="fraction of the training problems that are rubber-ruler "
            "copies: BBOB training problems with their objective values warped "
            "by a random strictly-increasing map (suite/rubber_ruler.py, "
            "arXiv:2611.20440 Eq. 9). Augments the value scale the policy sees "
            "without changing the landscape; cheap (plain BBOB, no MA-BBOB tax). "
            "0.5 adds one warped copy per BBOB problem",
        )
        p.add_argument(
            "--rubber-ruler-seed",
            type=int,
            default=0,
            help="seed for the rubber-ruler warps",
        )


def split_from_args(args) -> tuple[list[str], list[str]]:
    train_ids, test_ids = scenario_split(
        args.scenario,
        args.dims or [2, 3, 5],
        split=args.split,
        functions=args.functions,
        train_instances=args.instances,
        test_instances=args.test_instances,
        seed=args.split_seed,
        fold=getattr(args, "fold", 0),
        n_folds=getattr(args, "n_folds", 3),
    )
    # Mixtures only ever extend the training side (absent for the evaluators).
    fraction = getattr(args, "mixture_fraction", 0.0)
    train_ids = add_mixtures(train_ids, fraction, getattr(args, "mixture_seed", 0))
    # Rubber-ruler copies warp the value scale of BBOB training problems; also
    # training-only, and applied after mixtures so they only ever wrap BBOB.
    rr_fraction = getattr(args, "rubber_ruler_fraction", 0.0)
    train_ids = add_rubber_ruler(train_ids, rr_fraction, getattr(args, "rubber_ruler_seed", 0))
    return train_ids, test_ids


def split_record(args, train_ids, test_ids) -> dict:
    """What gets stored in a checkpoint under ``"split"``."""
    return {
        "scenario": args.scenario,
        "split": args.split if args.scenario == "lopo" else None,
        **(
            {"fold": args.fold, "n_folds": args.n_folds, "split_seed": args.split_seed}
            if args.scenario == "lopo" and args.split == "cv"
            else {}
        ),
        "dims": list(args.dims),
        "train_ids": list(train_ids),
        "test_ids": list(test_ids),
        # Training switch-point distribution, so standalone evaluators can
        # replay held-out episodes from the same distribution.
        "switch_cdb": float(getattr(args, "switch_cdb", 1.0)),
        "mixture_fraction": float(getattr(args, "mixture_fraction", 0.0)),
        "rubber_ruler_fraction": float(getattr(args, "rubber_ruler_fraction", 0.0)),
    }


def exclude_train_ids(ids, ckpt_split: dict | None) -> list[str]:
    """Drop any problem the checkpoint was trained on (warns if any dropped)."""
    if not ckpt_split:
        return list(ids)
    train = set(ckpt_split.get("train_ids", ()))
    kept = [i for i in ids if i not in train]
    if len(kept) < len(ids):
        print(
            f"[split] dropped {len(ids) - len(kept)} problem(s) the model was "
            f"trained on ({ckpt_split.get('scenario')})"
        )
    if not kept:
        raise SystemExit("no held-out problems left to evaluate")
    return kept


def resolve_test_ids(args, ckpt_split: dict | None) -> list[str]:
    """Held-out problems for a standalone evaluator.

    No ``--scenario`` and the checkpoint stores a split -> its test IDs (filtered
    to ``--dims`` if given). Otherwise the split is rebuilt from the flags. In
    both cases anything in the checkpoint's train set is removed.
    """
    if args.scenario is None and ckpt_split:
        ids = list(ckpt_split["test_ids"])
        if args.dims:
            ids = [i for i in ids if problem_dim(i) in set(args.dims)]
        print(f"[split] using checkpoint's {ckpt_split['scenario']} test set")
    else:
        if args.scenario is None:
            args.scenario = "lopo"
            print("[split] checkpoint has no stored split; defaulting to lopo/easy")
        _, ids = split_from_args(args)
    return exclude_train_ids(ids, ckpt_split)
