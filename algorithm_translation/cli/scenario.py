"""Train/test generalization scenarios shared by the trainer and evaluators.

Every run is either

* **lopo** — leave-some-problems-out: test BBOB *functions* never trained on;
* **loio** — leave-some-instances-out: same functions, held-out *instances*.

The trainer builds its envs from the train IDs only, evaluates checkpoints on
the test IDs, and stores both lists in the checkpoint (``ckpt["split"]``) so the
standalone evaluators default to exactly that held-out set and never score a
problem the model was trained on.
"""

from __future__ import annotations

import argparse

from algorithm_translation.suite.bbob_splits import SCENARIOS, problem_dim, scenario_split
from algorithm_translation.suite.mixtures import add_mixtures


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
    p.add_argument("--split-seed", type=int, default=0, help="seed for --split random / cv")
    if not for_eval:
        p.add_argument(
            "--mixture-fraction",
            type=float,
            default=0.0,
            help="fraction of the training AND of the held-out problems that are "
            "MA-BBOB-style mixtures of 2-4 functions (suite/mixtures.py). Training "
            "problems mix only training functions, held-out ones only held-out "
            "functions. 0.5 adds one mixture per BBOB problem",
        )
        p.add_argument("--mixture-seed", type=int, default=0, help="seed for the mixtures")


def split_from_args(args) -> tuple[list[str], list[str]]:
    """The plain BBOB ``(train_ids, test_ids)`` the split flags describe."""
    return scenario_split(
        args.scenario,
        args.dims or [2, 3, 5],
        split=args.split,
        functions=args.functions,
        train_instances=args.instances,
        test_instances=args.test_instances,
        seed=args.split_seed,
        fold=args.fold,
        n_folds=args.n_folds,
    )


# Held-out mixtures are numbered from here, so with ``loio`` (the same functions on both
# sides) none is also a training mixture.
_FIRST_TEST_MIXTURE = 50_000


def augment(
    ids: list[str], *, mixture_fraction: float, mixture_seed: int, test: bool
) -> list[str]:
    """The training or (``test``) held-out problems as they are run: mixtures of their
    own functions added."""
    # Both sides are augmented alike, with random draws of their own.
    seed = [mixture_seed, 1] if test else mixture_seed
    return add_mixtures(ids, mixture_fraction, seed, _FIRST_TEST_MIXTURE if test else 0)


def problem_sets(args) -> tuple[list[str], list[str]]:
    """The ``(train_ids, test_ids)`` a training run uses, augmented as its flags say."""
    train_ids, test_ids = split_from_args(args)
    options = {"mixture_fraction": args.mixture_fraction, "mixture_seed": args.mixture_seed}
    return augment(train_ids, test=False, **options), augment(test_ids, test=True, **options)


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
        "switch_cdb": args.switch_cdb,
        "mixture_fraction": args.mixture_fraction,
        "mixture_seed": args.mixture_seed,
    }


def exclude_train_ids(ids, ckpt_split: dict | None) -> list[str]:
    """Drop any problem the checkpoint was trained on (warns if any dropped)."""
    if not ckpt_split:
        return list(ids)
    train = set(ckpt_split["train_ids"])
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
    to ``--dims`` if given). Otherwise the split is rebuilt from the flags and augmented
    as the checkpoint's training problems were. In both cases anything in the
    checkpoint's train set is removed.
    """
    # Ids of the removed rubber-ruler augmentation (warped objective values).
    if ckpt_split and any(i.startswith("rr") for i in ckpt_split["train_ids"]):
        raise SystemExit(
            "this model was trained with --rubber-ruler, which was removed; retrain it "
            "without the flag, or evaluate it with commit ab8f3b4"
        )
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
        if ckpt_split:
            ids = augment(
                ids,
                test=True,
                mixture_fraction=ckpt_split.get("mixture_fraction", 0.0),
                mixture_seed=ckpt_split.get("mixture_seed", 0),
            )
    return exclude_train_ids(ids, ckpt_split)
