"""The train/test split shared by the trainer and the evaluators.

Every run holds out BBOB *functions*: ``--split cv`` is a cross-validation over the 24
functions (``cv_folds``: stratified by BBOB group), and a run trains on every fold but
``--fold``, which it is tested on. Both sides use every instance and dimension, so the
test problems are functions the model never trained on.

The trainer builds its envs from the train IDs only, evaluates checkpoints on the test
IDs, and stores both lists in the checkpoint (``ckpt["split"]``), so the evaluators
use exactly that held-out set and never score a problem the model was trained on.
"""

from __future__ import annotations

import argparse

from algorithm_translation.suite.bbob_splits import build_problem_ids, cv_split, problem_dim
from algorithm_translation.suite.mixtures import add_mixtures


def add_scenario_args(p: argparse.ArgumentParser, *, for_eval: bool = False) -> None:
    """Add the split flags. The evaluators take the split from the checkpoint; for them
    ``--dims`` only filters its held-out problems."""
    p.add_argument("-d", "--dims", type=int, nargs="+", default=None if for_eval else [2, 3, 5])
    if not for_eval:
        p.add_argument(
            "--split",
            choices=["cv"],
            default="cv",
            help="how the problems are split (the only split): cv = cross-validation over "
            "the BBOB functions, stratified by BBOB group; --fold's functions are held out",
        )
        p.add_argument(
            "--fold",
            type=int,
            default=0,
            help="the held-out fold of the cross-validation over BBOB functions (0-based): "
            "its functions are tested on, the other folds' trained on",
        )
        p.add_argument("--n-folds", type=int, default=3, help="number of folds")
        p.add_argument(
            "--split-seed", type=int, default=0, help="seed of the functions' fold assignment"
        )
    if for_eval:
        p.add_argument(
            "--test-mixture-fraction",
            type=float,
            default=None,
            help="replace the held-out mixtures with this fraction of mixtures of the "
            "held-out functions, drawn as training would have with --mixture-fraction "
            "of that value (and the checkpoint's --mixture-seed). Models trained with "
            "different --mixture-fraction then share their held-out problems. Default: "
            "the checkpoint's own",
        )
        p.add_argument(
            "--test-dims",
            type=int,
            nargs="+",
            default=None,
            help="score the checkpoint's held-out functions and instances at these "
            "dimensions, including ones it never trained on, with their mixtures "
            "(--test-mixture-fraction, or the checkpoint's). Models trained on different "
            "--dims then share their held-out problems. Default: the checkpoint's own",
        )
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
    return cv_split(
        args.dims or [2, 3, 5], fold=args.fold, n_folds=args.n_folds, seed=args.split_seed
    )


# Held-out mixtures are numbered from here, so none is also a training mixture.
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
        # Kept for the readers of older checkpoints: functions held out, by fold.
        "scenario": "lopo",
        "split": "cv",
        "fold": args.fold,
        "n_folds": args.n_folds,
        "split_seed": args.split_seed,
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
            "trained on"
        )
    if not kept:
        raise SystemExit("no held-out problems left to evaluate")
    return kept


def _at_dims(bbob_ids: list[str], dims: list[int]) -> list[str]:
    """The functions and instances of ``bbob_ids`` at ``dims``, in the order
    ``cv_split`` builds them (instances outermost, as they first appear)."""
    functions, instances = set(), []
    for pid in bbob_ids:
        _, f, i, _ = pid.split("_")
        functions.add(int(f[1:]))
        if int(i[1:]) not in instances:
            instances.append(int(i[1:]))
    return build_problem_ids(functions, list(dims), instances)


def resolve_test_ids(args, ckpt_split: dict | None) -> list[str]:
    """Held-out problems for a standalone evaluator: the checkpoint's test IDs
    (filtered to ``--dims`` if given). ``--test-mixture-fraction`` replaces the held-out
    mixtures by those that fraction gives, and ``--test-dims`` takes the held-out
    functions and instances to other dimensions, so models trained with different
    ``--mixture-fraction`` or ``--dims`` are scored on the same problems. Anything in the
    checkpoint's train set is removed."""
    if not ckpt_split:
        raise SystemExit(
            "this checkpoint stores no train/test split (it predates them); retrain it"
        )
    # Ids of the removed rubber-ruler augmentation (warped objective values).
    if any(i.startswith("rr") for i in ckpt_split["train_ids"]):
        raise SystemExit(
            "this model was trained with --rubber-ruler, which was removed; retrain it "
            "without the flag, or evaluate it with commit ab8f3b4"
        )
    fraction = getattr(args, "test_mixture_fraction", None)
    test_dims = getattr(args, "test_dims", None)
    ids = list(ckpt_split["test_ids"])
    if fraction is not None or test_dims:
        bbob = [i for i in ids if i.startswith("bbob_")]
        if test_dims:
            bbob = _at_dims(bbob, test_dims)
        ids = augment(
            bbob,
            test=True,
            mixture_fraction=(
                fraction if fraction is not None else ckpt_split.get("mixture_fraction", 0.0)
            ),
            mixture_seed=ckpt_split.get("mixture_seed", 0),
        )
    if args.dims:
        ids = [i for i in ids if problem_dim(i) in set(args.dims)]
    return exclude_train_ids(ids, ckpt_split)
