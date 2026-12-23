"""BBOB problem-set constants and train/test split helpers.

Vendored (and trimmed) from DynamicAlgorithmSelection2 (das/env/bbob_splits.py).
"""

from itertools import product

import numpy as np

ALL_DIMS = [2, 3, 5, 10, 20, 40]
ALL_FUNCTIONS = set(range(1, 25))
INSTANCE_IDS = [1, 2, 3, 4, 5, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80]
EASY_TRAIN_FUNCTIONS = {4, *range(6, 15), 18, 19, 20, 22, 23, 24}
# The five BBOB function groups: separable; low/moderate conditioning; high
# conditioning, unimodal; multimodal with adequate global structure; multimodal
# with weak global structure. Cross-validation folds are stratified by them.
BBOB_GROUPS = (range(1, 6), range(6, 10), range(10, 15), range(15, 20), range(20, 25))


def problem_dim(problem_id: str) -> int:
    """The dimension encoded in a problem id such as ``bbob_f001_i01_d05``."""
    return int(problem_id.rsplit("_d", 1)[1])


def build_problem_ids(
    functions: set[int],
    dims: list[int],
    instances: list[int] | None = None,
) -> list[str]:
    insts = instances if instances is not None else INSTANCE_IDS
    return [
        f"bbob_f{f:03d}_i{i:02d}_d{d:02d}" for i, f, d in product(insts, sorted(functions), dims)
    ]


def get_train_test_split(mode: str, dims: list[int]) -> tuple[list[str], list[str]]:
    """Return (train_ids, test_ids) for the given split mode and dimensions.

    Modes:
      easy   - train on easy BBOB functions, test on hard ones
      hard   - inverse of easy
      random - random 2/3 / 1/3 split on all problem IDs
    """
    if mode == "easy":
        return (
            build_problem_ids(EASY_TRAIN_FUNCTIONS, dims),
            build_problem_ids(ALL_FUNCTIONS - EASY_TRAIN_FUNCTIONS, dims),
        )
    if mode == "hard":
        return (
            build_problem_ids(ALL_FUNCTIONS - EASY_TRAIN_FUNCTIONS, dims),
            build_problem_ids(EASY_TRAIN_FUNCTIONS, dims),
        )
    # random 2/3 - 1/3 split
    all_ids = build_problem_ids(ALL_FUNCTIONS, dims)
    rng = np.random.default_rng()
    rng.shuffle(all_ids)
    split = 2 * len(all_ids) // 3
    return all_ids[:split], all_ids[split:]


# --------------------------------------------------------------------------- #
# Generalization scenarios                                                    #
# --------------------------------------------------------------------------- #

SCENARIOS = ("lopo", "loio")
# loio default: ~2/3 of the instances for training, the rest held out.
DEFAULT_TRAIN_INSTANCES = [1, 2, 3, 4, 5, 71, 72, 73, 74, 75]


def cv_folds(n_folds: int = 3, seed: int = 0) -> list[set[int]]:
    """Partition the 24 BBOB functions into ``n_folds`` disjoint test folds,
    stratified by BBOB group: each group is shuffled (with ``seed``) and dealt
    round-robin, continuing across groups, so the folds differ in size by at most
    one and each holds about 1/n_folds of every group."""
    if not 2 <= n_folds <= len(ALL_FUNCTIONS):
        raise ValueError(f"n_folds must be in 2..{len(ALL_FUNCTIONS)}, got {n_folds}")
    rng = np.random.default_rng(seed)
    order = [f for g in BBOB_GROUPS for f in rng.permutation(list(g)).tolist()]
    return [set(order[k::n_folds]) for k in range(n_folds)]


def split_functions(
    split: str, seed: int = 0, fold: int = 0, n_folds: int = 3
) -> tuple[set[int], set[int]]:
    """Partition the 24 BBOB functions into disjoint (train, test) sets.

    ``easy``: train on EASY_TRAIN_FUNCTIONS, test on the rest; ``hard``: the
    inverse; ``random``: a seeded 2/3 - 1/3 random partition; ``cv``: test on
    fold ``fold`` of ``cv_folds(n_folds, seed)``, train on the other folds, so
    across the folds every function is held out exactly once.
    """
    if split == "cv":
        if not 0 <= fold < n_folds:
            raise ValueError(f"fold must be in 0..{n_folds - 1}, got {fold}")
        test = cv_folds(n_folds, seed)[fold]
        return ALL_FUNCTIONS - test, test
    if split == "easy":
        return set(EASY_TRAIN_FUNCTIONS), ALL_FUNCTIONS - EASY_TRAIN_FUNCTIONS
    if split == "hard":
        return ALL_FUNCTIONS - EASY_TRAIN_FUNCTIONS, set(EASY_TRAIN_FUNCTIONS)
    if split == "random":
        funcs = sorted(ALL_FUNCTIONS)
        np.random.default_rng(seed).shuffle(funcs)
        cut = 2 * len(funcs) // 3
        return set(funcs[:cut]), set(funcs[cut:])
    raise ValueError(f"unknown function split {split!r}")


def scenario_split(
    scenario: str,
    dims: list[int],
    *,
    split: str = "easy",
    functions: list[int] | set[int] | None = None,
    train_instances: list[int] | None = None,
    test_instances: list[int] | None = None,
    seed: int = 0,
    fold: int = 0,
    n_folds: int = 3,
) -> tuple[list[str], list[str]]:
    """Return disjoint (train_ids, test_ids) for a generalization scenario.

    * ``lopo`` (leave-some-problems-out): the BBOB *functions* are partitioned by
      ``split`` (easy/hard/random, or fold ``fold`` of ``n_folds`` for cv);
      test problems are functions never seen in
      training. Instances play no role in the split: both sides use every
      BBOB instance unless ``train_instances`` / ``test_instances`` restrict
      them (``test_instances`` defaults to ``train_instances``).
    * ``loio`` (leave-some-instances-out): train and test use the same
      ``functions`` (default: all 24) but disjoint *instances*: by default
      training on ``DEFAULT_TRAIN_INSTANCES`` (10 of 15) and testing on every
      BBOB instance not trained on.

    Raises if the two sets would share a problem ID.
    """
    if scenario == "lopo":
        train_inst = list(train_instances or INSTANCE_IDS)
        train_f, test_f = split_functions(split, seed, fold, n_folds)
        if functions is not None:  # optional restriction of the pool
            train_f &= set(functions)
            test_f &= set(functions)
        test_inst = list(test_instances or train_inst)
    elif scenario == "loio":
        train_inst = list(train_instances or DEFAULT_TRAIN_INSTANCES)
        train_f = test_f = set(functions) if functions else set(ALL_FUNCTIONS)
        test_inst = list(test_instances or [i for i in INSTANCE_IDS if i not in train_inst])
        if set(train_inst) & set(test_inst):
            raise ValueError(
                f"loio: train instances {train_inst} and test instances {test_inst} overlap"
            )
    else:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")

    train_ids = build_problem_ids(train_f, dims, train_inst)
    test_ids = build_problem_ids(test_f, dims, test_inst)
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise ValueError(f"{scenario}: train/test overlap on {sorted(overlap)[:5]}...")
    if not train_ids or not test_ids:
        raise ValueError(
            f"{scenario}: empty train ({len(train_ids)}) or test ({len(test_ids)}) problem set"
        )
    return train_ids, test_ids
