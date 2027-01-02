"""BBOB problem-set constants and train/test split helpers.

Vendored (and trimmed) from DynamicAlgorithmSelection2 (das/env/bbob_splits.py).
"""

from itertools import product

import numpy as np

ALL_DIMS = [2, 3, 5, 10, 20, 40]
ALL_FUNCTIONS = set(range(1, 25))
INSTANCE_IDS = [1, 2, 3, 4, 5, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80]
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


# --------------------------------------------------------------------------- #
# The train/test split: cross-validation over BBOB functions                   #
# --------------------------------------------------------------------------- #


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


def cv_split(
    dims: list[int], *, fold: int = 0, n_folds: int = 3, seed: int = 0
) -> tuple[list[str], list[str]]:
    """Disjoint ``(train_ids, test_ids)``: the BBOB *functions* of fold ``fold`` of
    ``cv_folds(n_folds, seed)`` are held out, the other folds' functions are trained
    on, so across the folds every function is held out exactly once and never seen in
    training. Both sides use every BBOB instance and all of ``dims``: the split is by
    function only."""
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in 0..{n_folds - 1}, got {fold}")
    test_f = cv_folds(n_folds, seed)[fold]
    train_ids = build_problem_ids(ALL_FUNCTIONS - test_f, dims)
    test_ids = build_problem_ids(test_f, dims)
    assert not set(train_ids) & set(test_ids)
    return train_ids, test_ids
