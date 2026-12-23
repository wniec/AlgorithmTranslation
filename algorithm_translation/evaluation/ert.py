"""Expected Running Time of whole runs (``uv run eval`` / ``uv run analyze``)."""

from __future__ import annotations

import numpy as np

# Precision targets: coarse ones too, so hard functions that never get to 1e-3 within
# the budget still tell the hand-offs apart.
ERT_TARGETS = (1e1, 1e0, 1e-1, 1e-2, 1e-3, 1e-5, 1e-7)


def fe_to_targets(history, optimum: float, targets=ERT_TARGETS) -> list[float]:
    """First FE at which the precision reaches each of ``targets`` (``inf`` when
    never reached), in ``targets`` order. ``history``: ``(fe, best_y)`` pairs."""
    result = [float("inf")] * len(targets)
    for fe, y in history:
        prec = y - optimum
        for j, target in enumerate(targets):
            if result[j] == float("inf") and prec <= target:
                result[j] = float(fe)
        if all(r != float("inf") for r in result):
            break
    return result


def ert(fe_to_target: np.ndarray, budgets: np.ndarray) -> tuple[float, int]:
    """Expected Running Time (COCO definition) for one target: FEs spent by all
    runs (successes up to the target, failures their whole budget) divided by
    the number of successes. Returns ``(ert, n_successes)``; ``inf`` when no run
    reached the target."""
    success = np.isfinite(fe_to_target)
    n_succ = int(success.sum())
    if n_succ == 0:
        return float("inf"), 0
    spent = fe_to_target[success].sum() + budgets[~success].sum()
    return float(spent / n_succ), n_succ
