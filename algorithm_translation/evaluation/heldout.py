"""Held-out evaluation with one switch per problem.

For each held-out problem the source optimizer warms up to a switch point drawn
exactly as in training (``rl.episode.warm_up``), then the target runs to the end of
the budget under four hand-offs:

* **translated** — the source state run through the translator;
* **prior**      — the hand-off available without a network, exactly the
  training ``relative`` baseline (the computed warm start for a target with a
  prior, the shared population otherwise);
* **population** — only the shared population (positions / values / best);
* **cold**       — a fresh target that ignores the source and has only the budget
  left after the switch.

A target may use less than it is handed: CMA-ES started from a population alone takes
nothing but its best point. That is still the **population** hand-off.

Each optimizer also runs alone, without a switch:

* **target_only** — the target alone from the first evaluation, with the full budget;
* **source_only** (with ``source_only=True``) — the same source run, not stopped at
  the switch.

Each row carries every run's final best value and its AOCC term (the training reward's
per-run score, ``SwitchScorer.term``), so ``reward/relative`` is directly comparable to
the training reward under ``--reward-mode relative``. It also carries the size of the
deterministic action and, per run, the FE at which each precision target was reached
(``ert_columns``), the input of the analysis' ERT.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from algorithm_translation.evaluation.ert import ERT_TARGETS, fe_to_targets
from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior import has_prior
from algorithm_translation.rl.episode import WarmUp, start_source, warm_up
from algorithm_translation.rl.scoring import SwitchScorer
from algorithm_translation.runs import make_optimizer, shared_handoff
from algorithm_translation.seeding import Stream, derive_seed
from algorithm_translation.state.canonical import (
    CanonicalState,
    collate,
    from_canonical,
    native_pool,
    to_canonical,
)
from algorithm_translation.state.schema import Role, get_spec, has_covariance
from algorithm_translation.suite import IOHSuite

HANDOFFS = ("translated", "prior", "population", "cold")
# Runs of one optimizer alone over the whole budget (no switch).
REFERENCES = ("source_only", "target_only")
# Two AOCC terms closer than this count as a tie (half a win).
AOCC_TIE_TOL = 1e-6
# An action counts as non-zero when any coordinate exceeds this in magnitude.
ACTION_ZERO_TOL = 1e-6


def ert_columns(start: WarmUp, results: dict) -> dict:
    """What ERT needs from one episode: ``max_fe``, ``switch_fe`` (FEs spent when
    the target takes over) and ``fe_<run>_<target>``, the FE at which the
    precision first reaches each of ``ERT_TARGETS`` (``inf`` if not within
    ``max_fe``).

    FEs count the whole run: probe, warmup and target (``target_only`` has neither
    probe nor warmup). So a target the source already reached before the switch costs
    every hand-off the same."""
    sw = start.switch
    i_best = int(np.argmin(start.y_probe))
    probe = [(i_best + 1, float(start.y_probe[i_best]))]
    before = {"source_only": probe, "target_only": []}
    handoff = [*probe, *start.source.fitness_history]
    cols = {"max_fe": int(sw.max_fe), "switch_fe": int(sw.n_fe)}
    for k, r in results.items():
        history = [*before.get(k, handoff), *r["fitness_history"]]
        hits = fe_to_targets(history, sw.optimum)
        for target, fe in zip(ERT_TARGETS, hits, strict=True):
            cols[f"fe_{k}_{target:.0e}"] = fe if fe <= sw.max_fe else float("inf")
    return cols


def translate_with_action(
    translator,
    state: CanonicalState,
    n_target: int | None = None,
    rng: np.random.Generator | None = None,
    pool=None,
) -> tuple[CanonicalState, np.ndarray]:
    """Translate ``state`` deterministically (``Translator.hand_off``, as in training)
    and also return the action: the flat normalized coordinates the decoder emits. For
    a target with a computed prior these are the residual around it, so an all-zero
    action means "prior only"."""
    batch = collate([state])
    ctx = NormContext.from_shared(batch.positions, batch.values)
    with torch.no_grad():
        z = translator.encode(batch, ctx)
        coords = translator.decoder.action_mean(z, batch.positions, ctx)
        rng = rng or np.random.default_rng(0)
        out = translator.hand_off(coords, batch, ctx, n_target, rng, pool)
    return out, coords[0].cpu().numpy()


def correction_columns(
    decoder, action: np.ndarray, dim: int, translated: dict, prior: dict
) -> dict:
    """How far the action changes the target's matrix, apart from the rest of the action.

    * ``factor_rms``: RMS of the low-rank factor F alone (``spectral``: of its two
      blocks), in action units like ``action_rms``; 0 with ``--cov-rank 0``.
      For targets whose action has a factor.
    * ``cov_change``: ``||Sigma - Sigma_0|| / ||Sigma_0||`` (Frobenius), the change of the
      whole search covariance from the prior's by F, scale and blend together. It does
      not depend on the rank's share of the action, so ranks can be compared. For
      targets with a covariance.

    ``translated`` and ``prior`` are the two hand-offs' native states."""
    cols = {}
    if decoder.prior is not None and decoder.prior.uses_factor:
        cols["factor_rms"] = 0.0
        end = 0
        blocks = []
        for name, shape in decoder.layout(dim, 1):
            start, end = end, end + int(np.prod(shape))
            if name.startswith("cov_"):
                blocks.append(action[start:end])
        if blocks:
            cols["factor_rms"] = float(np.sqrt(np.mean(np.concatenate(blocks) ** 2)))
    if has_covariance(decoder.algo):
        field = get_spec(decoder.algo).with_role(Role.COVARIANCE)
        new, old = (
            to_canonical(decoder.algo, n).specific[field.name].double() for n in (translated, prior)
        )
        cols["cov_change"] = float(torch.linalg.norm(new - old) / torch.linalg.norm(old))
    return cols


def _whole_budget(result: dict, probe, max_fe: int) -> dict:
    """``result`` with a ``y_history`` that covers FEs 0 to ``max_fe``: ``probe`` comes
    first, and an optimizer that stopped early keeps its best value."""
    y = np.concatenate([probe, result["y_history"]])
    y = np.append(y, np.full(max(max_fe - len(y), 0), result["best_so_far_y"]))
    return {**result, "y_history": y}


def run_target_only(start: WarmUp, seed: int) -> dict:
    """The target alone over the whole budget (the reward's ``coldtarget`` run)."""
    sw = start.switch
    opt = make_optimizer(
        sw.target_algo,
        sw.cfg,
        max_fe=sw.max_fe,
        target_fe=sw.max_fe,
        seed=seed,
        n_individuals=sw.n_target,
    )
    return _whole_budget(opt.optimize(), [], sw.max_fe)


def run_source_only(start: WarmUp) -> dict:
    """The warmup repeated (same probe and seed) but not stopped, so up to the switch it
    is the run that was handed over."""
    sw = start.switch
    opt = start_source(
        sw.source_algo,
        sw.cfg,
        start.x_probe,
        start.y_probe,
        max_fe=sw.max_fe,
        target_fe=sw.max_fe,
        seed=start.seed,
        n_individuals=sw.n_source,
    )
    return _whole_budget(opt.optimize(), start.y_probe, sw.max_fe)


@dataclass(frozen=True)
class Episode:
    """One evaluated episode: the row of scores and what they were computed from."""

    row: dict
    start: WarmUp
    results: dict[str, dict]  # run name -> optimizer result
    source_state: CanonicalState
    translated_state: CanonicalState
    prior_native: dict
    segment_seed: int


def start_heldout(
    translator,
    problem_id: str,
    suite,
    *,
    fe_multiplier: int,
    n_source: int | None,
    n_target: int | None,
    seed: int,
    problem_idx: int,
    seed_rep: int = 0,
    switch_cdb: float = 1.0,
) -> WarmUp | None:
    """The source's run up to the switch of one held-out episode. ``seed_rep`` re-runs
    the same problem and switch point with different optimizer seeds."""
    return warm_up(
        suite.get_problem(problem_id),
        translator.algo_a,
        translator.algo_b,
        fe_multiplier=fe_multiplier,
        n_source=n_source,
        n_target=n_target,
        switch_cdb=switch_cdb,
        episode_seed=derive_seed(seed, problem_idx, Stream.EPISODE),
        warmup_seed=derive_seed(seed, problem_idx, Stream.WARMUP, seed_rep),
    )


def play_episode(
    translator,
    problem_id: str,
    suite,
    *,
    seed: int,
    problem_idx: int,
    seed_rep: int = 0,
    reward_measure: str = "aocc",
    aocc_decades: float = 4.0,
    source_only: bool = False,
    **start_options,
) -> Episode | None:
    """Run one held-out episode under every hand-off, all with the same post-switch seed.
    None when the source has no full state at the switch.

    ``start_options``: ``fe_multiplier``, ``n_source``, ``n_target`` and ``switch_cdb``
    of ``start_heldout``, which should match training."""
    start = start_heldout(
        translator,
        problem_id,
        suite,
        seed=seed,
        problem_idx=problem_idx,
        seed_rep=seed_rep,
        **start_options,
    )
    if start is None:
        return None
    sw = start.switch
    segment_seed = derive_seed(seed, problem_idx, Stream.SEGMENT, seed_rep)
    scorer = SwitchScorer(
        sw, modes=["absolute"], seeds=[segment_seed], measure=reward_measure, decades=aocc_decades
    )

    def rng():
        return np.random.default_rng(segment_seed)

    source_state = to_canonical(sw.source_algo, sw.source_native)
    translated_state, action = translate_with_action(
        translator, source_state, sw.n_handoff, rng(), native_pool(sw.source_native)
    )
    natives = {
        "translated": from_canonical(translated_state),
        "prior": scorer.relative_baseline_native(segment_seed),
        "population": shared_handoff(sw.source_native, sw.n_handoff, sw.target_algo, rng()),
        "cold": None,
    }
    results = {}
    for name, native in natives.items():
        if name == "population" and not has_prior(sw.target_algo):
            results[name] = results["prior"]  # the same hand-off
        else:
            _, results[name] = scorer.run_target(native, segment_seed)
    if source_only:
        results["source_only"] = run_source_only(start)
    results["target_only"] = run_target_only(start, segment_seed)

    row = {
        "problem_id": problem_id,
        "optimum": sw.optimum,
        "best_after_warmup": sw.best_y,
        "switch_frac": sw.n_fe / sw.max_fe,
        **{f"best_{k}": float(r["best_so_far_y"]) for k, r in results.items()},
        # A run without a switch starts at FE 0: scored over the same window.
        **{
            f"aocc_{k}": scorer.term(r, skip=sw.n_fe if k in REFERENCES else 0)
            for k, r in results.items()
        },
        **ert_columns(start, results),
        # A policy collapsed to (or stuck at) the all-zero action shows here.
        "action_rms": float(np.sqrt(np.mean(action**2))),
        "action_max_abs": float(np.abs(action).max()),
        **correction_columns(
            translator.decoder, action, source_state.d, natives["translated"], natives["prior"]
        ),
    }
    return Episode(
        row,
        start,
        results,
        source_state,
        translated_state,
        natives["prior"],
        segment_seed,
    )


def function_label(problem_id: str) -> str:
    """``f01`` ... ``f24`` for a BBOB problem, ``mix`` for a mixture."""
    if problem_id.startswith("bbob_f"):
        return f"f{int(problem_id[6:9]):02d}"
    return "mix" if problem_id.startswith("mabbob_") else "other"


def _aocc_wins(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row win score of AOCC ``a`` over ``b`` (1 win, 0.5 tie, 0 loss)
    and the tie mask."""
    tie = np.abs(a - b) <= AOCC_TIE_TOL
    return np.where(tie, 0.5, (a > b).astype(float)), tie


def heldout_metrics(rows) -> dict:
    """Aggregate the rows of ``play_episode`` into scalar metrics.

    * ``log10_prec/*``: mean log10 of ``best_y - optimum`` (clipped at 1e-8;
      lower = better), comparable across problems of very different scale.
    * ``win_rate/translated_vs_*``: fraction of rows where translated ends
      strictly better (final best value; an exact tie counts as a loss, kept
      for continuity with earlier runs); ``tie_rate/final_vs_*`` the ties.
    * ``reward/relative``: mean AOCC of translated minus prior: the training
      reward under ``--reward-mode relative``, on these problems.
    * ``win_rate/aocc_vs_*``: AOCC-based, ties (within ``AOCC_TIE_TOL``) count
      half; ``tie_rate/aocc_vs_*`` the ties. This is what training optimizes.
    * ``by_fn/<fNN>/...``: ``reward/relative`` and ``win_rate/aocc_vs_prior``
      per BBOB function (``mix`` for mixtures).
    * ``action/*``: size of the action; ``action/factor_rms`` and ``action/cov_change``
      are the means of ``correction_columns``.
    """
    if not rows:
        return {"n_problems": 0}
    runs = [k for k in HANDOFFS + REFERENCES if f"best_{k}" in rows[0]]
    others = [k for k in runs if k != "translated"]

    def column(name: str) -> np.ndarray:
        return np.array([r[name] for r in rows], dtype=float)

    best = {k: column(f"best_{k}") for k in runs}
    aocc = {k: column(f"aocc_{k}") for k in runs}
    m = {"n_problems": len(rows)}
    for k in runs:
        prec = np.maximum(best[k] - column("optimum"), 1e-8)
        m[f"log10_prec/{k}"] = float(np.log10(prec).mean())
    for k in others:
        m[f"win_rate/translated_vs_{k}"] = float((best["translated"] < best[k]).mean())
        m[f"tie_rate/final_vs_{k}"] = float((best["translated"] == best[k]).mean())
        wins, tie = _aocc_wins(aocc["translated"], aocc[k])
        m[f"win_rate/aocc_vs_{k}"] = float(wins.mean())
        m[f"tie_rate/aocc_vs_{k}"] = float(tie.mean())

    diff = aocc["translated"] - aocc["prior"]
    m["reward/relative"] = float(diff.mean())
    m["reward/coldtarget"] = float((aocc["translated"] - aocc["target_only"]).mean())
    labels = np.array([function_label(r["problem_id"]) for r in rows])
    for f in sorted(set(labels)):
        sel = labels == f
        wins, _ = _aocc_wins(aocc["translated"][sel], aocc["prior"][sel])
        m[f"by_fn/{f}/reward/relative"] = float(diff[sel].mean())
        m[f"by_fn/{f}/win_rate/aocc_vs_prior"] = float(wins.mean())

    largest = column("action_max_abs")
    m["action/rms"] = float(column("action_rms").mean())
    m["action/max_abs"] = float(largest.max())
    m["action/nonzero_frac"] = float((largest > ACTION_ZERO_TOL).mean())
    for name in ("factor_rms", "cov_change"):  # targets that have them
        if name in rows[0]:
            m[f"action/{name}"] = float(column(name).mean())
    return m


def evaluate_heldout(
    translator,
    test_ids,
    *,
    seed=123,
    max_problems=None,
    progress=False,
    seed_reps=1,
    **options,
):
    """Evaluate ``translator`` on ``test_ids``; ``options`` are those of ``play_episode``.

    The problem subset (``heldout_order``), switch points and optimizer seeds are a
    pure function of ``seed``, so repeated calls (e.g. successive checkpoints) score
    the same episodes. Each episode runs ``seed_reps`` times with different optimizer
    seeds; all runs are pooled into the metrics (``n_problems`` counts distinct
    problems, ``n_runs`` problem x seed runs). Runs on a CPU copy of ``translator``.

    Returns ``(metrics, rows)``; ``metrics`` is flat, ``{"<SRC>_to_<TGT>/<metric>": value}``.
    """
    translator = copy.deepcopy(translator).cpu().eval()
    suite = IOHSuite()
    direction = f"{translator.algo_a}_to_{translator.algo_b}"
    ids = heldout_order(test_ids, seed, max_problems)
    if progress:
        from tqdm import tqdm

        ids = tqdm(ids, desc=direction, unit="prob", leave=False)
    rows = []
    for idx, pid in enumerate(ids):
        for rep in range(seed_reps):
            episode = play_episode(
                translator, pid, suite, seed=seed, problem_idx=idx, seed_rep=rep, **options
            )
            if episode is not None:
                rows.append(episode.row)
    m = heldout_metrics(rows)
    if rows:
        m["n_runs"] = len(rows)
        m["n_problems"] = len({r["problem_id"] for r in rows})
    return {f"{direction}/{k}": v for k, v in m.items()}, rows


def heldout_order(test_ids, seed: int, max_problems: int | None = None) -> list[str]:
    """``test_ids`` shuffled with ``seed`` and capped, so a capped run samples every
    function. A problem's position seeds its episode."""
    ids = list(test_ids)
    np.random.default_rng(seed).shuffle(ids)
    return ids[:max_problems]
