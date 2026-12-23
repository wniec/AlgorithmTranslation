"""Held-out evaluation with one switch per problem.

For each held-out problem the source optimizer warms up to a switch point drawn
exactly as in training (``rl.env.sample_episode_start``), then the target runs
to the end of the budget under three hand-offs:

* **translated** — the source state run through the translator;
* **prior**      — the hand-off available without a network, exactly the
  training ``relative`` baseline (the computed warm start for a target with a
  prior, the shared population otherwise);
* **lossy**      — only the shared population;
* **cold**       — a fresh target that ignores the source and has only the budget
  left after the switch.

With ``references=True`` two runs without any switch are added (``run_references``):

* **source_only** — the same source run, not stopped at the switch;
* **target_only** — the target alone from the first evaluation, with the full budget.

Each row carries every hand-off's final best value and its AOCC term (the
training reward's per-run score, ``SwitchScorer.term``), so ``reward/relative``
is directly comparable to the training reward under ``--reward-mode
relative``. It also carries the ``coldtarget`` reward of the translated run and
the size of the deterministic action, and per hand-off the FE at which each
precision target was reached (``ert_columns``), the input of the analysis' ERT.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from algorithm_translation.evaluation.anytime import HANDOFF_ERT_TARGETS, fe_to_targets
from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior import has_prior, target_population
from algorithm_translation.rl.env import sample_episode_start
from algorithm_translation.rl.scoring import SwitchPoint, SwitchScorer
from algorithm_translation.runs import (
    handoff_pool_size,
    handoff_size,
    make_optimizer,
    problem_cfg,
    shared_handoff,
)
from algorithm_translation.seeding import Stream, derive_seed
from algorithm_translation.state.canonical import (
    CanonicalState,
    augment_native,
    collate,
    from_canonical,
    has_full_state,
    native_pool,
    resample_population,
    to_canonical,
)
from algorithm_translation.suite import IOHSuite

HANDOFFS = ("translated", "prior", "lossy", "cold")
# Runs of one optimizer alone over the whole budget (no switch).
REFERENCES = ("source_only", "target_only")
# Two AOCC terms closer than this count as a tie (half a win).
AOCC_TIE_TOL = 1e-6
# An action counts as non-zero when any coordinate exceeds this in magnitude.
ACTION_ZERO_TOL = 1e-6


def ert_columns(src, y_probe, results: dict, refs: dict, optimum, max_fe: int) -> dict:
    """What ERT needs from one episode: ``max_fe``, ``switch_fe`` (FEs spent when
    the target takes over) and ``fe_<run>_<target>``, the FE at which the
    precision first reaches each of ``HANDOFF_ERT_TARGETS`` (``inf`` if not within
    ``max_fe``).

    ``results`` are the hand-offs, which continue the warmed-up ``src``; ``refs`` the
    runs without a switch (``run_references``; may be empty).

    FEs count the whole run: probe, warmup and target (``target_only`` has neither
    probe nor warmup). So a target the source
    already reached before the switch costs every hand-off the same. Read from
    ``fitness_history`` because ``y_history`` is float32, too coarse for the fine
    targets. Without a known optimum only the two budget columns are returned."""
    cols = {"max_fe": int(max_fe), "switch_fe": int(src.n_function_evaluations)}
    if optimum is None:
        return cols
    i_best = int(np.argmin(y_probe))
    probe = [(i_best + 1, float(y_probe[i_best]))]
    before = {"source_only": probe, "target_only": []}
    handoff = [*probe, *src.fitness_history]
    for k, r in (results | refs).items():
        history = [*before.get(k, handoff), *r["fitness_history"]]
        hits = fe_to_targets(history, optimum, HANDOFF_ERT_TARGETS)
        for target, fe in zip(HANDOFF_ERT_TARGETS, hits, strict=True):
            cols[f"fe_{k}_{target:.0e}"] = fe if fe <= max_fe else float("inf")
    return cols


def translate_with_action(
    pair,
    state: CanonicalState,
    target_algo: str,
    n_target: int | None = None,
    rng: np.random.Generator | None = None,
    pool=None,
) -> tuple[CanonicalState, np.ndarray]:
    """Translate ``state`` deterministically and also return the action: the
    flat normalized coordinates the decoder head emits before they are rebuilt
    into the target's fields. For CMA-ES these are the residual around the
    computed prior, so an all-zero action means "prior only".

    With ``n_target`` the translated state is resized to that population the
    way training resizes it (``ActorCritic._assemble_native``): a target whose
    prior is fitted on its own population (BOBYQA) is decoded on the resized
    one, every other target is decoded on the source's and resized after. A
    larger population is filled from the source's hand-off ``pool``
    (``native_pool``)."""
    rng = rng or np.random.default_rng(0)
    batch = collate([state])
    ctx = NormContext.from_shared(batch.positions, batch.values)
    head = pair.decoders[target_algo]
    with torch.no_grad():
        z = pair.encode(batch, ctx)
        coords = head.action_mean(z, batch.positions, ctx)
        batch = target_population(target_algo, batch, n_target, rng, pool)
        specific = head.build_state(coords, ctx, batch)
    out = CanonicalState(
        algo=target_algo,
        positions=batch.positions,
        values=batch.values,
        best_x=batch.best_x,
        best_y=batch.best_y,
        specific=specific,
    ).index(0)
    if n_target is not None and n_target != out.n:
        out = resample_population(out, n_target, rng, pool)
    return out, coords[0].cpu().numpy()


def run_references(sw: SwitchPoint, x_probe, y_probe, warmup_seed: int, segment_seed: int) -> dict:
    """The runs without a switch, for the episode of ``sw``: ``{name: result}``.

    Both cover the whole budget, so ``y_history`` starts at FE 0 (score them with
    ``SwitchScorer.term(..., skip=sw.n_fe)``, the window the hand-offs are scored
    on). ``source_only`` repeats the warmup (same probe and seed) and goes on to the
    end, so up to the switch it is the run that was handed over. ``target_only`` is
    the training env's ``coldtarget`` run. An optimizer that stops early keeps its
    best value for the rest of the budget."""
    i_best = int(np.argmin(y_probe))
    src = make_optimizer(
        sw.source_algo,
        sw.cfg,
        max_fe=sw.max_fe,
        target_fe=sw.max_fe,
        seed=warmup_seed,
        n_individuals=sw.n_source,
        best_y=float(y_probe[i_best]),
        n_fe_start=len(y_probe),
    )
    src.set_data(best_x=x_probe[i_best], best_y=float(y_probe[i_best]))
    source = src.optimize()
    target = make_optimizer(
        sw.target_algo,
        sw.cfg,
        max_fe=sw.max_fe,
        target_fe=sw.max_fe,
        seed=segment_seed,
        n_individuals=sw.n_target,
    ).optimize()
    out = {}
    for name, result, before in (("source_only", source, y_probe), ("target_only", target, [])):
        y = np.concatenate([before, np.asarray(result["y_history"], dtype=float).ravel()])
        if len(y) < sw.max_fe:
            y = np.append(y, np.full(sw.max_fe - len(y), result["best_so_far_y"]))
        out[name] = {**result, "y_history": y}
    return out


def evaluate_problem(
    pair,
    source,
    target,
    problem_id,
    suite,
    *,
    fe_multiplier,
    n_individuals,
    seed,
    problem_idx,
    seed_rep=0,
    n_individuals_target=None,
    reward_measure="aocc",
    aocc_decades=4.0,
    switch_cdb=1.0,
    references=False,
):
    """One held-out episode. Returns a row dict, or None when the source has
    no full state at the switch.

    ``n_individuals`` sizes the source (and, unless ``n_individuals_target`` is
    given, the target) population. ``switch_cdb`` should be the trainer's
    ``--switch-cdb``. ``seed_rep`` re-runs the same problem and switch point
    with different optimizer seeds. ``reward_coldtarget`` is the training
    env's ``coldtarget`` reward for the translated hand-off. ``references`` adds
    ``best_*`` / ``aocc_*`` of the two runs without a switch (``REFERENCES``)."""
    prob = suite.get_problem(problem_id)
    dim = prob.dimension
    cfg = problem_cfg(prob)
    max_fe = fe_multiplier * dim
    n_tgt = n_individuals if n_individuals_target is None else n_individuals_target
    pop = max(n_individuals or 20, n_tgt or 20)  # as TranslationEnv.reset

    rng = np.random.default_rng(derive_seed(seed, problem_idx, Stream.EPISODE))
    switch, x_probe, y_probe = sample_episode_start(prob, max_fe, pop, rng, switch_cdb)
    i_best = int(np.argmin(y_probe))

    # --- warm up the source optimizer to the switch ---------------------- #
    warmup_seed = derive_seed(seed, problem_idx, Stream.WARMUP, seed_rep)
    src = make_optimizer(
        source,
        cfg,
        max_fe=max_fe,
        target_fe=switch,
        seed=warmup_seed,
        n_individuals=n_individuals,
        best_y=float(y_probe[i_best]),
        n_fe_start=len(y_probe),
    )
    src.set_data(best_x=x_probe[i_best], best_y=float(y_probe[i_best]))
    src.optimize()
    native_src = augment_native(src, dim, handoff_pool_size(target, cfg, max_fe, n_tgt))
    if not has_full_state(source, native_src):
        return None
    best_after_warmup = float(src.best_so_far_y)
    optimum = getattr(prob, "optimum", None)
    opt_val = float(optimum) if optimum is not None else None

    seg_seed = derive_seed(seed, problem_idx, Stream.SEGMENT, seed_rep)
    n_handoff = handoff_size(target, cfg, max_fe, n_tgt, native_src)
    scorer = SwitchScorer(
        SwitchPoint(
            cfg=cfg,
            max_fe=max_fe,
            n_fe=src.n_function_evaluations,
            best_y=best_after_warmup,
            scale=max(best_after_warmup - opt_val, 1e-12) if opt_val is not None else 1.0,
            optimum=opt_val,
            source_algo=source,
            target_algo=target,
            source_native=native_src,
            n_source=n_individuals,
            n_target=n_tgt,
            n_handoff=n_handoff,
        ),
        modes=["coldtarget"],
        seeds=[seg_seed],
        measure=reward_measure,
        decades=aocc_decades,
    )

    # --- three hand-offs over the remaining budget, same seed ------------ #
    translated_state, action = translate_with_action(
        pair,
        to_canonical(source, native_src),
        target,
        n_handoff,
        np.random.default_rng(seg_seed),
        native_pool(native_src),
    )
    _, translated_res = scorer.run_target(from_canonical(translated_state), seg_seed)
    lossy = shared_handoff(native_src, n_handoff, target, np.random.default_rng(seg_seed))
    _, lossy_res = scorer.run_target(lossy, seg_seed)
    if has_prior(target):
        _, prior_res = scorer.run_target(scorer.relative_baseline_native(seg_seed), seg_seed)
    else:  # the relative baseline is then the lossy hand-off itself
        prior_res = lossy_res
    _, cold_res = scorer.run_target(None, seg_seed)
    results = {
        "translated": translated_res,
        "prior": prior_res,
        "lossy": lossy_res,
        "cold": cold_res,
    }
    refs = (
        run_references(scorer.switch, x_probe, y_probe, warmup_seed, seg_seed)
        if references
        else {}
    )
    n_fe = scorer.switch.n_fe

    return {
        "problem_id": problem_id,
        "optimum": opt_val if opt_val is not None else float("nan"),
        "best_after_warmup": best_after_warmup,
        "switch_frac": n_fe / max_fe,
        **{
            f"best_{k}": float(r.get("best_so_far_y", float("inf")))
            for k, r in (results | refs).items()
        },
        **{f"aocc_{k}": scorer.term(r) for k, r in results.items()},
        **{f"aocc_{k}": scorer.term(r, skip=n_fe) for k, r in refs.items()},
        **ert_columns(src, y_probe, results, refs, opt_val, max_fe),
        "reward_coldtarget": scorer.term(translated_res) - scorer.baseline("coldtarget", seg_seed),
        # A policy collapsed to (or stuck at) the all-zero action shows here.
        "action_rms": float(np.sqrt(np.mean(action**2))) if action.size else 0.0,
        "action_max_abs": float(np.abs(action).max()) if action.size else 0.0,
    }


def function_label(problem_id: str) -> str:
    """``f01`` ... ``f24`` for a BBOB id, ``mix`` for a training mixture."""
    if problem_id.startswith("bbob_f"):
        return f"f{int(problem_id[6:9]):02d}"
    return "mix" if problem_id.startswith("mabbob_") else "other"


def _aocc_wins(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row win score of AOCC ``a`` over ``b`` (1 win, 0.5 tie, 0 loss)
    and the tie mask."""
    tie = np.abs(a - b) <= AOCC_TIE_TOL
    return np.where(tie, 0.5, (a > b).astype(float)), tie


def heldout_metrics(rows, by_function: bool = True) -> dict:
    """Aggregate the rows of one direction into scalar metrics.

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
      per BBOB function (``mix`` for mixtures), with ``by_function``.
    """
    if not rows:
        return {"n_problems": 0}
    runs = HANDOFFS + REFERENCES
    handoffs = [k for k in runs if all(f"best_{k}" in r for r in rows)]
    best = {k: np.array([r[f"best_{k}"] for r in rows]) for k in handoffs}
    opt = np.array([r.get("optimum", np.nan) for r in rows])
    m = {"n_problems": len(rows)}
    if np.isfinite(opt).all():
        for k in handoffs:
            prec = np.maximum(best[k] - opt, 1e-8)
            m[f"log10_prec/{k}"] = float(np.log10(prec).mean())
    for k in handoffs:
        if k == "translated":
            continue
        m[f"win_rate/translated_vs_{k}"] = float((best["translated"] < best[k]).mean())
        m[f"tie_rate/final_vs_{k}"] = float((best["translated"] == best[k]).mean())

    aocc_keys = [k for k in runs if all(f"aocc_{k}" in r for r in rows)]
    if "translated" in aocc_keys:
        aocc = {k: np.array([r[f"aocc_{k}"] for r in rows]) for k in aocc_keys}
        for k in aocc_keys:
            if k == "translated":
                continue
            wins, tie = _aocc_wins(aocc["translated"], aocc[k])
            m[f"win_rate/aocc_vs_{k}"] = float(wins.mean())
            m[f"tie_rate/aocc_vs_{k}"] = float(tie.mean())
        if "prior" in aocc:
            diff = aocc["translated"] - aocc["prior"]
            m["reward/relative"] = float(diff.mean())
            if by_function:
                labels = np.array([function_label(r.get("problem_id", "")) for r in rows])
                for f in sorted(set(labels)):
                    sel = labels == f
                    wins, _ = _aocc_wins(aocc["translated"][sel], aocc["prior"][sel])
                    m[f"by_fn/{f}/reward/relative"] = float(diff[sel].mean())
                    m[f"by_fn/{f}/win_rate/aocc_vs_prior"] = float(wins.mean())
    rc = [r["reward_coldtarget"] for r in rows if "reward_coldtarget" in r]
    if rc:
        m["reward/coldtarget"] = float(np.mean(rc))
    if all("action_rms" in r for r in rows):
        rms = np.array([r["action_rms"] for r in rows])
        mx = np.array([r["action_max_abs"] for r in rows])
        m["action/rms"] = float(rms.mean())
        m["action/max_abs"] = float(mx.max())
        m["action/nonzero_frac"] = float((mx > ACTION_ZERO_TOL).mean())
    return m


def evaluate_heldout(
    pair,
    test_ids,
    directions,
    *,
    fe_multiplier,
    n_for,
    seed=123,
    max_problems=None,
    suite=None,
    progress=False,
    reward_measure="aocc",
    aocc_decades=4.0,
    seed_reps=1,
    switch_cdb=1.0,
    references=False,
):
    """Evaluate ``pair`` on ``test_ids`` for each (source, target) in
    ``directions``; ``n_for(algo)`` gives each algorithm's population size.

    The problem subset (shuffled with ``seed``, capped at ``max_problems``),
    switch points and optimizer seeds are a pure function of ``seed``, so
    repeated calls (e.g. successive checkpoints) score the same episodes. Each
    episode runs ``seed_reps`` times with different optimizer seeds; all runs
    are pooled into the metrics (``n_problems`` counts distinct problems,
    ``n_runs`` problem x seed runs). Runs on a CPU copy of ``pair``.
    ``references`` also runs each optimizer alone (off for checkpoint evals: these
    runs cost two full budgets per episode and do not depend on the model).

    Returns ``(metrics, rows_by_direction)``: ``metrics`` is flat,
    ``{"<SRC>_to_<TGT>/<metric>": value}`` plus direction-averaged
    ``mean/<metric>``.
    """
    pair = copy.deepcopy(pair).cpu().eval()
    suite = suite or IOHSuite()
    ids = list(test_ids)
    np.random.default_rng(seed).shuffle(ids)
    if max_problems is not None:
        ids = ids[:max_problems]

    metrics, all_rows, per_dir = {}, {}, []
    for source, target in directions:
        it = ids
        if progress:
            from tqdm import tqdm

            it = tqdm(ids, desc=f"{source}->{target}", unit="prob", leave=False)
        rows = []
        for idx, pid in enumerate(it):
            for rep in range(seed_reps):
                row = evaluate_problem(
                    pair,
                    source,
                    target,
                    pid,
                    suite,
                    fe_multiplier=fe_multiplier,
                    n_individuals=n_for(source),
                    n_individuals_target=n_for(target),
                    seed=seed,
                    problem_idx=idx,
                    seed_rep=rep,
                    reward_measure=reward_measure,
                    aocc_decades=aocc_decades,
                    switch_cdb=switch_cdb,
                    references=references,
                )
                if row is not None:
                    rows.append(row)
        all_rows[(source, target)] = rows
        dm = heldout_metrics(rows)
        if rows:
            dm["n_runs"] = len(rows)
            dm["n_problems"] = len({r["problem_id"] for r in rows})
        per_dir.append(dm)
        metrics.update({f"{source}_to_{target}/{k}": v for k, v in dm.items()})
    if len(per_dir) > 1:
        keys = set.intersection(*(set(d) for d in per_dir))
        for k in sorted(keys - {"n_problems", "n_runs"}):
            metrics[f"mean/{k}"] = float(np.mean([d[k] for d in per_dir]))
    return metrics, all_rows
