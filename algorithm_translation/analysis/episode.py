"""One held-out episode (warmup once, score every hand-off, record trajectories
and CMA-ES geometry) and the collection loops over the held-out / training sets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from algorithm_translation.analysis.common import GRID
from algorithm_translation.analysis.geometry import cmaes_geometry
from algorithm_translation.analysis.latent import encode_g, warp_invariance
from algorithm_translation.cli import population_sizes
from algorithm_translation.evaluation.anytime import ERT_TARGETS
from algorithm_translation.evaluation.heldout import (
    REFERENCES,
    function_label,
    run_references,
    translate_with_action,
)
from algorithm_translation.models.prior import has_prior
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
    augment_native,
    from_canonical,
    has_full_state,
    native_pool,
    to_canonical,
)
from algorithm_translation.suite import IOHSuite


def run_episode(
    pair,
    source,
    target,
    problem_id,
    suite,
    *,
    fe_multiplier,
    n_src,
    n_tgt,
    seed,
    problem_idx,
    seed_rep,
    switch_cdb,
    decades=4.0,
    warp_seeds=(0, 1),
    latent_only=False,
):
    """Mirrors evaluation.heldout.evaluate_problem (same seeds, same metric keys)
    and additionally returns per-hand-off trajectories and CMA-ES geometry.
    Returns (row, traj) or None when the source has no full state at the switch."""
    prob = suite.get_problem(problem_id)
    dim = prob.dimension
    cfg = problem_cfg(prob)
    max_fe = fe_multiplier * dim
    pop = max(n_src or 20, n_tgt or 20)

    rng = np.random.default_rng(derive_seed(seed, problem_idx, Stream.EPISODE))
    switch, x_probe, y_probe = sample_episode_start(prob, max_fe, pop, rng, switch_cdb)
    i_best = int(np.argmin(y_probe))
    warmup_seed = derive_seed(seed, problem_idx, Stream.WARMUP, seed_rep)
    src = make_optimizer(
        source,
        cfg,
        max_fe=max_fe,
        target_fe=switch,
        seed=warmup_seed,
        n_individuals=n_src,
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
    if opt_val is None:
        return None  # curves/ERT need a known optimum (all BBOB have one)

    src_canon = to_canonical(source, native_src)
    g0 = encode_g(pair, src_canon)  # the encoder's global latent for this state
    if latent_only:  # reference-manifold pass: skip the target runs
        return None, {"dim": dim, "function": function_label(problem_id), "g": g0}

    seg_seed = derive_seed(seed, problem_idx, Stream.SEGMENT, seed_rep)
    n_handoff = handoff_size(target, cfg, max_fe, n_tgt, native_src)
    scorer = SwitchScorer(
        SwitchPoint(
            cfg=cfg,
            max_fe=max_fe,
            n_fe=src.n_function_evaluations,
            best_y=best_after_warmup,
            scale=max(best_after_warmup - opt_val, 1e-12),
            optimum=opt_val,
            source_algo=source,
            target_algo=target,
            source_native=native_src,
            n_source=n_src,
            n_target=n_tgt,
            n_handoff=n_handoff,
        ),
        modes=["coldtarget"],
        seeds=[seg_seed],
        measure="aocc",
        decades=decades,
    )

    translated_state, action = translate_with_action(
        pair,
        src_canon,
        target,
        n_handoff,
        np.random.default_rng(seg_seed),
        native_pool(native_src),
    )
    _, tr_res = scorer.run_target(from_canonical(translated_state), seg_seed)
    lossy = shared_handoff(native_src, n_handoff, target, np.random.default_rng(seg_seed))
    _, lossy_res = scorer.run_target(lossy, seg_seed)
    prior_native_d = None
    if has_prior(target):
        prior_native_d = scorer.relative_baseline_native(seg_seed)
        _, prior_res = scorer.run_target(prior_native_d, seg_seed)
    else:
        prior_res = lossy_res
    _, cold_res = scorer.run_target(None, seg_seed)
    results = {"translated": tr_res, "prior": prior_res, "lossy": lossy_res, "cold": cold_res}
    refs = run_references(scorer.switch, x_probe, y_probe, warmup_seed, seg_seed)
    n_fe = scorer.switch.n_fe

    row = {
        "problem_id": problem_id,
        "function": function_label(problem_id),
        "dim": dim,
        "direction": f"{source}->{target}",
        "switch_fe": int(switch),
        "frac_budget": float(switch / max_fe),
        "optimum": opt_val,
        "best_after_warmup": best_after_warmup,
        "remaining_gap": best_after_warmup - opt_val,
        "action_rms": float(np.sqrt(np.mean(action**2))) if action.size else 0.0,
        "action_max_abs": float(np.abs(action).max()) if action.size else 0.0,
        **{
            f"best_{k}": float(r.get("best_so_far_y", float("inf")))
            for k, r in (results | refs).items()
        },
        **{f"aocc_{k}": scorer.term(r) for k, r in results.items()},
        **{f"aocc_{k}": scorer.term(r, skip=n_fe) for k, r in refs.items()},
    }

    # --- CMA-ES geometry (target side) --------------------------------------- #
    prior_c_eig = None
    if target == "CMAES":
        swarm_x = np.asarray(native_src.get("x"), dtype=float)
        prior_state = to_canonical(target, prior_native_d) if prior_native_d is not None else None
        prior_cov = (
            None
            if prior_state is None
            else np.asarray(prior_state.specific["sigma_cov"].detach().cpu().numpy(), dtype=float)
        )
        geom = cmaes_geometry(translated_state, swarm_x=swarm_x, prior_cov=prior_cov)
        for k, v in geom.items():
            if k != "c_eig":
                row[f"tr_{k}"] = v
        if prior_state is not None:
            gp = cmaes_geometry(prior_state)
            prior_c_eig = gp.get("c_eig")
            row["prior_step_scale"] = gp.get("step_scale", float("nan"))
            row["prior_condition"] = gp.get("condition", float("nan"))
            row["prior_pc_norm"] = gp.get("pc_norm", float("nan"))
            row["prior_ps_norm"] = gp.get("ps_norm", float("nan"))
    else:
        geom = {}

    # --- latent warp-invariance: does g (and the decoded shape) ignore a ----- #
    # monotone rescaling of the objective values?
    if warp_seeds:
        row["warp_dg"], row["warp_dcond"] = warp_invariance(
            pair,
            src_canon,
            target,
            n_handoff,
            seg_seed,
            g0,
            row.get("tr_condition", float("nan")),
            warp_seeds,
        )

    # --- trajectories: convergence curve + FE-to-target per hand-off --------- #
    g_hi = max(best_after_warmup - opt_val, 1e-12)
    traj = {
        "dim": dim,
        "function": row["function"],
        "g": g0,
        "curves": {},
        "ttt": {},
        "tr_c_eig": geom.get("c_eig"),
        "prior_c_eig": prior_c_eig,
    }
    for k, r in (results | refs).items():
        yh = r.get("y_history")
        if yh is None or len(yh) == 0:
            continue
        y = np.asarray(yh, dtype=float).ravel()
        best = np.minimum.accumulate(y)
        if k in REFERENCES:  # a run without a switch starts at FE 0
            fe = np.arange(len(best))
        else:
            fe = n_fe + np.arange(len(best))
            if k != "cold":  # a fresh target does not know the incumbent
                best = np.minimum(best_after_warmup, best)
        gap = np.clip(best - opt_val, g_hi * 10.0 ** (-decades), g_hi)
        v = np.log10(g_hi / gap) / decades  # [0,1], = AOCC integrand
        t = fe / max_fe  # budget fraction
        traj["curves"][k] = np.interp(np.linspace(0, 1, GRID), np.clip(t, 0, 1), v)
        traj["ttt"][k] = _fe_to_targets(best - opt_val, fe / max_fe)
    return row, traj


def _fe_to_targets(gap: np.ndarray, frac: np.ndarray) -> dict:
    """Budget fraction at which the best-so-far gap first reaches each ERT
    target, NaN if never (``gap`` and ``frac`` are aligned, gap non-increasing)."""
    out = {}
    for tau in ERT_TARGETS:
        hit = np.flatnonzero(gap <= tau)
        out[float(tau)] = float(frac[hit[0]]) if hit.size else float("nan")
    return out


def collect(pair, args, test_ids, directions, switch_cdb):
    suite = IOHSuite()
    sizes = population_sizes(args)
    # Same problem order as evaluate_heldout, so the same (problem, switch point,
    # seed) episodes as `uv run eval`, and a capped run samples every function.
    ids = list(test_ids)
    np.random.default_rng(args.seed).shuffle(ids)
    if args.max_problems:
        ids = ids[: args.max_problems]
    rows, trajs = [], []
    total = len(ids) * len(directions) * args.eval_reps
    done = 0
    for source, target in directions:
        n_src, n_tgt = sizes.get(source), sizes.get(target)
        for p_idx, pid in enumerate(ids):
            for rep in range(args.eval_reps):
                done += 1
                res = run_episode(
                    pair,
                    source,
                    target,
                    pid,
                    suite,
                    fe_multiplier=args.fe_multiplier,
                    n_src=n_src,
                    n_tgt=n_tgt,
                    seed=args.seed,
                    problem_idx=p_idx,
                    seed_rep=rep,
                    switch_cdb=switch_cdb,
                    warp_seeds=tuple(range(args.warp_seeds)),
                )
                if res is not None:
                    rows.append(res[0])
                    trajs.append(res[1])
                if done % 50 == 0 or done == total:
                    print(f"  {done}/{total} episodes", flush=True)
    return pd.DataFrame(rows), trajs


def collect_train_latents(pair, args, train_ids, switch_cdb, source, target, n):
    """Encoder latents g for a sample of TRAINING problems (warmup + encode only,
    no target runs) -- the reference manifold for the held-out OOD distance."""
    suite = IOHSuite()
    sizes = population_sizes(args)
    n_src, n_tgt = sizes.get(source), sizes.get(target)
    pool = [i for i in train_ids if i.startswith("bbob_")]  # pure BBOB only
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    gs = []
    for c, idx in enumerate(pick):
        res = run_episode(
            pair,
            source,
            target,
            pool[int(idx)],
            suite,
            fe_multiplier=args.fe_multiplier,
            n_src=n_src,
            n_tgt=n_tgt,
            seed=args.seed,
            problem_idx=int(idx),
            seed_rep=0,
            switch_cdb=switch_cdb,
            warp_seeds=(),
            latent_only=True,
        )
        if res is not None:
            gs.append(res[1]["g"])
        if (c + 1) % 50 == 0:
            print(f"  train-latent {c + 1}/{len(pick)}", flush=True)
    return np.vstack(gs) if gs else np.empty((0, 0))
