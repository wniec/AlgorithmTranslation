"""The held-out evaluation's episodes (``evaluation.heldout.play_episode``) with what
the behaviour figures need on top: convergence curves, CMA-ES geometry and the encoder
latent, over the held-out and the training problems."""

from __future__ import annotations

import numpy as np
import pandas as pd

from algorithm_translation.analysis.common import GRID
from algorithm_translation.analysis.geometry import cmaes_geometry
from algorithm_translation.analysis.latent import encode_g, warp_invariance
from algorithm_translation.cli import population_sizes
from algorithm_translation.evaluation.heldout import (
    REFERENCES,
    Episode,
    function_label,
    heldout_order,
    play_episode,
    start_heldout,
)
from algorithm_translation.state.canonical import to_canonical
from algorithm_translation.suite import IOHSuite


def _curves(ep: Episode, decades: float) -> dict[str, np.ndarray]:
    """Per run, the fraction of the log-gap at the switch closed so far (the AOCC
    integrand, in [0, 1]) over the budget fraction, on ``GRID`` points."""
    sw = ep.start.switch
    g_hi = max(sw.best_y - sw.optimum, 1e-12)
    curves = {}
    for k, r in ep.results.items():
        if len(r["y_history"]) == 0:
            continue
        best = np.minimum.accumulate(r["y_history"])
        # A run without a switch starts at FE 0.
        fe = np.arange(len(best)) + (0 if k in REFERENCES else sw.n_fe)
        if k not in ("cold", *REFERENCES):  # a fresh target does not know the incumbent
            best = np.minimum(sw.best_y, best)
        gap = np.clip(best - sw.optimum, g_hi * 10.0 ** (-decades), g_hi)
        v = np.log10(g_hi / gap) / decades
        curves[k] = np.interp(np.linspace(0, 1, GRID), np.clip(fe / sw.max_fe, 0, 1), v)
    return curves


def _cmaes_columns(ep: Episode) -> tuple[dict, dict]:
    """``(row columns, eigenvalue spectra)`` of the decoded CMA-ES state and its prior."""
    prior = to_canonical("CMAES", ep.prior_native)
    decoded = cmaes_geometry(
        ep.translated_state,
        swarm_x=np.asarray(ep.start.switch.source_native["x"], dtype=float),
        prior_cov=prior.specific["sigma_cov"].numpy().astype(float),
    )
    base = cmaes_geometry(prior)
    row = {f"tr_{k}": v for k, v in decoded.items() if k != "c_eig"}
    row |= {f"prior_{k}": base[k] for k in ("step_scale", "condition", "pc_norm", "ps_norm")}
    return row, {"tr_c_eig": decoded["c_eig"], "prior_c_eig": base["c_eig"]}


def run_episode(translator, problem_id, suite, *, aocc_decades=4.0, warp_seeds=(0, 1), **options):
    """``play_episode`` plus the behaviour columns. Returns ``(row, trajectory)``, or None
    when the source has no full state at the switch."""
    ep = play_episode(translator, problem_id, suite, aocc_decades=aocc_decades, **options)
    if ep is None:
        return None
    sw = ep.start.switch
    g0 = encode_g(translator, ep.source_state)  # the encoder's global latent
    row = {
        **ep.row,
        "function": function_label(problem_id),
        "dim": ep.source_state.d,
        "direction": f"{sw.source_algo}->{sw.target_algo}",
        "remaining_gap": sw.best_y - sw.optimum,
    }
    spectra = {"tr_c_eig": None, "prior_c_eig": None}
    if sw.target_algo == "CMAES":
        columns, spectra = _cmaes_columns(ep)
        row |= columns
    # Do g and the decoded shape ignore a monotone rescaling of the objective values?
    if warp_seeds:
        row["warp_dg"], row["warp_dcond"] = warp_invariance(
            translator,
            ep.source_state,
            sw.n_handoff,
            ep.segment_seed,
            g0,
            row.get("tr_condition", float("nan")),
            warp_seeds,
        )
    trajectory = {
        "dim": row["dim"],
        "function": row["function"],
        "g": g0,
        "curves": _curves(ep, aocc_decades),
        **spectra,
    }
    return row, trajectory


def collect(translator, args, test_ids, switch_cdb):
    suite = IOHSuite()
    n_source, n_target = population_sizes(args)
    # Same problem order as evaluate_heldout, so the same (problem, switch point,
    # seed) episodes as `uv run eval`.
    ids = heldout_order(test_ids, args.seed, args.max_problems or None)
    rows, trajs = [], []
    total = len(ids) * args.eval_reps
    done = 0
    for p_idx, pid in enumerate(ids):
        for rep in range(args.eval_reps):
            res = run_episode(
                translator,
                pid,
                suite,
                fe_multiplier=args.fe_multiplier,
                n_source=n_source,
                n_target=n_target,
                seed=args.seed,
                problem_idx=p_idx,
                seed_rep=rep,
                switch_cdb=switch_cdb,
                source_only=True,
                warp_seeds=tuple(range(args.warp_seeds)),
            )
            if res is not None:
                rows.append(res[0])
                trajs.append(res[1])
            done += 1
            if done % 50 == 0 or done == total:
                print(f"  {done}/{total} episodes", flush=True)
    return pd.DataFrame(rows), trajs


def collect_train_latents(translator, args, train_ids, switch_cdb, n):
    """Encoder latents g for a sample of TRAINING problems (warmup + encode only,
    no target runs) -- the reference manifold for the held-out OOD distance."""
    suite = IOHSuite()
    n_source, n_target = population_sizes(args)
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(train_ids), size=min(n, len(train_ids)), replace=False)
    gs = []
    for c, idx in enumerate(pick):
        start = start_heldout(
            translator,
            train_ids[int(idx)],
            suite,
            fe_multiplier=args.fe_multiplier,
            n_source=n_source,
            n_target=n_target,
            seed=args.seed,
            problem_idx=int(idx),
            switch_cdb=switch_cdb,
        )
        if start is not None:
            state = to_canonical(translator.algo_a, start.switch.source_native)
            gs.append(encode_g(translator, state))
        if (c + 1) % 50 == 0:
            print(f"  train-latent {c + 1}/{len(pick)}", flush=True)
    return np.vstack(gs) if gs else np.empty((0, 0))
