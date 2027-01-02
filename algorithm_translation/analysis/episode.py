"""The held-out evaluation's episodes (``evaluation.heldout.play_episode``) with what
the behaviour figures need on top: convergence curves, CMA-ES geometry and the encoder
latent, over the held-out and the training problems."""

from __future__ import annotations

import numpy as np
import pandas as pd

from algorithm_translation.analysis.common import GRID
from algorithm_translation.analysis.geometry import cmaes_geometry
from algorithm_translation.analysis.latent import encode_g, warp_invariance
from algorithm_translation.evaluation.heldout import (
    REFERENCES,
    Episode,
    function_label,
    play_episode,
    start_heldout,
)
from algorithm_translation.rl.episode import EpisodeConfig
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


def run_episode(
    translator, problem_id, suite, config: EpisodeConfig, *, warp_seeds=(0, 1), **options
):
    """``play_episode`` plus what the behaviour analysis needs. Returns ``(row, behaviour
    columns, trajectory)``, or None when the source has no full state at the switch."""
    ep = play_episode(translator, problem_id, suite, config, **options)
    if ep is None:
        return None
    sw = ep.start.switch
    g0 = encode_g(translator, ep.source_state)  # the encoder's global latent
    extra = {
        "function": function_label(problem_id),
        "dim": ep.source_state.d,
        "direction": f"{sw.source_algo}->{sw.target_algo}",
        "remaining_gap": sw.best_y - sw.optimum,
    }
    spectra = {"tr_c_eig": None, "prior_c_eig": None}
    if sw.target_algo == "CMAES":
        columns, spectra = _cmaes_columns(ep)
        extra |= columns
    # Do g and the decoded shape ignore a monotone rescaling of the objective values?
    if warp_seeds:
        extra["warp_dg"], extra["warp_dcond"] = warp_invariance(
            translator,
            ep.source_state,
            sw.n_handoff,
            ep.segment_seed,
            g0,
            extra.get("tr_condition", float("nan")),
            warp_seeds,
        )
    trajectory = {
        "dim": extra["dim"],
        "function": extra["function"],
        "g": g0,
        "curves": _curves(ep, config.aocc_decades),
        **spectra,
    }
    return ep.row, extra, trajectory


def split_results(results: list) -> tuple[list[dict], pd.DataFrame, list[dict]]:
    """``run_episode``'s results, without the empty ones, as the evaluation's rows, the
    table with the behaviour columns added, and the trajectories."""
    results = [r for r in results if r is not None]
    rows = [row for row, _, _ in results]
    table = pd.DataFrame([{**row, **extra} for row, extra, _ in results])
    return rows, table, [trajectory for _, _, trajectory in results]


def collect_train_latents(translator, train_ids, config: EpisodeConfig, n: int, seed: int):
    """Encoder latents g for a sample of TRAINING problems (warmup + encode only,
    no target runs) -- the reference manifold for the held-out OOD distance."""
    suite = IOHSuite()
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(train_ids), size=min(n, len(train_ids)), replace=False)
    gs = []
    for c, idx in enumerate(pick):
        start = start_heldout(
            translator.algo_a,
            translator.algo_b,
            train_ids[int(idx)],
            suite,
            config,
            seed=seed,
            problem_idx=int(idx),
        )
        if start is not None:
            state = to_canonical(translator.algo_a, start.switch.source_native)
            gs.append(encode_g(translator, state))
        if (c + 1) % 50 == 0:
            print(f"  train-latent {c + 1}/{len(pick)}", flush=True)
    return np.vstack(gs) if gs else np.empty((0, 0))
