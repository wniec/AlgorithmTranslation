#!/usr/bin/env python
"""Behaviour analysis of a trained translator, run locally on a checkpoint.

The holistic, post-hoc evaluation the training job does NOT do (`train.slurm`
only trains and saves; the in-training eval sees ~20 problems). Runs the full
held-out set (the checkpoint's stored lopo test functions) in the trained
direction only (env start is deterministic algo_a -> algo_b) and reports:

  OUTCOME   -- AOCC-vs-prior / final win rates and precision per hand-off, per
               BBOB function (heldout_metrics), and a function x dimension
               win-rate heatmap.
  DYNAMICS  -- post-switch convergence curves (median fraction of the log-gap
               closed vs budget, per hand-off) with a transient zoom, and an
               ERT-style FE-to-target-precision / speedup-vs-prior table.
  GEOMETRY  -- what the decoder emits vs the analytic prior: action magnitude,
               and for a CMA-ES target the full picture of Sigma = sigma^2 C and
               the CMA-ES state -- step scale, anisotropy (condition number),
               eigenvalue spectrum, principal-axis orientation vs the source
               swarm and vs the prior, mean re-centring, and evolution-path
               norms (p_c, p_s).

Usage (after copying the checkpoint off the cluster):

    uv run --group analysis python analysis/behaviour_analysis.py MADDE CMAES \
        --model models/MADDE_CMAES_grpo.pt --fe-multiplier 1000

Outputs to --out-dir: rows.csv, summary.md, g_held.npy (+ g_train.npy), and the
figures dynamics / geometry (only when the target is CMA-ES) / latent as
interactive HTML (plotly; plotly.min.js is written once beside them). A PNG of
each is also written when kaleido can render it (it needs a Chrome install:
`uv run --group analysis plotly_get_chrome`).

Needs the `analysis` dependency group: `uv run --group analysis python analysis/...`.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

# Sibling modules: running the script puts its own folder on sys.path.
from common import GRID, HANDOFFS
from plot_dynamics import fig_dynamics
from plot_geometry import fig_geometry
from plot_latent import fig_latent, latent_report

from algorithm_translation.cli import ALGO_CHOICES, make_parser, population_sizes
from algorithm_translation.cli.scenario import add_scenario_args, resolve_test_ids
from algorithm_translation.evaluation.anytime import ERT_TARGETS
from algorithm_translation.evaluation.heldout import (
    function_label,
    heldout_metrics,
    translate_with_action,
)
from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior import has_prior
from algorithm_translation.rl.env import sample_episode_start
from algorithm_translation.rl.scoring import SwitchPoint, SwitchScorer
from algorithm_translation.runs import handoff_size, make_optimizer, problem_cfg, shared_handoff
from algorithm_translation.seeding import Stream, derive_seed
from algorithm_translation.state.canonical import (
    CanonicalState,
    augment_native,
    collate,
    from_canonical,
    has_full_state,
    to_canonical,
)
from algorithm_translation.suite import IOHSuite
from algorithm_translation.suite.rubber_ruler import psi_grid
from algorithm_translation.train_loop import (
    load_checkpoint_split,
    load_translator,
    resolve_model_path,
)

# --------------------------------------------------------------------------- #
# geometry: what the CMA-ES decoder emits                                     #
# --------------------------------------------------------------------------- #


def cmaes_geometry(state, *, swarm_x=None, prior_cov=None) -> dict:
    """Decoded CMA-ES geometry of a canonical state (``sigma_cov`` = Sigma =
    sigma^2 C, plus ``mean`` and the evolution paths ``p_c`` / ``p_s``).

    Returns step scale, anisotropy, the sorted eigenvalues of the *shape* C
    (det(C)=1), the principal-axis orientation vs the source swarm and vs the
    prior, the mean offset from the incumbent (in sigmas), and the path norms."""
    sig = state.specific.get("sigma_cov")
    if sig is None:
        return {}
    cov = np.asarray(sig.detach().cpu().numpy(), dtype=float)
    cov = 0.5 * (cov + cov.T)
    w, V = np.linalg.eigh(cov)
    w = np.clip(w, 1e-24, None)
    step = float(np.exp(0.5 * np.mean(np.log(w))))  # det(Sigma)^(1/2D)
    out = {
        "step_scale": step,
        "condition": float(np.sqrt(w.max() / w.min())),
        "c_eig": sorted((w / step**2).tolist(), reverse=True),  # eigenvalues of C
    }
    top = V[:, int(np.argmax(w))]
    pc = state.specific.get("p_c")
    ps = state.specific.get("p_s")
    if pc is not None:
        out["pc_norm"] = float(np.linalg.norm(pc.detach().cpu().numpy()))
    if ps is not None:
        out["ps_norm"] = float(np.linalg.norm(ps.detach().cpu().numpy()))
    mean = state.specific.get("mean")
    if mean is not None:
        m = np.asarray(mean.detach().cpu().numpy(), dtype=float).ravel()
        inc = np.asarray(state.best_x.detach().cpu().numpy(), dtype=float).ravel()
        out["mean_shift"] = float(np.linalg.norm(m - inc) / max(step, 1e-12))
    if swarm_x is not None and np.ndim(swarm_x) == 2 and len(swarm_x) > 1:
        Xc = swarm_x - swarm_x.mean(0)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        out["orient_cos_swarm"] = float(abs(np.dot(top, Vt[0])))
    if prior_cov is not None:
        wp, Vp = np.linalg.eigh(0.5 * (prior_cov + prior_cov.T))
        out["orient_cos_prior"] = float(abs(np.dot(top, Vp[:, int(np.argmax(wp))])))
    return out


# --------------------------------------------------------------------------- #
# latent space: the encoder's global vector g                                 #
# --------------------------------------------------------------------------- #


def encode_g(pair, state) -> np.ndarray:
    """The encoder's global latent vector g (R^H) for a canonical source state."""
    batch = collate([state])
    ctx = NormContext.from_shared(batch.positions, batch.values)
    with torch.no_grad():
        lat = pair.encode(batch, ctx)
    return lat.global_vec[0].cpu().numpy()


def warp_values(state, seed: int):
    """A copy of ``state`` with its objective VALUE channel pushed through a
    random strictly-increasing map (rubber-ruler psi, min-max normalized over the
    state's own values). Positions and specifics are untouched: this isolates the
    encoder's sensitivity to monotone rescaling of fitness. NB only the shared
    value channel (+ best_y) is warped, not any value-like specific/aux field."""
    y = state.values.cpu().numpy().astype(float)
    by = float(state.best_y)
    lo = min(by, float(y.min()))
    span = (max(float(y.max()), by) - lo) or 1.0
    tg, pg = psi_grid(int(seed))

    def w(val):
        return lo + span * np.interp(np.clip((np.asarray(val) - lo) / span, 0, 1), tg, pg)

    return CanonicalState(
        state.algo,
        state.positions,
        torch.as_tensor(w(y), dtype=torch.float32),
        state.best_x,
        torch.as_tensor(float(w(by)), dtype=torch.float32),
        state.specific,
        state.aux,
    )


def warp_invariance(pair, src_state, target, n_handoff, seg_seed, g0, cond0, warp_seeds):
    """Median relative change in the latent g, and in the decoded CMA-ES
    condition number, when the source state's value channel is monotonically
    warped. Small = the representation/behaviour ignore the value scale."""
    dg, dcond = [], []
    for s in warp_seeds:
        ws = warp_values(src_state, s)
        dg.append(np.linalg.norm(encode_g(pair, ws) - g0) / (np.linalg.norm(g0) + 1e-9))
        if target == "CMAES" and np.isfinite(cond0):
            st, _ = translate_with_action(
                pair, ws, target, n_handoff, np.random.default_rng(seg_seed)
            )
            c = cmaes_geometry(st).get("condition", float("nan"))
            if np.isfinite(c):
                dcond.append(abs(c - cond0) / (cond0 + 1e-9))
    return (
        float(np.median(dg)) if dg else float("nan"),
        float(np.median(dcond)) if dcond else float("nan"),
    )


# --------------------------------------------------------------------------- #
# one held-out episode: warmup once, 4 hand-offs, trajectories + geometry      #
# --------------------------------------------------------------------------- #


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
    src = make_optimizer(
        source,
        cfg,
        max_fe=max_fe,
        target_fe=switch,
        seed=derive_seed(seed, problem_idx, Stream.WARMUP, seed_rep),
        n_individuals=n_src,
        best_y=float(y_probe[i_best]),
        n_fe_start=len(y_probe),
    )
    src.set_data(best_x=x_probe[i_best], best_y=float(y_probe[i_best]))
    src.optimize()
    native_src = augment_native(src, dim)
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
        pair, src_canon, target, n_handoff, np.random.default_rng(seg_seed)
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
        **{f"best_{k}": float(r.get("best_so_far_y", float("inf"))) for k, r in results.items()},
        **{f"aocc_{k}": scorer.term(r) for k, r in results.items()},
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
    for k, r in results.items():
        yh = r.get("y_history")
        if yh is None or len(yh) == 0:
            continue
        y = np.asarray(yh, dtype=float).ravel()
        best = np.minimum.accumulate(y)
        if k != "cold":  # post-switch runs know the incumbent and start at FE=switch
            best = np.minimum(best_after_warmup, best)
            fe = switch + np.arange(len(best))
        else:  # cold ran from FE 0; show its best-so-far over the whole run
            fe = np.arange(len(best))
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


# --------------------------------------------------------------------------- #
# collection                                                                  #
# --------------------------------------------------------------------------- #


def collect(pair, args, test_ids, directions, switch_cdb):
    suite = IOHSuite()
    sizes = population_sizes(args)
    ids = test_ids[: args.max_problems] if args.max_problems else test_ids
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


# --------------------------------------------------------------------------- #
# reporting: tables                                                           #
# --------------------------------------------------------------------------- #


def holistic_tables(df: pd.DataFrame) -> str:
    lines = ["# Holistic held-out evaluation\n", f"Episodes: {len(df)}\n"]
    blocks = [("ALL", df)] + [(d, df[df.direction == d]) for d in sorted(df.direction.unique())]
    for direction, sub in blocks:
        if len(df.direction.unique()) == 1 and direction == "ALL":
            continue  # single direction: the per-direction block already covers it
        m = heldout_metrics(sub.to_dict("records"))
        lines.append(f"\n## {direction}  (n={m.get('n_problems', 0)})\n")
        lines.append("| metric | value |\n|---|---|")
        for k in (
            "reward/relative",
            "win_rate/aocc_vs_prior",
            "tie_rate/aocc_vs_prior",
            "win_rate/translated_vs_lossy",
            "win_rate/translated_vs_cold",
            "win_rate/translated_vs_prior",
            "log10_prec/translated",
            "log10_prec/prior",
            "log10_prec/lossy",
            "log10_prec/cold",
        ):
            if k in m:
                lines.append(f"| {k} | {m[k]:+.4f} |")
        fns = sorted({k.split("/")[1] for k in m if k.startswith("by_fn/")})
        if fns:
            lines.append("\n### Per held-out function\n")
            lines.append("| function | reward/relative | win_rate aocc_vs_prior |\n|---|---|---|")
            for f in fns:
                lines.append(
                    f"| {f} | {m[f'by_fn/{f}/reward/relative']:+.4f} "
                    f"| {m[f'by_fn/{f}/win_rate/aocc_vs_prior']:.3f} |"
                )
    return "\n".join(lines) + "\n"


def ert_table(trajs: list) -> str:
    """FE-to-target (budget fraction) and success rate per hand-off, plus
    translated speedup over prior (prior median / translated median)."""
    lines = ["\n## ERT-style FE-to-target (post-switch, budget fraction)\n"]
    lines.append(
        "Median budget fraction to reach each precision target (lower = "
        "faster), success rate in (), and translated speedup over prior.\n"
    )
    lines.append(
        "| target | translated | prior | lossy | cold | speedup vs prior |\n"
        "|---|---|---|---|---|---|"
    )
    for tau in ERT_TARGETS:
        cell = {}
        for k in HANDOFFS:
            vals = np.array([t["ttt"][k][float(tau)] for t in trajs if k in t["ttt"]], dtype=float)
            succ = np.isfinite(vals).mean() if len(vals) else 0.0
            med = np.nanmedian(vals) if np.isfinite(vals).any() else float("nan")
            cell[k] = (med, succ)
        mt, mp = cell["translated"][0], cell["prior"][0]
        speed = (mp / mt) if (np.isfinite(mt) and np.isfinite(mp) and mt > 0) else float("nan")
        row = " | ".join(
            f"{cell[k][0]:.3f} ({cell[k][1]:.0%})"
            if np.isfinite(cell[k][0])
            else f"- ({cell[k][1]:.0%})"
            for k in HANDOFFS
        )
        lines.append(
            f"| {tau:.0e} | {row} | {speed:.2f}x |"
            if np.isfinite(speed)
            else f"| {tau:.0e} | {row} | - |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# command line                                                                #
# --------------------------------------------------------------------------- #


def parse_args():
    p = make_parser(description=__doc__)
    p.add_argument("algo_a", choices=ALGO_CHOICES)
    p.add_argument("algo_b", choices=ALGO_CHOICES)
    p.add_argument(
        "--model",
        default=None,
        help="translator checkpoint (default: models/<A>_<B>_{ppo,grpo}.pt)",
    )
    add_scenario_args(p, for_eval=True)
    p.add_argument("--fe-multiplier", type=int, default=2000)
    p.add_argument("--n-individuals", type=int, default=None)
    p.add_argument("--n-individuals-a", type=int, default=None)
    p.add_argument("--n-individuals-b", type=int, default=None)
    p.add_argument("--max-problems", type=int, default=0, help="cap problems per direction (0=all)")
    p.add_argument("--eval-reps", type=int, default=1)
    p.add_argument(
        "--switch-cdb",
        type=float,
        default=None,
        help="switch-point warp; default: the checkpoint's stored value",
    )
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", default="analysis/out")
    p.add_argument(
        "--warp-seeds",
        type=int,
        default=2,
        help="monotone value-warps per episode for the latent/decoded invariance test (0 disables)",
    )
    p.add_argument(
        "--train-latent-n",
        type=int,
        default=300,
        help="training problems sampled to build the latent reference "
        "manifold for the OOD-distance analysis (0 disables)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    model = resolve_model_path(args.model, args.algo_a, args.algo_b)
    pair = load_translator(model, device=args.device)
    print(f"loaded {pair.algo_a}<->{pair.algo_b} from {model}")

    ckpt_split = load_checkpoint_split(model)
    test_ids = resolve_test_ids(args, ckpt_split)
    switch_cdb = args.switch_cdb
    if switch_cdb is None:
        switch_cdb = float((ckpt_split or {}).get("switch_cdb") or 1.0)
    print(f"[split] {len(test_ids)} held-out problems; switch_cdb={switch_cdb}")

    directions = [(args.algo_a, args.algo_b)]

    df, trajs = collect(pair, args, test_ids, directions, switch_cdb)
    if df.empty:
        print("no evaluable episodes")
        return

    # Latent reference manifold from a sample of TRAINING problems (the trained
    # direction), for the OOD-distance analysis.
    g_train = np.empty((0, 0))
    if args.train_latent_n and ckpt_split and ckpt_split.get("train_ids"):
        print("building training-latent reference manifold...")
        g_train = collect_train_latents(
            pair,
            args,
            ckpt_split["train_ids"],
            switch_cdb,
            args.algo_a,
            args.algo_b,
            args.train_latent_n,
        )

    report = holistic_tables(df) + ert_table(trajs) + latent_report(df, trajs, g_train)
    np.save(os.path.join(args.out_dir, "g_held.npy"), np.vstack([t["g"] for t in trajs]))
    if g_train.size:
        np.save(os.path.join(args.out_dir, "g_train.npy"), g_train)
    df.to_csv(os.path.join(args.out_dir, "rows.csv"), index=False)
    with open(os.path.join(args.out_dir, "summary.md"), "w") as fh:
        fh.write(report)
    print("\n" + report)

    fig_dynamics(df, trajs, args.out_dir)
    fig_geometry(df, trajs, args.out_dir)
    fig_latent(df, trajs, g_train, args.out_dir)


if __name__ == "__main__":
    main()
