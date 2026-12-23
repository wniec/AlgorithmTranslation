"""Headroom and reward-reliability probe for a GRPO policy.

Answers two questions about a plateau:

1. **Is there a better action than the policy's mean, at all?** For each of
   ``--states`` training switch states, sample ``--k`` candidates around the
   mean (with the policy's own exploration noise, times ``--std-mult``), pick
   the best under one seed set (A), and re-score it under an independent seed
   set (B). ``headroom`` = B-reward of the A-best minus B-reward of the mean
   action. Re-scoring removes the winner's-curse bias of "best of K", so a
   headroom near 0 means the candidates the policy can reach are no better
   than its mean: a ceiling, not an optimization problem.
2. **Is the group ranking real or seed noise?** The Spearman rank correlation
   between the A and B rewards of the same candidates, per state. Near 1: the
   advantages GRPO learns from are real. Near 0: they are mostly noise.

Rewards use ``--reward-mode`` (default ``relative``: the candidate's AOCC minus
the prior hand-off's, as in training). Without ``--model`` the policy is the
untrained zero-mean one (the prior itself), with ``--log-std-init`` noise.

    python -m algorithm_translation.cli.headroom MADDE CMAES --model m.pt \\
        --dims 10 --fe-multiplier 1000 --switch-cdb 14 --workers 30
"""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from algorithm_translation.cli import ALGO_CHOICES
from algorithm_translation.cli.common import add_covariance_args, check_covariance_args


def _spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _build_policy(args):
    import torch

    from algorithm_translation.rl.policy import ActorCritic

    if args.model is None:
        return ActorCritic(
            args.algo_a, args.algo_b, cov_rank=args.cov_rank,
            cov_residual=args.cov_residual, cov_only=args.cov_only,
            log_std_init=args.log_std_init, zero_mean_init=True,
        ).eval()
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    ac = ActorCritic(
        ckpt["algo_a"], ckpt["algo_b"], hidden=ckpt.get("hidden", 64),
        n_layers=ckpt.get("n_layers", 2), cov_rank=ckpt.get("cov_rank", 4),
        use_history=ckpt.get("use_history", False),
        cov_residual=ckpt.get("cov_residual", "widen"), cov_only=ckpt.get("cov_only", False),
    )
    sd = ckpt.get("actor_critic_state_dict")
    if sd is None:  # translator-only checkpoint: mean only, default noise
        ac.translator.load_state_dict(ckpt["state_dict"])
    else:  # the critic may have a different input size; it is not used here
        actor = {k: v for k, v in sd.items() if not k.startswith("critic")}
        missing, unexpected = ac.load_state_dict(actor, strict=False)
        bad = [k for k in missing if not k.startswith("critic")] + list(unexpected)
        if bad:
            raise SystemExit(f"checkpoint does not match the policy: {bad[:5]}")
    return ac.eval()


def _probe(payload) -> dict | None:
    """Score one switch state's candidates under two independent seed sets."""
    import torch

    from algorithm_translation.rl.env import TranslationEnv
    from algorithm_translation.rl.scoring import SwitchScorer
    from algorithm_translation.suite import IOHSuite

    torch.set_num_threads(1)
    args, pid, state_seed = payload
    ac = _build_policy(args)
    if args.std_mult != 1.0:
        with torch.no_grad():
            for p in ac.log_std.values():
                p.add_(float(np.log(args.std_mult)))
    env = TranslationEnv(
        args.algo_a, args.algo_b, [pid], IOHSuite(),
        fe_multiplier=args.fe_multiplier, n_individuals=None,
        reward_mode=args.reward_mode, switch_cdb=args.switch_cdb,
        random_start=False, reward_seeds=args.seeds, seed=state_seed,
    )
    for _ in range(args.max_tries):
        obs, _ = env.reset()
        if env.source_has_full_state():
            break
    else:
        return None
    torch.manual_seed(state_seed)
    with torch.no_grad():
        mean = ac.act(obs, deterministic=True)
        cands = [mean, *ac.act_group(obs, args.k)]
    scorer_a = env._scorer
    seeds_b = [int(s) + 1_000_003 for s in scorer_a.seeds]
    scorer_b = SwitchScorer(
        scorer_a.switch, scorer_a.modes, seeds_b,
        measure=scorer_a.measure, decades=scorer_a.decades,
    )
    r_a = [scorer_a.score(c.native).reward for c in cands]
    r_b = [scorer_b.score(c.native).reward for c in cands]
    return {"problem_id": pid, "r_a": r_a, "r_b": r_b}


def summarize(rows: list[dict]) -> dict:
    """Index 0 of each row's rewards is the mean action, the rest candidates."""
    mean_r, head, opt, rho, noise, spread = [], [], [], [], [], []
    for r in rows:
        a, b = np.asarray(r["r_a"]), np.asarray(r["r_b"])
        mean_r.append((a[0] + b[0]) / 2)
        best = int(np.argmax(a))
        head.append(b[best] - b[0])  # honest: chosen on A, scored on B
        opt.append(a[best] - a[0])  # optimistic: chosen and scored on A
        rho.append(_spearman(a, b))
        noise.append(np.std(a - b) / np.sqrt(2))  # one seed set's noise
        spread.append(np.std((a + b) / 2))
    return {
        "n_states": len(rows),
        "mean_action_reward": float(np.mean(mean_r)),
        "headroom_rescored": float(np.mean(head)),
        "headroom_rescored_se": float(np.std(head) / np.sqrt(max(len(head), 1))),
        "headroom_optimistic": float(np.mean(opt)),
        "rank_corr": float(np.nanmean(rho)),
        "seed_noise_sd": float(np.mean(noise)),
        "candidate_spread_sd": float(np.mean(spread)),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("algo_a", choices=ALGO_CHOICES)
    p.add_argument("algo_b", choices=ALGO_CHOICES)
    p.add_argument("--model", default=None, help="GRPO/PPO checkpoint (default: the prior)")
    p.add_argument("--dims", type=int, nargs="+", default=[10])
    p.add_argument("--split", choices=["easy", "hard", "random"], default="easy")
    p.add_argument("--test", action="store_true", help="probe held-out problems instead")
    p.add_argument("--fe-multiplier", type=int, default=1000)
    p.add_argument("--switch-cdb", type=float, default=1.0)
    p.add_argument("--reward-mode", default="relative")
    p.add_argument("--states", type=int, default=24)
    p.add_argument("--k", type=int, default=16, help="candidates per state")
    p.add_argument("--seeds", type=int, default=4, help="seeds per seed set (A and B)")
    p.add_argument("--std-mult", type=float, default=1.0, help="scale the exploration std")
    p.add_argument("--log-std-init", type=float, default=-1.5, help="noise without --model")
    add_covariance_args(p)  # used without --model
    p.add_argument("--max-tries", type=int, default=50)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    check_covariance_args(p, args)
    return args


def main(argv=None):
    from algorithm_translation.suite.bbob_splits import scenario_split

    args = parse_args(argv)
    train, test = scenario_split("lopo", args.dims, split=args.split)
    ids = list(test if args.test else train)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(ids)
    payloads = [(args, ids[i % len(ids)], args.seed * 100_000 + i) for i in range(args.states)]
    t0 = time.time()
    if args.workers > 1:
        import multiprocessing as mp

        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
            rows = [r for r in ex.map(_probe, payloads) if r is not None]
    else:
        rows = [r for r in map(_probe, payloads) if r is not None]
    s = summarize(rows)
    print(f"\n{len(rows)} states, {args.k} candidates + mean, 2 x {args.seeds} seeds "
          f"({time.time() - t0:.0f}s)")
    for k, v in s.items():
        print(f"  {k:24s} {v:+.4f}" if isinstance(v, float) else f"  {k:24s} {v}")
    by_fn = defaultdict(list)
    for r in rows:
        by_fn[r["problem_id"].split("_")[1]].append(r)
    print("\n  per function: mean_action_reward / headroom_rescored / rank_corr")
    for f in sorted(by_fn):
        fs = summarize(by_fn[f])
        print(f"    {f}: {fs['mean_action_reward']:+.4f}  {fs['headroom_rescored']:+.4f}  "
              f"{fs['rank_corr']:+.2f}  (n={fs['n_states']})")


if __name__ == "__main__":
    main()
