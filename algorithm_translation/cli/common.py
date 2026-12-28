"""The trainer's CLI argument groups, env/logger construction and checkpoint
evaluation."""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict

import torch
from tqdm import tqdm

from algorithm_translation.cli import ALGO_CHOICES, add_population_args, population_sizes
from algorithm_translation.cli.scenario import (
    add_scenario_args,
    problem_sets,
)
from algorithm_translation.evaluation.heldout import evaluate_heldout
from algorithm_translation.models.prior import COV_RESIDUALS, PRIORS, has_prior
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.rl.scoring import normalize_reward_modes
from algorithm_translation.seeding import Stream, derive_seed
from algorithm_translation.state.schema import has_covariance
from algorithm_translation.suite import IOHSuite, problem_dim
from algorithm_translation.suite.mixtures import is_mixture
from algorithm_translation.tracking import WandbLogger


def add_algo_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("algo_a", choices=ALGO_CHOICES)
    p.add_argument("algo_b", choices=ALGO_CHOICES)


def add_env_args(p: argparse.ArgumentParser) -> None:
    add_scenario_args(p)
    p.add_argument("--fe-multiplier", type=int, default=1000)
    add_population_args(p)
    p.add_argument(
        "--switch-cdb",
        type=float,
        default=1.0,
        help="base of the switch-point log-FE warp: 1.0 (default) = plain "
        "log-uniform; >1 moves the switch earlier; 0<cdb<1 later.",
    )
    p.add_argument(
        "--endpoint-reward",
        dest="reward_measure",
        action="store_const",
        const="endpoint",
        default="aocc",
        help="score each segment by the best-so-far improvement at its boundary "
        "only. Default is 'aocc' (Area Over the Convergence Curve), which rewards "
        "converging faster/lower over the whole segment — so the hand-off's "
        "transient value survives a long single segment instead of being washed out "
        "by the target's adaptation.",
    )
    p.add_argument(
        "--aocc-decades",
        type=float,
        default=4.0,
        help="AOCC log-precision span: how many decades of the gap-at-switch map "
        "onto [0, 1] (floor g_lo = g_hi * 10**-decades). Only used by the "
        "default 'aocc' measure.",
    )
    p.add_argument(
        "--reward-seeds",
        type=int,
        default=1,
        help="average the per-step reward over this many optimizer seeds "
        "(paired per seed for common random numbers). 1 (default) = a single "
        "sample. The single-segment reward is a high-variance "
        "difference of stochastic runs, so K>1 cuts reward noise ~1/K — "
        "denoising the policy gradient — at ~Kx the counterfactual optimizer cost "
        "(offset by --n-workers). Checkpoint evals on the held-out split "
        "are likewise repeated over K optimizer seeds and averaged, unless "
        "--eval-reps overrides it.",
    )
    p.add_argument(
        "--reward-mode",
        default="noswitch",
        help="every mode is score(translated) - score(baseline), each run's "
        "segment scored by AOCC (or --endpoint-reward). "
        "'noswitch' (default) baseline = the source optimizer continuing "
        "(signed switch-worthiness: + if the switch beats staying, - if worse); "
        "'absolute' baseline = 0 (the translated run's own score); "
        "'relative' baseline = the "
        "hand-off available without a network (translation quality): the "
        "computed warm start for a target that has one, the population only otherwise; "
        "'coldtarget' baseline = "
        "the target (second) optimizer run cold from the start (beat running "
        "the second algorithm alone). Pass a comma-separated list "
        "(e.g. 'noswitch,relative,coldtarget') to sum several modes' rewards; "
        "'mixed' is the alias for 'noswitch,relative'. Each non-absolute mode "
        "runs one extra counterfactual optimizer per step (~2x cost each).",
    )
    p.add_argument(
        "--loss-penalty",
        type=float,
        default=1.0,
        help="asymmetric reward: multiply a negative reward (worse than the "
        "--reward-mode baseline, averaged over --reward-seeds) by this, e.g. 2 makes a "
        "loss count twice. 1 (default) = symmetric. Training only: evaluations and "
        "the logged reward/<mode> stay unpenalized",
    )


def check_reward_args(p: argparse.ArgumentParser, args) -> None:
    if not args.loss_penalty >= 1:
        p.error("--loss-penalty must be >= 1")
    if args.loss_penalty != 1 and "absolute" in normalize_reward_modes(args.reward_mode):
        p.error("--loss-penalty needs a baseline to lose to, not --reward-mode absolute")


def add_logging_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--wandb", action="store_true", help="log metrics to Weights & Biases")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-run-name", default=None)


def add_runtime_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--device",
        default="auto",
        help="'auto' uses CUDA when available else CPU; or pass cuda / cuda:0 / cpu",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None)


def add_covariance_args(p: argparse.ArgumentParser) -> None:
    """The covariance part of the action, for targets with a full search covariance."""
    p.add_argument("--cov-rank", type=int, default=4)
    p.add_argument(
        "--cov-residual",
        choices=COV_RESIDUALS,
        default="widen",
        help="how the action changes a search covariance: 'widen' only adds variance; "
        "'reshape' can also narrow directions (needs --cov-rank >= 2 for that); 'spectral' "
        "changes the variance along the prior's principal axes and along the coordinates "
        "(2 numbers per dimension; the value of --cov-rank is not used)",
    )
    p.add_argument(
        "--cov-only",
        action="store_true",
        help="translate only the covariance; the mean, paths and scales stay at the "
        "computed prior (the opposite ablation is --cov-rank 0)",
    )


def check_covariance_args(p: argparse.ArgumentParser, args) -> None:
    """Reject covariance options that the target would silently ignore."""
    if not (args.cov_only or args.cov_residual != "widen"):
        return
    if not has_covariance(args.algo_b):
        p.error(f"--cov-only / --cov-residual need a target with a covariance, not {args.algo_b}")
    if args.cov_rank < 1:
        p.error("--cov-only / --cov-residual need --cov-rank >= 1")


def add_zero_mean_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--zero-mean-init",
        action="store_true",
        help="start the policy's mean action at exactly 0 (the computed prior, for "
        "targets that have one: " + ", ".join(sorted(PRIORS)) + "); by default "
        "it starts near 0 (output layers scaled by 0.01)",
    )


def warn_zero_mean_without_prior(args) -> None:
    """A zero action is a sensible start only for targets with a computed prior."""
    if args.zero_mean_init and not has_prior(args.algo_b):
        print(
            f"[zero-mean-init] {args.algo_b} has no computed prior: its zero action is the "
            "raw decoder's zero (e.g. PSO: personal bests at the population centre)"
        )


def add_checkpoint_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--save-every",
        type=int,
        default=1,
        help="autosave the weights every N updates and evaluate that "
        "checkpoint on the held-out test split; 0 disables",
    )
    p.add_argument(
        "--eval-max-problems",
        type=int,
        default=20,
        help="held-out problems scored at each autosave",
    )
    p.add_argument(
        "--eval-train-problems",
        type=int,
        default=0,
        help="also score each autosave on this many *training* problems, logged as "
        "eval_train/*: the same metrics as the held-out eval, so the two separate a "
        "generalization gap from a gap between the training reward and these metrics. 0 disables",
    )
    p.add_argument(
        "--eval-seed",
        type=int,
        default=123,
        help="fixes the held-out subset, switch points and optimizer seeds, so "
        "every autosave is scored on the same episodes",
    )
    p.add_argument(
        "--eval-reps",
        type=int,
        default=None,
        help="optimizer seeds each held-out episode is re-run with at every "
        "autosave (same problem and switch point; results averaged). "
        "Default: follow --reward-seeds",
    )


def build_envs(args, train_ids: list[str]) -> list[TranslationEnv]:
    """One env per dimension, each walking only the *training* problems."""
    suite = IOHSuite()
    by_dim: dict[int, list[str]] = defaultdict(list)
    for pid in train_ids:
        by_dim[problem_dim(pid)].append(pid)
    n_source, n_target = population_sizes(args)
    envs = []
    for dim in args.dims:
        ids = by_dim[dim]
        if not ids:
            continue
        envs.append(
            TranslationEnv(
                args.algo_a,
                args.algo_b,
                ids,
                suite,
                fe_multiplier=args.fe_multiplier,
                n_source=n_source,
                n_target=n_target,
                reward_mode=args.reward_mode,
                switch_cdb=args.switch_cdb,
                reward_seeds=args.reward_seeds,
                reward_measure=args.reward_measure,
                aocc_decades=args.aocc_decades,
                loss_penalty=args.loss_penalty,
                seed=derive_seed(args.seed, dim, Stream.ENV),
            )
        )
    return envs


def metrics_path(out: str) -> str:
    """Where a run with checkpoint ``out`` writes its per-update metrics."""
    return os.path.splitext(out)[0] + ".metrics.jsonl"


def build_logger(args, out: str) -> WandbLogger:
    """W&B logger (with ``--wandb``) that also writes every logged metric to
    ``metrics_path(out)``, the local history ``uv run analyze`` reads."""
    return WandbLogger(
        metrics_path=metrics_path(out),
        enabled=args.wandb,
        project=args.wandb_project,
        run_name=args.wandb_run_name or f"grpo_{args.algo_a}_{args.algo_b}",
        group=f"{args.algo_a}_{args.algo_b}",
        config=vars(args),
        x_axis="update",
    )


def build_split(args) -> tuple[list[str], list[str]]:
    """The training and the held-out problems (``problem_sets``); reports both."""
    train_ids, test_ids = problem_sets(args)

    def count(ids) -> str:
        return f"{len(ids)} ({sum(is_mixture(i) for i in ids)} mixtures)"

    print(
        f"scenario={args.scenario}"
        + (f" ({args.split})" if args.scenario == "lopo" else "")
        + (f" fold {args.fold}/{args.n_folds}" if args.split == "cv" else "")
        + f" | problems: {count(train_ids)} train / {count(test_ids)} held-out"
    )
    return train_ids, test_ids


class Checkpointer:
    """Saves the weights every ``--save-every`` updates and evaluates that
    checkpoint on the held-out split, logging ``eval/*`` metrics to W&B
    (per-function ``by_fn/*`` ones only to the local metrics JSONL and the
    checkpoint).

    ``make_ckpt()`` returns the checkpoint dict to save; ``translator`` is the live
    Translator being trained. Pass the instance as the training loop's ``on_update``
    hook.
    """

    def __init__(self, args, out: str, make_ckpt, translator, train_ids, test_ids, logger):
        self.args = args
        self.every = args.save_every
        self.stem, self.ext = os.path.splitext(out)
        self.make_ckpt = make_ckpt
        self.translator = translator
        self.test_ids = test_ids
        self.train_ids = train_ids
        self.eval_reps = args.reward_seeds if args.eval_reps is None else args.eval_reps
        self.logger = logger

    def __call__(self, u: int) -> None:
        done = u + 1  # updates completed so far
        if not self.every or done % self.every:
            return
        path = f"{self.stem}_upd{done:05d}{self.ext or '.pt'}"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        ckpt = self.make_ckpt()
        torch.save(ckpt, path)

        t0 = time.time()
        held_out = self._evaluate(self.test_ids, self.args.eval_max_problems)
        metrics = {f"eval/{k}": v for k, v in held_out.items()}
        if self.args.eval_train_problems:
            held_in = self._evaluate(self.train_ids, self.args.eval_train_problems)
            metrics.update({f"eval_train/{k}": v for k, v in held_in.items()})
        # Store the scores alongside the weights they belong to.
        ckpt["eval"] = {"update": done, **metrics}
        torch.save(ckpt, path)

        # Per-function breakdowns stay out of W&B (dozens of noisy charts);
        # they are kept in the local metrics JSONL and in the checkpoint.
        wb = {k: v for k, v in metrics.items() if "/by_fn/" not in k}
        local = {k: v for k, v in metrics.items() if "/by_fn/" in k}
        self.logger.log({**wb, "eval/seconds": time.time() - t0}, step=u, file_only=local)
        summary = (
            "reward/relative",
            "win_rate/aocc_vs_prior",
            "log10_prec/translated",
            "action/nonzero_frac",
        )
        head = ", ".join(
            f"{k.removeprefix('eval/')}={v:.3g}"
            for k, v in metrics.items()
            if "by_fn/" not in k and any(k.endswith(t) for t in summary)
        )
        tqdm.write(f"[checkpoint] update {done}: saved {path} | {head}")

    def _evaluate(self, ids, max_problems: int) -> dict:
        n_source, n_target = population_sizes(self.args)
        metrics, _ = evaluate_heldout(
            self.translator,
            ids,
            seed=self.args.eval_seed,
            max_problems=max_problems,
            seed_reps=self.eval_reps,
            fe_multiplier=self.args.fe_multiplier,
            n_source=n_source,
            n_target=n_target,
            switch_cdb=self.args.switch_cdb,
            reward_measure=self.args.reward_measure,
            aocc_decades=self.args.aocc_decades,
        )
        return metrics
