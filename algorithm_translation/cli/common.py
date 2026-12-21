"""Shared CLI argument groups and env/logger construction for train_ppo.py and
train_grpo.py — the two trainers train the same ``TranslationEnv`` (see
``algorithm_translation/rl/env.py``), so problem-set/episode configuration, W&B logging, and
device/seed/output plumbing are identical between them; only the network and
algorithm hyperparameters differ (kept in each script)."""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict

import torch
from tqdm import tqdm

from algorithm_translation.cli import ALGO_CHOICES, population_sizes
from algorithm_translation.cli.scenario import add_scenario_args, split_from_args
from algorithm_translation.evaluation.heldout import evaluate_heldout
from algorithm_translation.models.prior import COV_RESIDUALS, PRIORS
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.seeding import Stream, derive_seed
from algorithm_translation.state.schema import has_covariance
from algorithm_translation.suite import IOHSuite, problem_dim
from algorithm_translation.suite.mixtures import is_mixture
from algorithm_translation.suite.rubber_ruler import is_rubber
from algorithm_translation.tracking import WandbLogger


def add_algo_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("algo_a", choices=ALGO_CHOICES)
    p.add_argument("algo_b", choices=ALGO_CHOICES)


def add_env_args(p: argparse.ArgumentParser) -> None:
    add_scenario_args(p)
    p.add_argument("--fe-multiplier", type=int, default=2000)
    p.add_argument(
        "--n-individuals",
        type=int,
        default=None,
        help="shared population size for both algos; omit (with -a/-b also "
        "unset) to let each algorithm use its own built-in default",
    )
    p.add_argument(
        "--n-individuals-a",
        type=int,
        default=None,
        help="override --n-individuals for algo_a only",
    )
    p.add_argument(
        "--n-individuals-b",
        type=int,
        default=None,
        help="override --n-individuals for algo_b only",
    )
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
        "only. Default is 'aocc' (Area Over the "
        "Convergence Curve), which rewards converging faster/lower over the "
        "whole segment — so the hand-off's transient value survives a long "
        "single segment instead of being washed out by the target's adaptation.",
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
        "denoising both the critic target and the policy gradient — at ~Kx the "
        "counterfactual optimizer cost (offset by --n-workers). Seed 0 is the "
        "run that advances the episode. Checkpoint evals on the held-out split "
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
        "computed warm start into CMA-ES or BOBYQA, the lossy default otherwise; "
        "'coldtarget' baseline = "
        "the target (second) optimizer run cold from the start (beat running "
        "the second algorithm alone). Pass a comma-separated list "
        "(e.g. 'noswitch,relative,coldtarget') to sum several modes' rewards; "
        "'mixed' is the alias for 'noswitch,relative'. Each non-absolute mode "
        "runs one extra counterfactual optimizer per step (~2x cost each).",
    )


def add_logging_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--wandb", action="store_true", help="log metrics to Weights & Biases")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-run-name", default=None)


def add_runtime_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--device",
        default="auto",
        help="'auto' uses CUDA when available else CPU; or pass cuda / cuda:0 / cpu / mps",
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
        help="how the factor changes a search covariance: 'widen' only adds variance; "
        "'reshape' can also narrow directions (needs --cov-rank >= 2 for that)",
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
    if not args.zero_mean_init:
        return
    for algo in sorted({args.algo_a, args.algo_b} - set(PRIORS)):
        print(
            f"[zero-mean-init] {algo} has no computed prior: its zero action is the "
            "raw decoder's zero (e.g. PSO: personal bests at the population centre)"
        )


def add_checkpoint_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--save-every",
        type=int,
        default=1,
        help="autosave the weights every N updates (epochs) and evaluate that "
        "checkpoint on the held-out test split; 0 disables",
    )
    p.add_argument(
        "--eval-max-problems",
        type=int,
        default=20,
        help="held-out problems scored per direction at each autosave",
    )
    p.add_argument(
        "--eval-train-problems",
        type=int,
        default=0,
        help="also score each autosave on this many *training* BBOB problems "
        "(mixtures excluded), logged as eval_train/*: the same metrics as the "
        "held-out eval, so the two separate a generalization gap from a gap "
        "between the training reward and these metrics. 0 disables",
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
                n_individuals=args.n_individuals,
                n_individuals_a=args.n_individuals_a,
                n_individuals_b=args.n_individuals_b,
                reward_mode=args.reward_mode,
                switch_cdb=args.switch_cdb,
                reward_seeds=getattr(args, "reward_seeds", 1),
                reward_measure=getattr(args, "reward_measure", "aocc"),
                aocc_decades=getattr(args, "aocc_decades", 4.0),
                seed=derive_seed(args.seed, dim, Stream.ENV),
            )
        )
    return envs


def metrics_path(out: str) -> str:
    """Where a run with checkpoint ``out`` writes its per-update metrics."""
    return os.path.splitext(out)[0] + ".metrics.jsonl"


def build_logger(args, trainer: str, out: str | None = None) -> WandbLogger:
    """W&B logger (with ``--wandb``) that also writes every logged metric to
    ``metrics_path(out)``, the local history ``uv run analyze`` reads."""
    return WandbLogger(
        metrics_path=metrics_path(out) if out else None,
        enabled=args.wandb,
        project=args.wandb_project,
        run_name=args.wandb_run_name or f"{trainer}_{args.algo_a}_{args.algo_b}",
        group=f"{args.algo_a}_{args.algo_b}",
        config={**vars(args), "trainer": trainer},
        x_axis="update",
    )


def build_split(args) -> tuple[list[str], list[str]]:
    """Resolve the lopo/loio split and report it."""
    train_ids, test_ids = split_from_args(args)
    print(
        f"scenario={args.scenario}"
        + (f" ({args.split})" if args.scenario == "lopo" else "")
        + (f" fold {args.fold}/{args.n_folds}" if getattr(args, "split", None) == "cv" else "")
        + f" | {len(train_ids)} train / {len(test_ids)} held-out problems"
        + (f" ({n_mix} train mixtures)" if (n_mix := sum(map(is_mixture, train_ids))) else "")
        + (f" ({n_rr} rubber-ruler copies)" if (n_rr := sum(map(is_rubber, train_ids))) else "")
    )
    return train_ids, test_ids


class Checkpointer:
    """Saves the weights every ``--save-every`` updates and evaluates that
    checkpoint on the held-out split, logging ``eval/*`` metrics to W&B
    (per-function ``by_fn/*`` ones only to the local metrics JSONL and the
    checkpoint).

    ``make_ckpt(train_log)`` returns the checkpoint dict to save (built by the
    trainer; ``train_log`` carries the running normalizers); ``translator`` is
    the live TranslatorPair being trained. Pass the instance as the training
    loop's ``on_update`` hook.
    """

    def __init__(self, args, out: str, make_ckpt, translator, test_ids, logger, train_ids=None):
        self.args = args
        self.every = args.save_every
        self.stem, self.ext = os.path.splitext(out)
        self.make_ckpt = make_ckpt
        self.translator = translator
        self.test_ids = test_ids
        # Held-in problems: the pure BBOB training problems (no training-only
        # augmentations -- mixtures or rubber-ruler copies).
        self.train_ids = [i for i in (train_ids or ()) if not is_mixture(i) and not is_rubber(i)]
        self.n_train_eval = int(getattr(args, "eval_train_problems", 0) or 0)
        # Held-out eval repeats: --eval-reps if given, else as many optimizer
        # seeds as the training reward averages over (--reward-seeds).
        eval_reps = getattr(args, "eval_reps", None)
        if eval_reps is None:
            eval_reps = getattr(args, "reward_seeds", 1)
        if eval_reps < 1:
            raise SystemExit("--eval-reps must be >= 1")
        self.eval_reps = int(eval_reps)
        self.logger = logger
        self._n = population_sizes(args)
        # Training is deterministic start (algo_a -> algo_b), so eval scores
        # only that direction.
        self.directions = [(args.algo_a, args.algo_b)]

    def __call__(self, u: int, train_log) -> None:
        done = u + 1  # updates completed so far
        if not self.every or done % self.every:
            return
        path = f"{self.stem}_upd{done:05d}{self.ext or '.pt'}"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        ckpt = self.make_ckpt(train_log)
        torch.save(ckpt, path)

        t0 = time.time()
        metrics = {f"eval/{k}": v for k, v in self._evaluate(self.test_ids, None).items()}
        if self.n_train_eval and self.train_ids:
            held_in = self._evaluate(self.train_ids, self.n_train_eval)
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
            "win_rate/translated_vs_lossy",
            "log10_prec/translated",
            "action/nonzero_frac",
        )
        head = ", ".join(
            f"{k.removeprefix('eval/')}={v:.3g}"
            for k, v in metrics.items()
            if "by_fn/" not in k and any(k.endswith(t) for t in summary)
        )
        tqdm.write(f"[checkpoint] update {done}: saved {path} | {head}")

    def _evaluate(self, ids, max_problems) -> dict:
        metrics, _ = evaluate_heldout(
            self.translator,
            ids,
            self.directions,
            fe_multiplier=self.args.fe_multiplier,
            n_for=self._n.get,
            seed=self.args.eval_seed,
            max_problems=max_problems or self.args.eval_max_problems,
            suite=IOHSuite(),
            reward_measure=getattr(self.args, "reward_measure", "aocc"),
            aocc_decades=getattr(self.args, "aocc_decades", 4.0),
            seed_reps=self.eval_reps,
            switch_cdb=self.args.switch_cdb,
        )
        return metrics
