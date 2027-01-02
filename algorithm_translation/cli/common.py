"""CLI argument groups shared by the trainer and the evaluators, env/logger
construction and the trainer's checkpoint evaluation.

The episode flags (``add_episode_args``) describe an ``EpisodeConfig``. The trainer
takes their defaults from ``EpisodeConfig``; an evaluator leaves them unset, so each
one falls back to the value the checkpoint was trained with (``episode_config``).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import time
from collections import defaultdict

import torch
from tqdm import tqdm

from algorithm_translation.cli import ALGO_CHOICES
from algorithm_translation.cli.scenario import problem_sets
from algorithm_translation.evaluation.heldout import evaluate_heldout
from algorithm_translation.models.prior import COV_RESIDUALS
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.rl.episode import EpisodeConfig
from algorithm_translation.seeding import Stream, derive_seed
from algorithm_translation.state.schema import has_covariance
from algorithm_translation.suite import IOHSuite, problem_dim
from algorithm_translation.suite.mixtures import is_mixture
from algorithm_translation.tracking import MetricsLogger

_EPISODE = EpisodeConfig()


def add_algo_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("algo_a", choices=ALGO_CHOICES)
    p.add_argument("algo_b", choices=ALGO_CHOICES)


def add_episode_args(p: argparse.ArgumentParser, *, for_eval: bool = False) -> None:
    """The ``EpisodeConfig`` flags. ``for_eval``: every default is "as trained", and
    the training-only reward options (mode, seeds) are left out."""

    def default(name):
        return None if for_eval else getattr(_EPISODE, name)

    trained = " Default: as trained." if for_eval else ""
    p.add_argument(
        "--fe-multiplier",
        type=int,
        default=default("fe_multiplier"),
        help=f"budget in FEs per dimension.{trained}",
    )
    p.add_argument(
        "--n-individuals",
        type=int,
        default=None,
        help="population size of both algorithms; omit for each one's own default"
        + (" (eval: as trained)" if for_eval else ""),
    )
    p.add_argument("--n-individuals-a", type=int, default=None, help="override it for algo_a")
    p.add_argument("--n-individuals-b", type=int, default=None, help="override it for algo_b")
    p.add_argument(
        "--switch-cdb",
        type=float,
        default=default("switch_cdb"),
        help=f"warp of the log-uniform switch point: 1 plain, >1 earlier, <1 later.{trained}",
    )
    p.add_argument(
        "--endpoint-reward",
        dest="reward_measure",
        action="store_const",
        const="endpoint",
        default=default("reward_measure"),
        help="score a segment by its final best-so-far improvement instead of its AOCC "
        f"(area over the convergence curve; docs/training.md).{trained}",
    )
    p.add_argument(
        "--aocc-decades",
        type=float,
        default=default("aocc_decades"),
        help="decades below the gap at the switch that earn full AOCC credit."
        f"{trained}",
    )
    if for_eval:
        return
    p.add_argument(
        "--reward-seeds",
        type=int,
        default=_EPISODE.reward_seeds,
        help="post-switch seeds each reward is averaged over (paired with the baselines); "
        "also the default --eval-reps",
    )
    p.add_argument(
        "--reward-mode",
        default=",".join(_EPISODE.reward_mode),
        help="baseline(s) the translated run is scored against: relative (the computed "
        "warm start), noswitch (the source continuing), coldtarget (the target alone), "
        "absolute (none); a comma-separated list sums them, 'mixed' = noswitch,relative. "
        "See rl/scoring.py",
    )


def add_heldout_args(p: argparse.ArgumentParser) -> None:
    """Which held-out episodes a standalone evaluator runs, and over how many processes."""
    p.add_argument(
        "--max-mixtures",
        type=int,
        default=None,
        help="keep every BBOB problem but only this many MA-BBOB mixtures (a random sample "
        "fixed by --seed); default: all of them",
    )
    p.add_argument(
        "--max-problems",
        type=int,
        default=0,
        help="score only a random subset of this many held-out problems, BBOB or mixtures "
        "(fixed by --seed); default 0 = no limit",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=123,
        help="fixes the problems, switch points and seeds (the trainer's --eval-seed)",
    )
    p.add_argument(
        "--n-workers",
        type=int,
        default=1,
        help="processes running the episodes; the result does not depend on it",
    )


def episode_config(args, base: EpisodeConfig | None = None) -> EpisodeConfig:
    """The ``EpisodeConfig`` the episode flags describe: ``base`` (the checkpoint's)
    with every flag that was given applied on top."""
    values = {}
    for f in dataclasses.fields(EpisodeConfig):
        value = getattr(args, f.name, None)
        if value is not None:
            values[f.name] = value
    n_a = args.n_individuals_a if args.n_individuals_a is not None else args.n_individuals
    n_b = args.n_individuals_b if args.n_individuals_b is not None else args.n_individuals
    if n_a is not None:
        values["n_source"] = n_a
    if n_b is not None:
        values["n_target"] = n_b
    if base is None:
        return EpisodeConfig(**values)
    return dataclasses.replace(base, **values)


def check_episode_args(p: argparse.ArgumentParser, args) -> EpisodeConfig:
    """The training ``EpisodeConfig``, or a parser error explaining what is wrong."""
    try:
        return episode_config(args)
    except ValueError as exc:
        p.error(str(exc))


def add_logging_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--wandb", action="store_true", help="log metrics to Weights & Biases")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-run-name", default=None)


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


def add_checkpoint_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--save-every",
        type=int,
        default=1,
        help="autosave and evaluate on the held-out split every N updates; 0 disables",
    )
    p.add_argument(
        "--eval-max-problems", type=int, default=20, help="held-out problems scored per save"
    )
    p.add_argument(
        "--eval-train-problems",
        type=int,
        default=0,
        help="also score each save on this many training problems (eval_train/*), to "
        "separate a generalization gap from a reward/metric gap; 0 disables",
    )
    p.add_argument(
        "--eval-seed",
        type=int,
        default=123,
        help="fixes the evaluated problems, switch points and seeds (same as eval's --seed)",
    )
    p.add_argument(
        "--eval-reps",
        type=int,
        default=None,
        help="optimizer seeds each evaluated episode is run with; default: --reward-seeds",
    )


def build_envs(args, train_ids: list[str], config: EpisodeConfig) -> list[TranslationEnv]:
    """One env per dimension, each walking only the *training* problems."""
    suite = IOHSuite()
    by_dim: dict[int, list[str]] = defaultdict(list)
    for pid in train_ids:
        by_dim[problem_dim(pid)].append(pid)
    return [
        TranslationEnv(
            args.algo_a,
            args.algo_b,
            by_dim[dim],
            suite,
            config,
            seed=derive_seed(args.seed, dim, Stream.ENV),
        )
        for dim in args.dims
        if by_dim[dim]
    ]


def metrics_path(out: str) -> str:
    """Where a run with checkpoint ``out`` writes its per-update metrics."""
    return os.path.splitext(out)[0] + ".metrics.jsonl"


def run_config(args) -> dict:
    """The parsed flags as plain values, the episode configuration as a dict."""
    config = {k: v for k, v in vars(args).items() if k != "episode"}
    if getattr(args, "episode", None) is not None:
        config["episode"] = args.episode.to_dict()
    return config


def build_logger(args, out: str) -> MetricsLogger:
    """Logger writing every metric to ``metrics_path(out)`` (the history ``uv run
    analyze`` reads) and, with ``--wandb``, to W&B."""
    return MetricsLogger(
        metrics_path(out),
        wandb=args.wandb,
        project=args.wandb_project,
        run_name=args.wandb_run_name or f"grpo_{args.algo_a}_{args.algo_b}",
        group=f"{args.algo_a}_{args.algo_b}",
        config=run_config(args),
        x_axis="update",
    )


def build_split(args) -> tuple[list[str], list[str]]:
    """The training and the held-out problems (``problem_sets``); reports both."""
    train_ids, test_ids = problem_sets(args)

    def count(ids) -> str:
        return f"{len(ids)} ({sum(is_mixture(i) for i in ids)} mixtures)"

    print(
        f"functions held out: fold {args.fold} of {args.n_folds}"
        f" | problems: {count(train_ids)} train / {count(test_ids)} held-out"
    )
    return train_ids, test_ids


class Checkpointer:
    """Every ``--save-every`` updates, evaluates the live ``translator`` on the held-out
    split (and on training problems, with ``--eval-train-problems``) and saves
    ``make_ckpt()`` with those scores. Logs ``eval/*`` metrics (per-function
    ``by_fn/*`` ones only to the local metrics file and the checkpoint). Pass the
    instance as the training loop's ``on_update`` hook."""

    SUMMARY = (
        "reward/relative",
        "win_rate/aocc_vs_prior",
        "log10_prec/translated",
        "action/nonzero_frac",
    )

    def __init__(
        self,
        args,
        out: str,
        make_ckpt,
        translator,
        train_ids,
        test_ids,
        logger,
        config: EpisodeConfig,
    ):
        self.args = args
        self.every = args.save_every
        self.stem, self.ext = os.path.splitext(out)
        self.make_ckpt = make_ckpt
        self.translator = translator
        self.test_ids = test_ids
        self.train_ids = train_ids
        self.eval_reps = config.reward_seeds if args.eval_reps is None else args.eval_reps
        self.logger = logger
        self.config = config

    def __call__(self, u: int, executor=None) -> None:
        """Save and evaluate after update ``u``, on the processes of ``executor`` (the
        rollout workers, idle meanwhile) when given."""
        done = u + 1  # updates completed so far
        if not self.every or done % self.every:
            return
        t0 = time.time()
        metrics = {
            f"eval/{k}": v
            for k, v in self._evaluate(self.test_ids, self.args.eval_max_problems, executor).items()
        }
        if self.args.eval_train_problems:
            held_in = self._evaluate(self.train_ids, self.args.eval_train_problems, executor)
            metrics.update({f"eval_train/{k}": v for k, v in held_in.items()})

        path = f"{self.stem}_upd{done:05d}{self.ext or '.pt'}"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # The scores are stored alongside the weights they belong to.
        torch.save({**self.make_ckpt(), "eval": {"update": done, **metrics}}, path)

        # Per-function breakdowns stay out of W&B (dozens of noisy charts).
        wb = {k: v for k, v in metrics.items() if "/by_fn/" not in k}
        local = {k: v for k, v in metrics.items() if "/by_fn/" in k}
        self.logger.log({**wb, "eval/seconds": time.time() - t0}, step=u, file_only=local)
        head = ", ".join(
            f"{k.removeprefix('eval/')}={v:.3g}"
            for k, v in wb.items()
            if any(k.endswith(t) for t in self.SUMMARY)
        )
        tqdm.write(f"[checkpoint] update {done}: saved {path} | {head}")

    def _evaluate(self, ids, max_problems: int, executor) -> dict:
        metrics, _ = evaluate_heldout(
            self.translator,
            ids,
            self.config,
            seed=self.args.eval_seed,
            max_problems=max_problems,
            seed_reps=self.eval_reps,
            executor=executor,
        )
        return metrics
