"""Train the state translator with GRPO (Group Relative Policy Optimization).

    uv run train SPSO CMAES [options]

Each episode has a single switch, so instead of a learned critic baseline every
switch state gets a *group* of ``--group-size`` sampled translations, scored from
that same state under the same post-switch seeds; each candidate's advantage is
its reward minus the group mean (as in Dr. GRPO, not divided by the group std). The
policy update is PPO's clipped surrogate, without a critic.

Saves a checkpoint for `uv run eval` (`models/<A>_<B>_grpo.pt`).
"""

from __future__ import annotations

import argparse
import dataclasses
import os

import torch

from algorithm_translation.checkpoint import default_model_path, make_checkpoint, resolve_device
from algorithm_translation.cli import make_parser
from algorithm_translation.cli.common import (
    Checkpointer,
    add_algo_args,
    add_checkpoint_args,
    add_covariance_args,
    add_episode_args,
    add_logging_args,
    build_envs,
    build_logger,
    build_split,
    check_covariance_args,
    check_episode_args,
)
from algorithm_translation.cli.scenario import add_scenario_args, split_record
from algorithm_translation.rl.grpo import GRPOConfig, train_grpo
from algorithm_translation.rl.policy import LOG_STD_INIT, TranslationPolicy

_GRPO = GRPOConfig()

# GRPOConfig fields with a flag of the same name: (help, type). Defaults come from
# GRPOConfig, so the two cannot drift apart.
_GRPO_FLAGS = {
    "updates": ("policy updates", int),
    "groups_per_update": ("switch states (episodes) sampled per update", int),
    "group_size": ("candidate translations sampled and scored per switch state", int),
    "epochs": ("passes over each update's groups", int),
    "minibatch_size": ("candidate translations per gradient step, in whole groups", int),
    "clip": ("PPO clip range of the probability ratio", float),
    "target_kl": ("stop an update's epochs once the approx KL exceeds 1.5x this", float),
    "ent_coef": ("entropy bonus weight; keep >= 0 (negative collapses the std)", float),
    "lr": ("Adam learning rate of the network", float),
    "std_lr_mult": ("the log-std parameters' lr is lr times this", float),
    "lr_final": ("cosine-decay the lr to this by the last update; default: constant", float),
    "lr_decay_start": ("fraction of the updates before --lr-final's decay starts", float),
    "log_std_final": (
        "exploration annealing: a log-std ceiling falling linearly from --log-std-init "
        "to this by the last update; default: no ceiling",
        float,
    ),
    "log_std_decay_start": (
        "fraction of the updates before --log-std-final's ceiling starts to fall",
        float,
    ),
    "n_workers": ("processes collecting groups; the result does not depend on it", int),
}


def parse_args(argv: list[str] | None = None):
    p = make_parser(
        prog="train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_algo_args(p)
    add_scenario_args(p)
    add_episode_args(p)
    # network
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=2)
    add_covariance_args(p)
    p.add_argument(
        "--log-std-init",
        type=float,
        default=LOG_STD_INIT,
        help="initial log-std of every action segment",
    )
    # GRPO
    for name, (help_, type_) in _GRPO_FLAGS.items():
        p.add_argument(
            "--" + name.replace("_", "-"), type=type_, default=getattr(_GRPO, name), help=help_
        )
    p.add_argument(
        "--device",
        default="auto",
        help="'auto' uses CUDA when available else CPU; or pass cuda / cuda:0 / cpu",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None, help="checkpoint path (default: models/<A>_<B>_grpo.pt)")
    add_checkpoint_args(p)
    add_logging_args(p)
    args = p.parse_args(argv)
    check_covariance_args(p, args)
    args.episode = check_episode_args(p, args)
    if args.group_size < 2:
        p.error("--group-size must be >= 2 (advantages are relative to the group)")
    if args.eval_reps is not None and args.eval_reps < 1:
        p.error("--eval-reps must be >= 1")
    if args.log_std_final is not None and not args.log_std_final < args.log_std_init:
        p.error("--log-std-final must be below --log-std-init: the ceiling only falls")
    if args.lr_final is not None and not 0 < args.lr_final <= args.lr:
        p.error("--lr-final must be in (0, --lr]")
    if not 0 <= args.log_std_decay_start < 1:
        p.error("--log-std-decay-start must be in [0, 1)")
    if not 0 <= args.lr_decay_start < 1:
        p.error("--lr-decay-start must be in [0, 1)")
    return args


def grpo_config(args) -> GRPOConfig:
    """The ``GRPOConfig`` of the parsed flags."""
    names = {f.name for f in dataclasses.fields(GRPOConfig)} & vars(args).keys()
    return GRPOConfig(**{n: getattr(args, n) for n in names})


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)  # the policy's initial weights
    args.device = resolve_device(args.device)

    train_ids, test_ids = build_split(args)
    envs = build_envs(args, train_ids, args.episode)
    print(
        f"GRPO training {args.algo_a}->{args.algo_b} | dims={args.dims} "
        f"| {len(envs)} env(s) | group {args.group_size} x {args.groups_per_update} "
        f"| device={args.device}"
    )

    policy = TranslationPolicy(
        args.algo_a,
        args.algo_b,
        hidden=args.hidden,
        n_layers=args.n_layers,
        cov_rank=args.cov_rank,
        cov_residual=args.cov_residual,
        cov_only=args.cov_only,
        log_std_init=args.log_std_init,
    )
    out = args.out or default_model_path(args.algo_a, args.algo_b)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    split = split_record(args, train_ids, test_ids)

    def make_ckpt() -> dict:
        return make_checkpoint(policy, split, args.episode)

    logger = build_logger(args, out)
    try:
        checkpointer = Checkpointer(
            args, out, make_ckpt, policy.translator, train_ids, test_ids, logger, args.episode
        )
        train_grpo(policy, envs, grpo_config(args), log_fn=logger.log, on_update=checkpointer)
    finally:
        logger.finish()
    torch.save(make_ckpt(), out)
    print(f"saved translator to {out}")


if __name__ == "__main__":
    main()
