"""PPO configuration and the data structures the loop carries around."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from algorithm_translation.rl.normalize import RunningMeanStd
from algorithm_translation.rl.policy import Step


@dataclass
class PPOConfig:
    updates: int = 50
    rollout_steps: int = 1024
    ppo_epochs: int = 4
    minibatch_size: int = 64
    clip: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.25
    # Value-function clip window, separate from the policy ratio `clip`. None
    # (the default) disables value clipping, so the critic can track returns
    # that span many units; a float bounds each value update to that window
    # around the update-start prediction (a small window, e.g. 0.2, throttles
    # the critic hard, worst under --no-norm-reward).
    vf_clip: float | None = None
    lr: float = 3e-4
    # log_std (see ActorCritic.log_std) is a handful of per-segment base
    # scalars: at the shared network lr they can only drift by ~lr per
    # opt.step(), which is too slow to track a moving optimum over the handful
    # of steps in one update. Give them their own Adam param group at
    # lr * std_lr_mult instead.
    std_lr_mult: float = 20.0
    max_grad_norm: float = 1.0
    norm_reward: bool = True
    norm_obs: bool = True
    device: str = "cpu"
    seed: int = 42
    log_every: int = 1
    # Rollout collection is the wall-clock bottleneck (the counterfactual
    # optimizer runs in env.step dominate). With n_workers > 1 the rollout is
    # split across that many worker processes, each rebuilding its own envs and
    # running whole episodes with a frozen snapshot of the current policy +
    # normalizers; the main process merges the results and runs the PPO update.
    # 1 keeps the exact single-process path. CPU rollout is assumed.
    n_workers: int = 1


@dataclass
class Transition:
    step: Step
    reward: float
    context: np.ndarray
    adv: float = 0.0
    ret: float = 0.0


@dataclass
class PPOLog:
    history: list[dict] = field(default_factory=list)
    ret_rms: RunningMeanStd | None = None
    obs_rms: RunningMeanStd | None = None
