"""Group collection for GRPO: for each episode, sample a group of candidate
translations of the source state and score each from that same switch.

Every episode is a pure function of its index, the seeds and the policy's weights, so
the collected groups do not depend on how many worker processes share the work or on
which of them runs an episode.
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import torch

from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.rl.grpo.config import Group, GRPOConfig
from algorithm_translation.rl.policy import TranslationPolicy
from algorithm_translation.seeding import Stream, derive_seed


def collect_group(
    policy: TranslationPolicy, envs: list[TranslationEnv], cfg: GRPOConfig, episode: int
) -> Group | None:
    """The group of training episode ``episode``, or None when its source has no full
    state at the switch. Episodes take the envs (one per dimension) in turn."""
    env = envs[episode % len(envs)]
    obs = env.reset(episode // len(envs))
    if obs is None:
        return None
    seed = derive_seed(cfg.seed, episode, Stream.ACTION)
    candidates = policy.act_group(obs, cfg.group_size, seed)
    scored = [env.evaluate_action(native) for native in candidates.natives]
    parts: dict[str, list[float]] = defaultdict(list)
    # Logged apart only when there are several: one mode is the reward itself.
    if len(env.reward_modes) > 1:
        for s in scored:
            for mode, value in s.components.items():
                parts[mode].append(value)
    return Group(
        state=candidates.state,
        actions=candidates.actions,
        log_probs=candidates.log_probs,
        rewards=torch.tensor([s.reward for s in scored], dtype=torch.float64),
        parts=dict(parts),
    )


# Per-process worker state: "policy", "envs", "cfg" and the update its weights are from.
_WORKER: dict = {}


def _init_worker(policy: bytes, envs: bytes, cfg: GRPOConfig) -> None:
    torch.set_num_threads(1)  # one process per core already
    _WORKER.update(
        policy=pickle.loads(policy),
        envs=pickle.loads(envs),
        cfg=cfg,
        version=None,
    )


def _worker_collect(task: tuple[int, bytes, int]) -> bytes:
    version, weights, episode = task
    if _WORKER["version"] != version:
        _WORKER["policy"].load_state_dict(pickle.loads(weights))
        _WORKER["version"] = version
    group = collect_group(_WORKER["policy"], _WORKER["envs"], _WORKER["cfg"], episode)
    return _pickle(group)


def _pickle(obj) -> bytes:
    """Plain pickle copies tensor data inline. Handing tensors to the pool directly
    would share each through an open file descriptor and run out of them."""
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


class GroupCollector:
    """Collects the groups of successive updates, over ``cfg.n_workers`` processes when
    there is more than one. Use as a context manager."""

    def __init__(self, policy: TranslationPolicy, envs: list[TranslationEnv], cfg: GRPOConfig):
        self.policy = policy
        # Groups are collected on the CPU, wherever the policy is trained: the last
        # digits of its actions depend on the device.
        self._cpu_policy = copy.deepcopy(policy).cpu()
        self.envs = envs
        self.cfg = cfg
        self._episode = 0  # the next one to run
        self._version = 0  # how many times the weights were sent to the workers
        self._pool: ProcessPoolExecutor | None = None
        if cfg.n_workers > 1:
            self._pool = ProcessPoolExecutor(
                max_workers=cfg.n_workers,
                mp_context=mp.get_context("spawn"),  # live ioh problems are not fork-safe
                initializer=_init_worker,
                initargs=(_pickle(self._cpu_policy), _pickle(envs), cfg),
            )

    @property
    def executor(self) -> ProcessPoolExecutor | None:
        """The worker pool (None with one worker), idle between two ``collect`` calls."""
        return self._pool

    def __enter__(self) -> GroupCollector:
        return self

    def __exit__(self, *exc) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)

    def collect(self) -> list[Group]:
        """``cfg.groups_per_update`` groups under the policy's current weights.
        Episodes without a full source state are replaced by the following ones."""
        self._version += 1
        groups: list[Group] = []
        give_up = self._episode + 50 * self.cfg.groups_per_update
        while missing := self.cfg.groups_per_update - len(groups):
            if self._episode >= give_up:
                raise RuntimeError("the source almost never has a full state at the switch")
            episodes = range(self._episode, self._episode + missing)
            self._episode = episodes.stop
            groups += [g for g in self._run(episodes) if g is not None]
        return groups

    def _run(self, episodes: range) -> list[Group | None]:
        state = {k: v.detach().cpu() for k, v in self.policy.state_dict().items()}
        if self._pool is None:
            self._cpu_policy.load_state_dict(state)
            # One torch thread, as in the workers: the last digits depend on it too.
            threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                return [collect_group(self._cpu_policy, self.envs, self.cfg, e) for e in episodes]
            finally:
                torch.set_num_threads(threads)
        weights = _pickle(state)
        # The longest episodes first (the budget grows with the dimension), so that none
        # starts last and keeps the other workers waiting. Returned in episode order.
        order = sorted(episodes, key=lambda e: -self.envs[e % len(self.envs)].dim)
        tasks = [(self._version, weights, e) for e in order]
        groups = dict(zip(order, self._pool.map(_worker_collect, tasks), strict=True))
        return [pickle.loads(groups[e]) for e in episodes]
