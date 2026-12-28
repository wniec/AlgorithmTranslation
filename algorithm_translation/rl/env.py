"""Training environment: a BBOB run with one learned optimizer hand-off.

An episode optimizes a single BBOB problem. A random probe fixes the initial
incumbent, the source optimizer warms up to a switch point sampled log-uniformly
over the FE budget, the policy sees the source's internal state and produces the
*target* optimizer's state (the translation), and the target runs from that warm
start to the end of the budget. Each episode is a single decision, so any number of
candidate translations can be scored from the same switch.

* **observation** (``reset``) — the source optimizer's augmented native state and the
  number of points the hand-off carries;
* **action** — the target's full native warm-start dict (shared population +
  decoded specific fields), assembled by the policy;
* **reward** (``evaluate_action``) — the translated run's score minus the baseline(s)
  chosen by ``reward_mode``; see ``rl.scoring`` for the modes and ``rl.reward`` for
  how a segment is scored.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from algorithm_translation.rl.episode import warm_up
from algorithm_translation.rl.scoring import (
    ScoredAction,
    SwitchPoint,
    SwitchScorer,
    normalize_reward_modes,
)
from algorithm_translation.seeding import Stream, derive_seed


class TranslationEnv:
    def __init__(
        self,
        algo_a: str,
        algo_b: str,
        problem_ids: list[str],
        suite,
        *,
        fe_multiplier: int = 1000,
        n_source: int | None = None,
        n_target: int | None = None,
        reward_mode: str | Sequence[str] = "relative",
        switch_cdb: float = 1.0,
        reward_seeds: int = 1,
        reward_measure: str = "aocc",
        aocc_decades: float = 4.0,
        loss_penalty: float = 1.0,
        seed: int = 0,
    ):
        """
        n_source, n_target: population sizes of the two algorithms (None: each one's
            own default).
        reward_mode: one mode, an alias or a list of modes to sum (see
            ``rl.scoring``).
        reward_seeds: post-switch seeds the reward is averaged over (paired with
            the baselines per seed); K costs ~K x the target runs for ~1/K of
            the reward variance.
        reward_measure: ``aocc`` (area over the convergence curve over the
            segment) or ``endpoint`` (best-so-far improvement at its end).
        aocc_decades: how many decades below the gap at the switch earn full
            AOCC credit.
        loss_penalty: factor on a negative reward, i.e. on doing worse than the
            baseline (1: symmetric).
        """
        if not problem_ids:
            raise ValueError("problem_ids is empty")
        if reward_seeds < 1:
            raise ValueError("reward_seeds must be >= 1")
        if reward_measure not in ("aocc", "endpoint"):
            raise ValueError(f"unknown reward_measure {reward_measure!r}")
        if loss_penalty < 1:
            raise ValueError("loss_penalty must be >= 1")
        self.algo_a = algo_a
        self.algo_b = algo_b
        self.problem_ids = problem_ids
        self.suite = suite
        self.fe_multiplier = fe_multiplier
        self.n_source = n_source
        self.n_target = n_target
        self.reward_modes = normalize_reward_modes(reward_mode)
        self.switch_cdb = switch_cdb
        self.reward_seeds = int(reward_seeds)
        self.reward_measure = reward_measure
        self.aocc_decades = float(aocc_decades)
        self.loss_penalty = float(loss_penalty)
        self.seed = seed
        self._next_episode = 0
        self.scorer: SwitchScorer | None = None  # of the current episode

    def problem_at(self, episode: int) -> str:
        """The problem of ``episode``. Each pass over ``problem_ids`` uses a fresh
        permutation seeded by (env seed, pass number), so every pass visits each
        problem exactly once."""
        pass_no, pos = divmod(episode, len(self.problem_ids))
        rng = np.random.default_rng(derive_seed(self.seed, pass_no, Stream.PROBLEM_ORDER))
        return self.problem_ids[int(rng.permutation(len(self.problem_ids))[pos])]

    def reset(self, episode: int | None = None) -> dict | None:
        """Warm the source up to the switch of ``episode`` (default: the next one) and
        return the observation, or None when the source has no full state there.

        The episode is a pure function of the env's seed and ``episode``."""
        if episode is None:
            episode = self._next_episode
        self._next_episode = episode + 1
        self.scorer = None
        start = warm_up(
            self.suite.get_problem(self.problem_at(episode)),
            self.algo_a,
            self.algo_b,
            fe_multiplier=self.fe_multiplier,
            n_source=self.n_source,
            n_target=self.n_target,
            switch_cdb=self.switch_cdb,
            episode_seed=derive_seed(self.seed, episode, Stream.EPISODE),
            warmup_seed=derive_seed(self.seed, episode, Stream.WARMUP),
        )
        if start is None:
            return None
        self.scorer = SwitchScorer(
            start.switch,
            modes=self.reward_modes,
            seeds=[
                derive_seed(self.seed, episode, Stream.SEGMENT, j) for j in range(self.reward_seeds)
            ],
            measure=self.reward_measure,
            decades=self.aocc_decades,
            loss_penalty=self.loss_penalty,
        )
        return {"native": start.switch.source_native, "target_n": start.switch.n_handoff}

    @property
    def switch(self) -> SwitchPoint:
        """The current episode's switch."""
        if self.scorer is None:
            raise RuntimeError("no switch to score: call reset() first")
        return self.scorer.switch

    def evaluate_action(self, action_native: dict) -> ScoredAction:
        """Score a candidate hand-off at the current switch. All candidates share the
        post-switch seeds, and the baselines are run once."""
        if self.scorer is None:
            raise RuntimeError("no switch to score: call reset() first")
        return self.scorer.score(action_native)

    def spec(self) -> dict:
        """Picklable constructor kwargs that rebuild this env in a rollout worker (a
        live ioh problem is *not* picklable)."""
        return {
            "algo_a": self.algo_a,
            "algo_b": self.algo_b,
            "problem_ids": self.problem_ids,
            "suite": self.suite,
            "fe_multiplier": self.fe_multiplier,
            "n_source": self.n_source,
            "n_target": self.n_target,
            "reward_mode": self.reward_modes,
            "switch_cdb": self.switch_cdb,
            "reward_seeds": self.reward_seeds,
            "reward_measure": self.reward_measure,
            "aocc_decades": self.aocc_decades,
            "loss_penalty": self.loss_penalty,
            "seed": self.seed,
        }
