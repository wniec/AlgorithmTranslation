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

import numpy as np

from algorithm_translation.rl.episode import EpisodeConfig, warm_up
from algorithm_translation.rl.scoring import ScoredAction, SwitchPoint, SwitchScorer
from algorithm_translation.seeding import Stream, derive_seed
from algorithm_translation.suite.bbob_splits import problem_dim


class TranslationEnv:
    def __init__(
        self,
        algo_a: str,
        algo_b: str,
        problem_ids: list[str],
        suite,
        config: EpisodeConfig | None = None,
        *,
        seed: int = 0,
    ):
        """An env over ``problem_ids`` of ``suite``, running episodes as ``config`` says."""
        if not problem_ids:
            raise ValueError("problem_ids is empty")
        self.algo_a = algo_a
        self.algo_b = algo_b
        self.problem_ids = problem_ids
        self.suite = suite
        self.config = config or EpisodeConfig()
        self.seed = seed
        self._next_episode = 0
        self.scorer: SwitchScorer | None = None  # of the current episode

    def __getstate__(self) -> dict:
        """Pickled for a rollout worker without the current episode: its switch holds
        a live ioh problem, which is not picklable."""
        return {**self.__dict__, "scorer": None}

    @property
    def dim(self) -> int:
        """The largest dimension of its problems (training has one env per dimension)."""
        return max(problem_dim(pid) for pid in self.problem_ids)

    @property
    def reward_modes(self) -> tuple[str, ...]:
        return self.config.reward_mode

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
        c = self.config
        start = warm_up(
            self.suite.get_problem(self.problem_at(episode)),
            self.algo_a,
            self.algo_b,
            c,
            episode_seed=derive_seed(self.seed, episode, Stream.EPISODE),
            warmup_seed=derive_seed(self.seed, episode, Stream.WARMUP),
        )
        if start is None:
            return None
        self.scorer = SwitchScorer(
            start.switch,
            modes=list(c.reward_mode),
            seeds=[
                derive_seed(self.seed, episode, Stream.SEGMENT, j) for j in range(c.reward_seeds)
            ],
            measure=c.reward_measure,
            decades=c.aocc_decades,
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
