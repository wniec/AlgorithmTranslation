"""How many points a hand-off carries: an explicit population size exactly,
otherwise at most the target's own default population (never synthesized
points), applied the same way to translated, prior and lossy hand-offs."""

import numpy as np
import torch

from algorithm_translation.models.prior import prior_native
from algorithm_translation.optimizers.TR import BOBYQA
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.rl.policy import ActorCritic
from algorithm_translation.runs import default_population, handoff_size, shared_handoff
from algorithm_translation.suite import IOHSuite, build_problem_ids


def _cfg(D):
    return {
        "fitness_function": lambda x: float(np.sum(x**2)),
        "ndim_problem": D,
        "lower_boundary": -5.0 * np.ones(D),
        "upper_boundary": 5.0 * np.ones(D),
    }


def test_default_population_is_the_algorithms_own():
    assert default_population("BOBYQA", _cfg(10), 10_000) == 21  # Powell's 2D + 1
    assert default_population("MADDE", _cfg(10), 10_000) == 200  # NPm·D², NPm = 2
    assert default_population("MADDE", _cfg(10), 150) == 150  # capped by the budget


def test_handoff_size_caps_at_the_default_and_never_upsamples():
    native = {"x": np.zeros((180, 10))}
    assert handoff_size("BOBYQA", _cfg(10), 10_000, None, native) == 21
    assert handoff_size("BOBYQA", _cfg(10), 10_000, None, {"x": np.zeros((8, 10))}) == 8
    assert handoff_size("BOBYQA", _cfg(10), 10_000, 40, native) == 40  # explicit: exact
    assert handoff_size("BOBYQA", _cfg(10), 10_000, None, {}) is None  # nothing to hand over


def test_lossy_handoff_keeps_the_best_points():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(50, 3)), rng.normal(size=50)
    native = {"x": x, "y": y, "best_x": x[y.argmin()], "best_y": y.min()}
    out = shared_handoff(native, 7, "BOBYQA")
    assert out["x"].shape == (7, 3)
    assert np.allclose(np.sort(out["y"]), np.sort(y)[:7])
    assert shared_handoff(native)["x"] is x  # no size: unchanged


def test_madde_to_bobyqa_hands_over_bobyqas_default_population():
    """The run that prompted this: MadDE (2·D² = 200 points at D=10) into
    BOBYQA with no population size given. BOBYQA starts from its default 21
    points, in the translated hand-off and in the relative baseline alike."""
    env = TranslationEnv(
        "MADDE",
        "BOBYQA",
        build_problem_ids({1}, dims=[10], instances=[1]),
        IOHSuite(),
        fe_multiplier=300,
        n_individuals=None,
        random_start=False,
        seed=0,
    )
    for _ in range(50):
        obs, _ = env.reset()
        if env.source_has_full_state():
            break
    assert env.source_has_full_state()
    assert len(obs["native"]["x"]) > 21
    assert obs["target_n"] == 21

    starts = []
    setup = BOBYQA._setup

    def spy(self):
        setup(self)
        starts.append(len(self._X))

    BOBYQA._setup = spy
    try:
        ac = ActorCritic("MADDE", "BOBYQA")
        with torch.no_grad():
            step = ac.act_group(obs, 1)[0]
        env.evaluate_action(step.native)
        baseline = prior_native("MADDE", obs["native"], "BOBYQA", obs["target_n"])
        env.evaluate_action(baseline)
    finally:
        BOBYQA._setup = setup
    assert starts and all(n == 21 for n in starts), starts
