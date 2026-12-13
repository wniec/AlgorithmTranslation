"""How many points a hand-off carries: an explicit population size exactly,
otherwise at most the target's own default population (never synthesized
points), applied the same way to translated, prior and lossy hand-offs. A
target population larger than the source's is filled with the source's best
evaluated points."""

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


# --- a larger target population is filled from the source's best evaluations


def _state(x, y):
    from algorithm_translation.state.canonical import CanonicalState

    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    return CanonicalState("AMALGAM", x, y, x[y.argmin()], y.min(), {})


def test_upsampling_takes_the_best_distinct_points_of_population_and_pool():
    from algorithm_translation.state.canonical import resample_population

    pop_x, pop_y = np.array([[0.0, 0.0], [1.0, 1.0], [9.0, 9.0]]), np.array([0.0, 2.0, 50.0])
    # Pool: best first, includes a population point (deduplicated).
    pool_x = np.array([[0.0, 0.0], [0.5, 0.5], [1.5, 1.5], [2.0, 2.0], [3.0, 3.0]])
    pool_y = np.array([0.0, 1.0, 3.0, 4.0, 5.0])
    out = resample_population(_state(pop_x, pop_y), 5, np.random.default_rng(0), (pool_x, pool_y))
    # The best 5 distinct points: the worst population point (y=50) is dropped.
    assert sorted(out.values.tolist()) == [0.0, 1.0, 2.0, 3.0, 4.0]
    got = {tuple(r) for r in out.positions.tolist()}
    want = {(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (1.5, 1.5), (2.0, 2.0)}
    assert got == want  # real points, nothing jittered


def test_upsampling_synthesizes_only_what_the_pool_cannot_fill():
    from algorithm_translation.state.canonical import resample_population

    pop_x, pop_y = np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([0.0, 2.0])
    pool = (np.array([[0.5, 0.5]]), np.array([1.0]))
    out = resample_population(_state(pop_x, pop_y), 5, np.random.default_rng(0), pool)
    real = {(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)}
    rows = [tuple(r) for r in out.positions.tolist()]
    assert out.n == 5 and real <= set(rows)
    assert sum(r not in real for r in rows) == 2  # two jittered copies


def test_handoff_size_counts_the_pool():
    x = np.zeros((8, 10))
    pool = (
        np.vstack([np.zeros((1, 10)), np.ones((30, 10)) * np.arange(30)[:, None]]),
        np.arange(31.0),
    )  # first row duplicates x, row 1 is all zeros too
    native = {"x": x, "pool_x": pool[0], "pool_y": pool[1]}
    # 8 rows of x are one distinct point; the pool adds 29 new ones.
    assert handoff_size("BOBYQA", _cfg(10), 10_000, None, native) == 21
    assert handoff_size("MADDE", _cfg(10), 10_000, None, native) == 8 + 29


def test_cmaes_to_amalgam_hands_over_amalgams_population_of_real_points():
    """CMA-ES (lambda = 8 at D=5) into AMaLGaM (default 50 at D=5): the hand-off
    is AMaLGaM's own population, every point one the source evaluated, in the
    translated, prior and lossy hand-offs alike."""
    env = TranslationEnv(
        "CMAES",
        "AMALGAM",
        build_problem_ids({1}, dims=[5], instances=[1]),
        IOHSuite(),
        fe_multiplier=300,
        n_individuals=None,
        seed=0,
    )
    obs, _ = env.reset()
    native = obs["native"]
    n_amalgam = default_population("AMALGAM", env._cfg, env._max_fe)
    assert len(native["x"]) < n_amalgam == obs["target_n"]
    evaluated = {np.asarray(r, np.float32).tobytes() for r in native["pool_x"]}
    evaluated |= {np.asarray(r, np.float32).tobytes() for r in native["x"]}

    ac = ActorCritic("CMAES", "AMALGAM")
    with torch.no_grad():
        translated = ac.act_group(obs, 1)[0].native
    prior = prior_native("CMAES", native, "AMALGAM", obs["target_n"])
    lossy = shared_handoff(native, obs["target_n"], "AMALGAM")
    for out in (translated, prior, lossy):
        assert len(out["x"]) == n_amalgam
        assert all(np.asarray(r, np.float32).tobytes() in evaluated for r in out["x"])
        # The values are the real ones: f1 is the sphere around the optimum.
        f = env._problem
        assert np.allclose(out["y"], [f(r) for r in out["x"]], rtol=1e-5)
