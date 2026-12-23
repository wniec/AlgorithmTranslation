"""MadDE optimizer + archive-as-point-set translation."""

import numpy as np
import torch

from algorithm_translation.models import NormContext, Translator
from algorithm_translation.optimizers.DE import ARATE
from algorithm_translation.optimizers.portfolio import PORTFOLIO
from algorithm_translation.state import from_canonical, get_spec, to_canonical
from algorithm_translation.state.canonical import warm_start_optimizer
from algorithm_translation.suite import IOHSuite


def _cfg(problem_id="bbob_f001_i01_d05"):
    prob = IOHSuite().get_problem(problem_id)
    return prob, {
        "fitness_function": prob,
        "ndim_problem": prob.dimension,
        "lower_boundary": prob.lower_bounds,
        "upper_boundary": prob.upper_bounds,
    }


def _augment(opt, dim):
    native = dict(opt.get_data())
    native["sigma"] = None
    native["best_x"] = opt.best_so_far_x if opt.best_so_far_x is not None else np.zeros(dim)
    native["best_y"] = opt.best_so_far_y
    return native


# -- optimizer ----------------------------------------------------------- #


def test_madde_optimizes_sphere():
    prob, cfg = _cfg()  # f001 sphere, optimum 79.48
    opt = PORTFOLIO["MADDE"](
        cfg,
        {
            "max_function_evaluations": 4000,
            "target_fe": 4000,
            "seed_rng": 1,
            "verbose": False,
        },
    )
    res = opt.optimize()
    assert res["best_so_far_y"] <= prob.optimum + 1e-3  # solves the sphere


def test_madde_fixed_pop_archive_capacity():
    _, cfg = _cfg()
    opt = PORTFOLIO["MADDE"](
        cfg,
        {
            "max_function_evaluations": 2000,
            "target_fe": 2000,
            "n_individuals": 12,
            "seed_rng": 2,
            "verbose": False,
        },
    )
    opt.optimize()
    data = opt.get_data()
    assert len(data["x"]) == 12  # LPSR disabled in framework mode
    assert len(data["archive"]) <= round(ARATE * 12)
    assert {"x", "y", "archive", "m_f", "m_cr", "p_m"}.issubset(data)


def test_madde_warmstart_from_shared_only():
    """A PSO/CMA-ES hand-off supplies only x/y; MadDE must cold-default the rest."""
    _, cfg = _cfg()
    a = PORTFOLIO["MADDE"](
        cfg,
        {
            "max_function_evaluations": 1500,
            "target_fe": 800,
            "n_individuals": 12,
            "seed_rng": 3,
            "verbose": False,
        },
    )
    a.optimize()
    native = _augment(a, 5)
    b = PORTFOLIO["MADDE"](
        cfg,
        {
            "max_function_evaluations": 1500,
            "target_fe": 800,
            "n_individuals": 12,
            "seed_rng": 4,
            "verbose": False,
        },
    )
    warm_start_optimizer(
        b,
        {
            "x": native["x"],
            "y": native["y"],
            "best_x": native["best_x"],
            "best_y": native["best_y"],
        },
    )
    res = b.optimize()
    assert np.isfinite(res["best_so_far_y"])


# -- canonical / translation --------------------------------------------- #


def test_archive_canonical_capacity_and_roundtrip():
    _, cfg = _cfg()
    opt = PORTFOLIO["MADDE"](
        cfg,
        {
            "max_function_evaluations": 1500,
            "target_fe": 800,
            "n_individuals": 12,
            "seed_rng": 5,
            "verbose": False,
        },
    )
    opt.optimize()
    native = _augment(opt, 5)
    st = to_canonical("MADDE", native)
    assert st.specific["archive"].shape == (round(ARATE * 12), 5)  # padded to capacity
    back = from_canonical(st)
    st2 = to_canonical("MADDE", {**native, **back})
    assert np.allclose(st.specific["archive"].numpy(), st2.specific["archive"].numpy(), atol=1e-5)


def _rand_state(algo, B=2, N=10, D=4):
    g = torch.Generator().manual_seed(abs(hash(algo)) % 2**31)
    pos, vals = torch.randn(B, N, D, generator=g), torch.randn(B, N, generator=g)
    bx, by = torch.randn(B, D, generator=g), torch.randn(B, generator=g)
    if algo == "PSO":
        spec = {
            "velocity": torch.randn(B, N, D, generator=g),
            "pbest_x": torch.randn(B, N, D, generator=g),
        }
    elif algo == "CMAES":
        A = torch.randn(B, D, D, generator=g)
        spec = {
            "mean": torch.randn(B, D, generator=g),
            "sigma_cov": A @ A.transpose(-2, -1) + torch.eye(D),
            "p_c": torch.randn(B, D, generator=g),
            "p_s": torch.randn(B, D, generator=g),
        }
    else:  # MADDE
        spec = {"archive": torch.randn(B, round(ARATE * N), D, generator=g)}
    from algorithm_translation.state.canonical import CanonicalState

    return CanonicalState(algo, pos, vals, bx, by, spec)


def test_translate_to_madde_produces_archive():
    pair = Translator("CMAES", "MADDE").eval()
    s = _rand_state("CMAES", N=10, D=4)
    ctx = NormContext.from_shared(s.positions, s.values)
    with torch.no_grad():
        out = pair.translate(s, ctx)
    assert list(out.specific) == ["archive"]
    assert out.specific["archive"].shape == (2, round(ARATE * 10), 4)
    assert torch.isfinite(out.specific["archive"]).all()


def test_madde_action_moves_and_stretches_the_archive():
    s = _rand_state("PSO", N=8, D=3)
    ctx = NormContext.from_shared(s.positions, s.values)
    dec = Translator("PSO", "MADDE").decoder
    assert dec.action_dim(3, 8) == dec.action_dim(3, 50) == 2 * 3  # any population size
    prior = dec.build_state(torch.zeros(2, 6), ctx, s)["archive"]
    slots = torch.arange(round(ARATE * 8)) % 8
    assert torch.equal(prior, s.positions[:, slots])
    action = torch.zeros(2, 3, 2)
    action[:, 0, 0] = 1.0  # move coordinate 0
    action[:, 1, 1] = 1.0  # stretch coordinate 1
    out = dec.build_state(action.reshape(2, 6), ctx, s)["archive"]
    moved = out[..., 0] - prior[..., 0]
    assert torch.allclose(moved, moved[:, :1].expand_as(moved)) and (moved > 0).all()
    c = ctx.center[:, None]
    ratio = (out - c)[..., 1] / (prior - c)[..., 1]
    assert torch.allclose(ratio, torch.full_like(ratio, 0.5).exp(), rtol=1e-3)
    assert torch.equal(out[..., 2], prior[..., 2])  # the others stay


def test_madde_archive_decode_is_deterministic():
    """Same state -> same archive (deterministic seeding)."""
    pair = Translator("PSO", "MADDE").eval()
    s = _rand_state("PSO", N=8, D=3)
    ctx = NormContext.from_shared(s.positions, s.values)
    with torch.no_grad():
        a = pair.translate(s, ctx).specific["archive"]
        b = pair.translate(s, ctx).specific["archive"]
    assert torch.equal(a, b)


def test_madde_as_source_and_target():
    for a, b in (("PSO", "MADDE"), ("MADDE", "CMAES")):
        pair = Translator(a, b).eval()
        s = _rand_state(a)
        ctx = NormContext.from_shared(s.positions, s.values)
        with torch.no_grad():
            out = pair.translate(s, ctx)
        assert out.algo == b
        assert sorted(out.specific) == sorted(f.name for f in get_spec(b).specific)
        assert all(torch.isfinite(v).all() for v in out.specific.values())


def test_madde_has_a_state_before_its_first_generation():
    """A switch inside MadDE's first generation (2 * D^2 initial points, then as
    many trials) still hands over a state: the best points evaluated so far and
    an empty archive, so no early switch is dropped from training or evaluation."""
    from algorithm_translation.state import has_full_state
    from algorithm_translation.state.canonical import augment_native

    _, cfg = _cfg("bbob_f001_i01_d05")  # first generation: 50 + 50 evaluations
    opt = PORTFOLIO["MADDE"](
        cfg,
        {"max_function_evaluations": 5000, "target_fe": 30, "seed_rng": 3, "verbose": False},
    )
    opt.optimize()
    native = augment_native(opt, 5)
    assert has_full_state("MADDE", native)
    assert native["x"].shape == (30, 5) and native["archive"].shape == (0, 5)
    assert np.all(np.diff(native["y"]) >= 0) and native["y"][0] == opt.best_so_far_y
    s = to_canonical("MADDE", native)
    assert s.specific["archive"].shape == (round(ARATE * 30), 5)  # cycled from the population
    from algorithm_translation.state.canonical import collate

    b = collate([s])
    pair = Translator("MADDE", "CMAES").eval()
    with torch.no_grad():
        out = pair.translate(b, NormContext.from_shared(b.positions, b.values))
    assert all(torch.isfinite(v).all() for v in out.specific.values())


def test_evaluate_scores_early_madde_switches():
    from algorithm_translation.evaluation.heldout import play_episode

    translator = Translator("MADDE", "CMAES").eval()
    for i in range(3):  # first generation: 400 FEs
        options = {"n_source": None, "n_target": None, "switch_cdb": 14, "fe_multiplier": 100}
        episode = play_episode(
            translator, "bbob_f001_i01_d10", IOHSuite(), seed=0, problem_idx=i, **options
        )
        assert episode is not None
