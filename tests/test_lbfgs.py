"""Derivative-free L-BFGS and its translation.

Mirrors ``test_bobyqa.py``: the optimizer solves smooth problems, its memory
round-trips through the ``hessian`` field, and it shares BOBYQA's model fields
and computed prior, so it translates to and from any optimizer.
"""

import numpy as np
import pytest
import torch

from algorithm_translation.models import NormContext, TranslatorPair
from algorithm_translation.models.prior import bobyqa_specific, computed_specific, prior_native
from algorithm_translation.optimizers.portfolio import PORTFOLIO
from algorithm_translation.state import from_canonical, get_spec, to_canonical
from algorithm_translation.state.canonical import (
    CanonicalState,
    augment_native,
    collate,
    has_full_state,
    warm_start_optimizer,
)
from algorithm_translation.suite import IOHSuite


def _make(algo="LBFGS", problem_id="bbob_f001_i01_d05", **opts):
    prob = IOHSuite().get_problem(problem_id)
    cfg = {
        "fitness_function": prob,
        "ndim_problem": prob.dimension,
        "lower_boundary": prob.lower_bounds,
        "upper_boundary": prob.upper_bounds,
    }
    base = {"max_function_evaluations": 3000, "seed_rng": 1, "verbose": False}
    return prob, PORTFOLIO[algo](cfg, {**base, **opts})


def _run(algo="LBFGS", problem_id="bbob_f001_i01_d05", **opts):
    prob, opt = _make(algo, problem_id, **opts)
    opt.set_data()
    return prob, opt, opt.optimize()


# -- optimizer ----------------------------------------------------------- #


@pytest.mark.parametrize("problem_id", ["bbob_f001_i01_d05", "bbob_f002_i01_d05"])
def test_lbfgs_solves_smooth_problems(problem_id):
    prob, _, res = _run(problem_id=problem_id)
    assert res["best_so_far_y"] <= prob.optimum + 1e-6


def test_lbfgs_respects_the_budget_and_window():
    _, opt, _ = _run(target_fe=137, n_individuals=12)
    assert opt.n_function_evaluations == 137
    data = opt.get_data()
    assert data["x"].shape == (12, 5) and data["y"].shape == (12,)
    assert data["grad"].shape == (5,) and data["hessian"].shape == (5, 5)
    assert data["radius"] > 0.0


def test_memory_represents_a_loaded_hessian():
    """Loading B fills the memory so that it represents |B| exactly (D <= memory)."""
    _, opt = _make()
    rng = np.random.default_rng(0)
    V, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    lam = np.array([10.0, 3.0, 1.0, -0.5, 0.2])  # indefinite
    opt._load_hessian((V * lam) @ V.T)
    assert np.allclose(opt.hessian(), (V * np.abs(lam)) @ V.T, atol=1e-8)


def test_undetermined_directions_use_gamma():
    _, opt = _make()
    B = np.diag([4.0, 2.0, 0.0, 0.0, 0.0])  # e.g. a min-norm fit's null space
    opt._load_hessian(B)
    assert len(opt._S) == 2
    assert np.allclose(np.diag(opt.hessian()), [4.0, 2.0, 3.0, 3.0, 3.0])


def test_full_handoff_continues_from_the_translated_model():
    """The exported (grad, hessian, radius) restart the method where it stopped:
    the next step is the same quasi-Newton step, without re-measuring."""
    _, a, _ = _run(target_fe=60, n_individuals=12)
    native = augment_native(a, 5)
    assert has_full_state("LBFGS", native)
    back = from_canonical(to_canonical("LBFGS", native))
    _, b = _make(target_fe=600, seed_rng=2, n_individuals=12)
    warm_start_optimizer(b, {**back, "best_x": native["best_x"], "best_y": native["best_y"]})
    res = b.optimize()
    assert res["best_so_far_y"] <= native["best_y"]
    assert res["best_so_far_y"] < 1e-3 + IOHSuite().get_problem("bbob_f001_i01_d05").optimum


def test_wrong_translated_gradient_is_remeasured():
    _, a, _ = _run(target_fe=60, n_individuals=12)
    native = augment_native(a, 5)
    _, b = _make(target_fe=600, seed_rng=2, n_individuals=12)
    warm_start_optimizer(b, {**native, "grad": -native["grad"]})  # ascent direction
    res = b.optimize()
    assert res["best_so_far_y"] <= native["best_y"]


def test_population_only_handoff_from_pso():
    _, pso, _ = _run("PSO", target_fe=300, n_individuals=12)
    native = augment_native(pso, 5)
    _, b = _make(target_fe=1500, n_individuals=12)
    warm_start_optimizer(b, {k: native[k] for k in ("x", "y", "best_x", "best_y")})
    res = b.optimize()
    assert res["best_so_far_y"] <= native["best_y"]


# -- canonical / translation --------------------------------------------- #


def test_canonical_roundtrip():
    _, opt, _ = _run(target_fe=200, n_individuals=12)
    native = augment_native(opt, 5)
    st = to_canonical("LBFGS", native)
    st2 = to_canonical("LBFGS", {**native, **from_canonical(st)})
    for name in get_spec("LBFGS").field_names:
        assert torch.allclose(st.specific[name], st2.specific[name], atol=1e-5)


def test_prior_is_bobyqas_model_fit():
    """L-BFGS shares BOBYQA's model fields, so the computed prior is the same fit."""
    g = torch.Generator().manual_seed(0)
    pos, vals = torch.randn(2, 11, 5, generator=g), torch.randn(2, 11, generator=g)
    s = CanonicalState("PSO", pos, vals, pos[:, 0], vals[:, 0], {})
    ctx = NormContext.from_shared(pos, vals)
    got, want = computed_specific("LBFGS", s, ctx), bobyqa_specific(s, ctx)
    for k in want:
        assert torch.allclose(got[k], want[k])


def test_lbfgs_action_is_curvature_scale_and_step_cap():
    """Two numbers: a zero action is the prior, the first scales the whole
    Hessian, the second the step cap; the gradient is never changed."""
    from algorithm_translation.models.heads import StateDecoder

    g = torch.Generator().manual_seed(1)
    pos, vals = torch.randn(2, 11, 5, generator=g), torch.randn(2, 11, generator=g)
    s = CanonicalState("PSO", pos, vals, pos[:, 0], vals[:, 0], {})
    ctx = NormContext.from_shared(pos, vals)
    dec = StateDecoder("LBFGS", cov_rank=4)
    assert dec.action_dim(5, 11) == 2 and dec.segment_names() == ["scalar"]
    prior = bobyqa_specific(s, ctx)
    zero = dec.build_state(torch.zeros(2, 2), ctx, s)
    for k in prior:
        assert torch.equal(zero[k], prior[k]), k
    out = dec.build_state(torch.tensor([[1.0, -1.0], [-2.0, 0.5]]), ctx, s)
    assert torch.equal(out["grad"], prior["grad"])
    curv = torch.exp(0.5 * torch.tensor([1.0, -2.0]))
    assert torch.allclose(out["hessian"], prior["hessian"] * curv.reshape(2, 1, 1))
    cap = torch.exp(0.5 * torch.tensor([-1.0, 0.5]))
    assert torch.allclose(out["radius"], prior["radius"] * cap)


def test_prior_native_warm_starts_lbfgs():
    _, pso, _ = _run("PSO", target_fe=300, n_individuals=12)
    native = prior_native("PSO", augment_native(pso, 5), "LBFGS", n_target=11)
    assert native["x"].shape == (11, 5)
    _, b = _make(target_fe=1500, n_individuals=11)
    warm_start_optimizer(b, native)
    assert np.isfinite(b.optimize()["best_so_far_y"])


@pytest.mark.parametrize("pair", [("PSO", "LBFGS"), ("LBFGS", "CMAES"), ("BOBYQA", "LBFGS")])
def test_translates_both_directions(pair):
    a, b = pair
    sources = {
        "PSO": lambda: _run("PSO", target_fe=200, n_individuals=11)[1],
        "LBFGS": lambda: _run("LBFGS", target_fe=200, n_individuals=11)[1],
        "BOBYQA": lambda: _run("BOBYQA", target_fe=200, n_individuals=11)[1],
    }
    translator = TranslatorPair(a, b).eval()
    for src, tgt in ((a, b), (b, a)):
        if src == "CMAES":
            continue
        s = collate([to_canonical(src, augment_native(sources[src](), 5))])
        ctx = NormContext.from_shared(s.positions, s.values)
        with torch.no_grad():
            out = translator.translate(s, tgt, ctx)
        assert sorted(out.specific) == sorted(get_spec(tgt).field_names)
        assert all(torch.isfinite(v).all() for v in out.specific.values())


def test_infinite_fitness_does_not_break_hessian():
    """An infinite fitness next to the iterate makes a forward difference
    infinite; that used to zero gamma and make ``hessian()`` raise
    ``LinAlgError: Singular matrix``."""

    def f(x):
        return np.inf if x[0] > 0.0 else float(np.sum(x**2))

    n = 5
    cfg = {
        "fitness_function": f,
        "ndim_problem": n,
        "lower_boundary": -5 * np.ones(n),
        "upper_boundary": 5 * np.ones(n),
    }
    opt = PORTFOLIO["LBFGS"](
        cfg, {"max_function_evaluations": 500, "seed_rng": 0, "verbose": False}
    )
    opt.set_data(x=np.array([[-1e-9, 1.0, 1.0, 1.0, 1.0]]), y=np.array([4.0]))
    result = opt.optimize()
    assert np.all(np.isfinite(opt._warm_start["hessian"]))
    assert result["best_so_far_y"] < 4.0
