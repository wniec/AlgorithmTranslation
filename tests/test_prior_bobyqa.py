"""Computed BOBYQA warm start: BOBYQA's own model fit of the handed-over points,
independent of the source optimizer, and the residual decoder built on it."""

import math

import numpy as np
import pytest
import torch

from algorithm_translation.models.heads import StateDecoder
from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior import bobyqa_specific, prior_native
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.runs import make_optimizer, problem_cfg, shared_handoff
from algorithm_translation.state.canonical import CanonicalState, warm_start_optimizer
from algorithm_translation.suite import IOHSuite, build_problem_ids


def _points(B=2, N=12, D=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, N, D, generator=g, dtype=torch.float64), g


def _state(algo, X, F, specific=None):
    ib = F.argmin(dim=1)
    b = torch.arange(X.shape[0])
    return CanonicalState(algo, X, F, X[b, ib], F[b, ib], specific or {})


def _ctx(s):
    return NormContext.from_shared(s.positions, s.values)


def test_recovers_an_exact_quadratic():
    """Enough points for a full quadratic -> the fit is the function itself."""
    D = 3
    X, g = _points(B=1, N=20, D=D)
    A = torch.randn(D, D, generator=g, dtype=torch.float64)
    H = A @ A.T + torch.eye(D, dtype=torch.float64)
    b = torch.randn(D, generator=g, dtype=torch.float64)
    F = 0.5 * torch.einsum("bnd,de,bne->bn", X, H, X) + X @ b
    s = _state("PSO", X, F)
    out = bobyqa_specific(s, _ctx(s))
    centre = s.best_x[0]
    assert torch.allclose(out["hessian"][0], H, atol=1e-8)
    assert torch.allclose(out["grad"][0], H @ centre + b, atol=1e-8)


def test_same_points_give_the_same_model_from_any_source():
    X, g = _points()
    F = (X**2).sum(-1)
    B, N, D = X.shape
    sources = {
        "PSO": {
            "velocity": torch.randn(B, N, D, generator=g, dtype=X.dtype),
            "pbest_x": torch.randn(B, N, D, generator=g, dtype=X.dtype),
        },
        "CMAES": {
            "mean": torch.randn(B, D, generator=g, dtype=X.dtype),
            "sigma_cov": torch.eye(D, dtype=X.dtype).expand(B, D, D) * 3.0,
            "p_c": torch.zeros(B, D, dtype=X.dtype),
            "p_s": torch.zeros(B, D, dtype=X.dtype),
        },
        "BOBYQA": {
            "grad": torch.randn(B, D, generator=g, dtype=X.dtype),
            "hessian": torch.eye(D, dtype=X.dtype).expand(B, D, D) * 7.0,
            "radius": torch.ones(B, dtype=X.dtype),
        },
    }
    outs = [
        bobyqa_specific(st, _ctx(st))
        for st in (_state(a, X, F, spec) for a, spec in sources.items())
    ]
    for other in outs[1:]:
        for k in outs[0]:
            assert torch.equal(outs[0][k], other[k]), k


def test_prior_is_what_bobyqa_fits_on_its_own():
    """Warm-starting with the prior leaves BOBYQA's start-up model as it is
    with the population alone."""
    prob = IOHSuite().get_problem("bbob_f008_i01_d05")
    cfg = problem_cfg(prob)
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, size=(12, 5))
    native = {"x": x, "y": np.array([prob(xi) for xi in x])}
    native |= {"best_x": x[native["y"].argmin()], "best_y": native["y"].min()}

    def startup_model(payload):
        opt = make_optimizer("BOBYQA", cfg, max_fe=500, target_fe=500, seed=0)
        warm_start_optimizer(opt, payload)
        opt._setup()
        return opt._g, opt._H, opt.delta

    g0, H0, r0 = startup_model(shared_handoff(native))
    swarm = {**native, "v": np.zeros_like(x), "p_x": x, "p_y": native["y"]}
    g1, H1, r1 = startup_model(prior_native("PSO", swarm, "BOBYQA"))
    assert np.allclose(g0, g1, rtol=1e-4, atol=1e-4 * np.abs(g0).max())
    assert np.allclose(H0, H1, rtol=1e-4, atol=1e-4 * np.abs(H0).max())
    assert math.isclose(r0, r1, rel_tol=1e-5)


def test_zero_action_reproduces_prior_and_residuals_act():
    X, _ = _points()
    s = _state("PSO", X, (X**2).sum(-1))
    ctx = _ctx(s)
    dec = StateDecoder("BOBYQA", cov_rank=2)
    D = s.d
    assert dec.action_dim(D, s.n) == 3 * D + 2
    prior = bobyqa_specific(s, ctx)
    zero = dec.build_state(torch.zeros(2, dec.action_dim(D, s.n), dtype=X.dtype), ctx, s)
    for k in prior:
        assert torch.equal(zero[k], prior[k]), k

    # The residual's own shape, before the projection BOBYQA needs.
    raw = {"ctx": ctx, "project": False}
    wider = bobyqa_specific(s, factor=torch.ones(2, D, 1, dtype=X.dtype), **raw)
    added = torch.linalg.eigvalsh(wider["hessian"] - prior["hessian"])
    assert (added > -1e-9).all()  # the first factor column adds curvature
    assert added.max() > 1e-6
    f = torch.zeros(2, D, 2, dtype=X.dtype)
    f[..., 1] = 1.0  # the second column removes it, so the Hessian can turn indefinite
    flatter = bobyqa_specific(s, factor=f, **raw)
    removed = torch.linalg.eigvalsh(flatter["hessian"] - prior["hessian"])
    assert (removed < 1e-9).all() and removed.min() < -1e-6
    doubled = bobyqa_specific(s, ctx, log_radius=torch.full((2,), math.log(2.0)))
    assert torch.allclose(doubled["radius"], 2 * prior["radius"])
    scaled = bobyqa_specific(s, log_curvature=torch.full((2,), math.log(3.0)), **raw)
    assert torch.allclose(scaled["hessian"], 3 * prior["hessian"])


def _bobyqa_after_setup(X, F, out):
    """BOBYQA's (g, H) after its start-up refit of a warm start ``out``."""
    from algorithm_translation.optimizers.TR import BOBYQA

    D = X.shape[-1]
    bounds = {"lower_boundary": -5.0 * np.ones(D), "upper_boundary": 5.0 * np.ones(D)}
    opt = BOBYQA({"ndim_problem": D, **bounds}, {"max_function_evaluations": 100, "seed_rng": 0})
    opt.set_data(
        x=X.numpy(),
        y=F.numpy(),
        grad=out["grad"].numpy(),
        hessian=out["hessian"].numpy(),
        radius=float(out["radius"]),
    )
    opt._setup()
    return opt._g, opt._H


def test_projected_residual_survives_bobyqas_refit():
    """Underdetermined (D=4, N=12 < 15 coefficients): a decoded residual is not
    erased by BOBYQA's start-up refit, and it changes the model."""
    X, g = _points(B=1, N=12, D=4)
    F = (X**2).sum(-1) + 0.3 * X[..., 0] * X[..., 1]
    s, D = _state("PSO", X, F), 4
    ctx = _ctx(s)
    dec = StateDecoder("BOBYQA", cov_rank=2)
    coords = torch.randn(1, dec.action_dim(D, s.n), generator=g, dtype=X.dtype)
    out = {k: v[0] for k, v in dec.build_state(coords, ctx, s).items()}
    prior = {k: v[0] for k, v in bobyqa_specific(s, ctx).items()}
    assert not torch.allclose(out["hessian"], prior["hessian"])
    g_out, H_out = _bobyqa_after_setup(X[0], F[0], out)
    g_pri, H_pri = _bobyqa_after_setup(X[0], F[0], prior)
    assert np.allclose(H_out - H_pri, (out["hessian"] - prior["hessian"]).numpy(), atol=1e-8)
    assert np.allclose(g_out - g_pri, (out["grad"] - prior["grad"]).numpy(), atol=1e-8)


def test_fully_determined_model_leaves_only_the_radius():
    """D=2 with 12 points determines the whole quadratic: the model residual
    projects to zero, and only the radius moves."""
    X, g = _points(B=2, N=12, D=2)
    s = _state("PSO", X, (X**2).sum(-1) + X[..., 0])
    ctx = _ctx(s)
    dec = StateDecoder("BOBYQA", cov_rank=2)
    coords = torch.randn(2, dec.action_dim(2, s.n), generator=g, dtype=X.dtype)
    out, prior = dec.build_state(coords, ctx, s), bobyqa_specific(s, ctx)
    assert torch.allclose(out["grad"], prior["grad"], atol=1e-9)
    assert torch.allclose(out["hessian"], prior["hessian"], atol=1e-9)
    assert not torch.allclose(out["radius"], prior["radius"])


def test_unevaluated_points_are_ignored():
    X, _ = _points(B=1, N=12, D=2)
    F = (X**2).sum(-1)
    F_inf = F.clone()
    F_inf[0, 0 if F[0, 0] != F.min() else 1] = math.inf
    s = _state("PSO", X, F_inf)
    out = bobyqa_specific(s, _ctx(s), grad_shift=torch.ones(1, 2, dtype=X.dtype))
    assert all(torch.isfinite(v).all() for v in out.values())


def test_relative_baseline_into_bobyqa_is_the_computed_model():
    env = TranslationEnv(
        "PSO",
        "BOBYQA",
        build_problem_ids({1, 8}, dims=[5], instances=[1]),
        IOHSuite(),
        fe_multiplier=200,
        n_source=12,
        n_target=12,
        reward_mode="relative",
        seed=3,
    )
    env.reset()
    native = env.scorer.relative_baseline_native()
    assert {"grad", "hessian", "radius"} <= set(native)
    assert native["hessian"].shape == (5, 5) and native["radius"] > 0


@pytest.mark.parametrize("D", [1, 2, 3, 5, 10, 20, 40])
@pytest.mark.parametrize("n_rule", ["fixed12", "powell", "overdetermined"])
def test_projection_holds_in_every_dimension(D, n_rule):
    """For every suite dimension (and D=1), with fewer, about as many and more
    points than a full quadratic has coefficients, and one unevaluated point:
    the decoded model is finite and symmetric, BOBYQA keeps the decoded change
    through its refit, and the L-BFGS action is two numbers."""
    p = 1 + 2 * D + D * (D - 1) // 2
    N = {"fixed12": 12, "powell": 2 * D + 1, "overdetermined": min(p + 3, 120)}[n_rule]
    X, g = _points(B=1, N=N, D=D, seed=D)
    F = (torch.logspace(0, 3, D, dtype=X.dtype) * X**2).sum(-1) + torch.sin(3 * X).sum(-1)
    F[0, -1 if F[0, -1] != F.min() else 0] = math.inf
    s = _state("PSO", X, F)
    ctx = _ctx(s)
    dec = StateDecoder("BOBYQA", cov_rank=4)
    coords = 2 * torch.randn(1, dec.action_dim(D, N), generator=g, dtype=X.dtype)
    out = {k: v[0] for k, v in dec.build_state(coords, ctx, s).items()}
    prior = {k: v[0] for k, v in bobyqa_specific(s, ctx).items()}
    assert all(torch.isfinite(v).all() for v in out.values())
    assert torch.allclose(out["hessian"], out["hessian"].T)
    g_out, H_out = _bobyqa_after_setup(X[0], F[0], out)
    g_pri, H_pri = _bobyqa_after_setup(X[0], F[0], prior)
    want = torch.cat([out["grad"] - prior["grad"], (out["hessian"] - prior["hessian"]).ravel()])
    got = np.concatenate([g_out - g_pri, (H_out - H_pri).ravel()])
    scale = max(float(want.abs().max()), float(prior["hessian"].abs().max()), 1e-12)
    assert np.abs(got - want.numpy()).max() <= 1e-8 * scale
    assert StateDecoder("LBFGS", cov_rank=4).action_dim(D, N) == 2


def test_bobyqa_is_decoded_on_the_population_it_receives():
    """A large source population (MadDE's 2·D² at D=10) handed to a smaller
    BOBYQA set: the model is fitted to and projected against the points BOBYQA
    gets, so the residual survives its refit (it would project to nothing
    against all 200 points, which determine the whole quadratic), and a zero
    action is exactly the ``relative`` baseline."""
    from algorithm_translation.models import Translator
    from algorithm_translation.state.canonical import collate, from_canonical

    D, N_src, N_tgt = 10, 200, 21
    X, g = _points(B=1, N=N_src, D=D)
    F = (torch.logspace(0, 3, D, dtype=X.dtype) * X**2).sum(-1) + torch.sin(3 * X).sum(-1)
    src = CanonicalState(
        "MADDE", X[0], F[0], X[0, F[0].argmin()], F[0].min(), {"archive": X[0, :5].clone()}
    )
    translator = Translator("MADDE", "BOBYQA").double()
    batch = collate([src])
    ctx = NormContext.from_shared(batch.positions, batch.values)
    dim = translator.decoder.action_dim(D, N_src)

    def hand_off(coords):
        out = translator.hand_off(coords, batch, ctx, N_tgt, np.random.default_rng(0), None)
        return from_canonical(out)

    zero = hand_off(torch.zeros(1, dim, dtype=X.dtype))
    base = prior_native("MADDE", from_canonical(src), "BOBYQA", n_target=N_tgt)
    assert zero["x"].shape == (N_tgt, D)
    for k in ("x", "y", "grad", "hessian", "radius"):
        scale = float(np.abs(base[k]).max())  # float32 path: relative to the size
        assert np.allclose(zero[k], base[k], rtol=1e-5, atol=1e-6 * scale), k

    act = hand_off(torch.randn(1, dim, generator=g, dtype=X.dtype))
    assert not np.allclose(act["hessian"], zero["hessian"])
    t = lambda d: {k: torch.as_tensor(np.asarray(v)) for k, v in d.items()}  # noqa: E731
    X_t, F_t = torch.as_tensor(act["x"]), torch.as_tensor(act["y"])
    g_a, H_a = _bobyqa_after_setup(X_t, F_t, t(act))
    g_z, H_z = _bobyqa_after_setup(X_t, F_t, t(zero))
    assert np.allclose(H_a - H_z, act["hessian"] - zero["hessian"], atol=1e-8)
    assert np.allclose(g_a - g_z, act["grad"] - zero["grad"], atol=1e-8)
