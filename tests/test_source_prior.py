"""Priors that take the source's own search covariance.

When both the source and the target declare a ``Role.COVARIANCE`` field
(CMA-ES, AMaLGaM), the target's prior is the source's distribution rather than
an estimate from the handed-over points; a target with a diagonal distribution
(``Role.STD``: UMDA) takes its per-coordinate marginals. Every other pair keeps
the estimate.
"""

import numpy as np
import pytest
import torch

from algorithm_translation.models import NormContext, TranslatorPair
from algorithm_translation.models.prior import (
    PRIOR_BLEND,
    computed_specific,
    prior_distribution,
    prior_native,
    source_distribution,
    source_marginals,
)
from algorithm_translation.models.prior.cmaes import SOURCE_BLEND
from algorithm_translation.models.prior.eda import umda_estimate
from algorithm_translation.optimizers.EDA import amalgam as _am
from algorithm_translation.optimizers.portfolio import PORTFOLIO
from algorithm_translation.state import Role, get_spec, has_covariance, has_diagonal_std
from algorithm_translation.state.canonical import CanonicalState, augment_native
from algorithm_translation.suite import IOHSuite

B, N, D = 2, 12, 4


def _state(algo):
    g = torch.Generator().manual_seed(3)
    pos, vals = torch.randn(B, N, D, generator=g), torch.randn(B, N, generator=g)
    bx, by = torch.randn(B, D, generator=g), torch.randn(B, generator=g)
    A = torch.randn(B, D, D, generator=g)
    spd = A @ A.transpose(-2, -1) + torch.eye(D)
    specific = {
        "CMAES": {
            "mean": torch.randn(B, D, generator=g),
            "sigma_cov": spd,
            "p_c": torch.zeros(B, D),
            "p_s": torch.zeros(B, D),
        },
        "AMALGAM": {
            "mean": torch.randn(B, D, generator=g),
            "cov": spd,
            "ams_shift": torch.randn(B, D, generator=g),
            "c_mult": torch.rand(B, generator=g) + 0.5,
        },
        "PSO": {"velocity": torch.randn(B, N, D, generator=g), "pbest_x": pos.clone()},
        "UMDA": {
            "mean": torch.randn(B, D, generator=g),
            "std": torch.rand(B, D, generator=g) + 0.1,
        },
    }[algo]
    return CanonicalState(algo, pos, vals, bx, by, specific)


def _ctx(s):
    return NormContext.from_shared(s.positions, s.values)


def _effective_cov(s):
    """The covariance the source samples from next."""
    if s.algo == "CMAES":
        return s.specific["sigma_cov"]
    return s.specific["cov"] * s.specific["c_mult"].reshape(-1, 1, 1)


# -- roles ------------------------------------------------------------------ #


def test_covariance_roles():
    assert has_covariance("CMAES") and has_covariance("AMALGAM")
    for algo in ("PSO", "SPSO", "MADDE", "BOBYQA", "UMDA", "LBFGS"):
        assert not has_covariance(algo)
    assert get_spec("CMAES").with_role(Role.COVARIANCE).name == "sigma_cov"
    assert get_spec("AMALGAM").with_role(Role.COV_SCALE).name == "c_mult"
    assert get_spec("CMAES").with_role(Role.COV_SCALE) is None
    assert has_diagonal_std("UMDA") and get_spec("UMDA").with_role(Role.STD).name == "std"
    for algo in ("PSO", "CMAES", "AMALGAM", "MADDE", "BOBYQA", "LBFGS"):
        assert not has_diagonal_std(algo)


@pytest.mark.parametrize(
    "source,target",
    [("PSO", "CMAES"), ("UMDA", "AMALGAM"), ("CMAES", "UMDA"), ("CMAES", "BOBYQA")],
)
def test_no_source_distribution_unless_both_have_a_covariance(source, target):
    assert source_distribution(_state(source), target) is None


@pytest.mark.parametrize(
    "source,target",
    [("PSO", "UMDA"), ("UMDA", "UMDA"), ("CMAES", "AMALGAM"), ("CMAES", "BOBYQA")],
)
def test_no_source_marginals_unless_a_diagonal_target_and_a_covariance_source(source, target):
    assert source_marginals(_state(source), target) is None


# -- priors ------------------------------------------------------------------ #


@pytest.mark.parametrize("source", ["CMAES", "AMALGAM"])
def test_amalgam_prior_is_the_source_distribution(source):
    s = _state(source)
    got = computed_specific("AMALGAM", s, _ctx(s))
    torch.testing.assert_close(got["mean"], s.specific["mean"])
    want = _effective_cov(s) + _am.MIN_VAR * torch.eye(D)
    torch.testing.assert_close(got["cov"], want)
    assert torch.all(got["c_mult"] == 1.0)
    assert torch.count_nonzero(got["ams_shift"]) == 0


@pytest.mark.parametrize("source", ["CMAES", "AMALGAM"])
def test_cmaes_prior_is_the_source_distribution(source):
    s = _state(source)
    got = computed_specific("CMAES", s, _ctx(s))
    torch.testing.assert_close(got["mean"], s.specific["mean"])
    cov = _effective_cov(s)
    tau2 = torch.diagonal(cov, dim1=-2, dim2=-1).mean(-1).reshape(B, 1, 1)
    want = (1 - SOURCE_BLEND) * cov + SOURCE_BLEND * tau2 * torch.eye(D)
    torch.testing.assert_close(got["sigma_cov"], want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("source", ["CMAES", "AMALGAM"])
def test_umda_prior_is_the_source_marginals(source):
    s = _state(source)
    got = computed_specific("UMDA", s, _ctx(s))
    torch.testing.assert_close(got["mean"], s.specific["mean"])
    want = torch.diagonal(_effective_cov(s), dim1=-2, dim2=-1).sqrt()
    torch.testing.assert_close(got["std"], want)


def test_umda_from_a_source_without_covariance_keeps_the_point_estimate():
    s = _state("PSO")
    got = computed_specific("UMDA", s, _ctx(s))
    mean, std = umda_estimate(s)
    torch.testing.assert_close(got["mean"], mean)
    torch.testing.assert_close(got["std"], std)


def test_sources_without_covariance_keep_the_point_estimate():
    s = _state("PSO")
    got = computed_specific("CMAES", s, _ctx(s))
    mean, cov = prior_distribution(s)
    torch.testing.assert_close(got["mean"], mean)
    tau2 = torch.diagonal(cov, dim1=-2, dim2=-1).mean(-1).reshape(B, 1, 1)
    want = (1 - PRIOR_BLEND) * cov + PRIOR_BLEND * tau2 * torch.eye(D)
    torch.testing.assert_close(got["sigma_cov"], want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "source,target",
    [("CMAES", "AMALGAM"), ("AMALGAM", "CMAES"), ("CMAES", "UMDA"), ("AMALGAM", "UMDA")],
)
def test_zero_action_reproduces_the_source_distribution(source, target):
    pair = TranslatorPair(source, target).eval()
    s = _state(source)
    ctx = _ctx(s)
    dec = pair.decoders[target]
    built = dec.build_state(torch.zeros(B, dec.action_dim(D, N)), ctx, s)
    prior = computed_specific(target, s, ctx)
    for k in prior:
        torch.testing.assert_close(built[k], prior[k])


# -- end to end on real optimizer states ---------------------------------------- #


def _run(algo, fe):
    prob = IOHSuite().get_problem("bbob_f010_i01_d05")
    cfg = {
        "fitness_function": prob,
        "ndim_problem": prob.dimension,
        "lower_boundary": prob.lower_bounds,
        "upper_boundary": prob.upper_bounds,
    }
    opts = {"max_function_evaluations": 5000, "target_fe": fe, "seed_rng": 1, "verbose": False}
    opt = PORTFOLIO[algo](cfg, opts)
    opt.optimize()
    return augment_native(opt, prob.dimension)


def test_cmaes_to_amalgam_carries_the_search_covariance():
    native = _run("CMAES", 600)
    out = prior_native("CMAES", native, "AMALGAM")
    want = native["sigma"] ** 2 * native["cm"]
    np.testing.assert_allclose(out["cov"], want + _am.MIN_VAR * np.eye(5), rtol=1e-6)
    np.testing.assert_allclose(out["mean"], native["mean"], rtol=1e-6)  # float32 canonical


def test_amalgam_to_cmaes_carries_the_search_covariance():
    native = _run("AMALGAM", 1500)
    out = prior_native("AMALGAM", native, "CMAES")
    sigma_cov = out["sigma"] ** 2 * out["cm"]
    cov = native["c_mult"] * native["cov"]
    tau2 = np.trace(cov) / 5
    want = (1 - SOURCE_BLEND) * cov + SOURCE_BLEND * tau2 * np.eye(5)
    np.testing.assert_allclose(sigma_cov, want, rtol=1e-4, atol=1e-10 * tau2)
    np.testing.assert_allclose(out["mean"], native["mean"], rtol=1e-6)  # float32 canonical


def test_cmaes_to_umda_carries_the_marginal_stds():
    native = _run("CMAES", 600)
    out = prior_native("CMAES", native, "UMDA")
    want = native["sigma"] * np.sqrt(np.diag(native["cm"]))
    np.testing.assert_allclose(out["std"], want, rtol=1e-5)
    np.testing.assert_allclose(out["mean"], native["mean"], rtol=1e-6)  # float32 canonical
