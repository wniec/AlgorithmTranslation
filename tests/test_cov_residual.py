"""The covariance residuals: ``widen`` / ``reshape`` and the covariance-only action."""

import pytest
import torch

from algorithm_translation.cli.train_grpo import parse_args
from algorithm_translation.models.heads import StateDecoder
from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior import computed_specific
from algorithm_translation.models.prior.residual import apply_factor
from algorithm_translation.rl.policy import ActorCritic
from algorithm_translation.state.canonical import CanonicalState
from algorithm_translation.train_loop import load_translator, translator_meta

TARGETS = {"CMAES": "sigma_cov", "AMALGAM": "cov"}


def _state(B=2, N=30, D=8):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, N, D, generator=g) * torch.linspace(0.2, 2.0, D)
    y = torch.randn(B, N, generator=g)
    return CanonicalState("MADDE", x, y, x[:, 0], y[:, 0], {"archive": x[:, :5]})


def _cov(B=2, D=8):
    a = torch.randn(B, D, D, generator=torch.Generator().manual_seed(1))
    return a @ a.transpose(-2, -1) + 0.1 * torch.eye(D)


def _whitened_eigs(new, old):
    """Variance of ``new`` relative to ``old`` along the directions they differ in."""
    chol = torch.linalg.cholesky(old.double())
    inv = torch.linalg.inv(chol)
    return torch.linalg.eigvalsh(inv @ new.double() @ inv.transpose(-2, -1))


@pytest.mark.parametrize("kind", ["widen", "reshape"])
def test_zero_factor_is_exactly_the_prior(kind):
    cov = _cov()
    assert torch.equal(apply_factor(cov, torch.zeros(2, 8, 4), torch.ones(2), kind), cov)


def test_only_reshape_can_narrow_and_it_stays_positive_definite():
    cov, f = _cov(), torch.randn(2, 8, 4, generator=torch.Generator().manual_seed(2))
    wide = _whitened_eigs(apply_factor(cov, f, torch.ones(2), "widen"), cov)
    shaped = _whitened_eigs(apply_factor(cov, f, torch.ones(2), "reshape"), cov)
    assert (wide > 1 - 1e-4).all()
    assert (shaped.min(-1).values < 0.9).all() and (shaped.max(-1).values > 1.1).all()
    big = apply_factor(cov, 50 * f, torch.ones(2), "reshape")
    assert torch.linalg.eigvalsh(big.double()).min() > 0


@pytest.mark.parametrize("kind", ["widen", "reshape"])
def test_residual_permutes_with_the_coordinates(kind):
    cov, f = _cov(), torch.randn(2, 8, 4, generator=torch.Generator().manual_seed(2))
    p = torch.randperm(8, generator=torch.Generator().manual_seed(3))
    out = apply_factor(cov, f, torch.ones(2), kind)
    out_p = apply_factor(cov[:, p][:, :, p], f[:, p], torch.ones(2), kind)
    assert torch.allclose(out[:, p][:, :, p], out_p, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("kind", ["widen", "reshape"])
def test_cov_only_changes_nothing_but_the_covariance(target, kind):
    s = _state()
    ctx = NormContext.from_shared(s.positions, s.values)
    dec = StateDecoder(target, cov_rank=4, cov_residual=kind, cov_only=True)
    assert dec.segment_names() == ["cov_L"]
    assert dec.action_dim(8, 30) == 8 * 4
    prior = computed_specific(target, s, ctx)
    zero = dec.build_state(torch.zeros(2, 32), ctx, s)
    moved = dec.build_state(torch.randn(2, 32), ctx, s)
    for k in prior:
        assert torch.equal(zero[k], prior[k]), k
        assert torch.equal(moved[k], prior[k]) == (k != TARGETS[target]), k


def test_options_do_not_change_targets_without_a_covariance():
    for target in ("UMDA", "BOBYQA", "MADDE"):
        a = StateDecoder(target)
        b = StateDecoder(target, cov_residual="reshape", cov_only=True)
        assert a._layout(5, 12) == b._layout(5, 12)


def test_checkpoint_keeps_the_options(tmp_path):
    ac = ActorCritic("MADDE", "CMAES", cov_residual="reshape", cov_only=True)
    path = tmp_path / "m.pt"
    meta = translator_meta(ac.translator)
    torch.save({"state_dict": ac.translator.state_dict(), **meta}, path)
    pair = load_translator(str(path))
    assert pair.cov_only and pair.cov_residual == "reshape"
    s = _state()
    ctx = NormContext.from_shared(s.positions, s.values)
    with torch.no_grad():
        got = pair.translate(s, "CMAES", ctx).specific["sigma_cov"]
        want = ac.translator.translate(s, "CMAES", ctx).specific["sigma_cov"]
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    "argv",
    [
        ["MADDE", "UMDA", "--cov-only"],
        ["MADDE", "BOBYQA", "--cov-residual", "reshape"],
        ["MADDE", "CMAES", "--cov-only", "--cov-rank", "0"],
    ],
)
def test_options_without_effect_are_rejected(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)
