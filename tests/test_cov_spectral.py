"""The ``spectral`` covariance residual: C^(1/2) exp(U diag(a) U^T + diag(m)) C^(1/2)."""

import math

import pytest
import torch

from algorithm_translation.models.heads import StateDecoder
from algorithm_translation.models.norm import NormContext
from algorithm_translation.models.prior import PRIORS, computed_specific
from algorithm_translation.models.prior.residual import (
    EigenFrame,
    apply_factor,
    apply_spectral,
)
from algorithm_translation.rl.policy import TranslationPolicy
from algorithm_translation.state.canonical import CanonicalState, collate
from algorithm_translation.train_loop import load_translator, make_checkpoint

TARGETS = {"CMAES": "sigma_cov", "AMALGAM": "cov"}


def _state(B=2, N=30, D=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, N, D, generator=g, dtype=torch.float64) * torch.linspace(0.2, 2.0, D)
    y = torch.randn(B, N, generator=g, dtype=torch.float64)
    return CanonicalState("MADDE", x, y, x[:, 0], y[:, 0], {"archive": x[:, :5]})


def _ctx(s):
    return NormContext.from_shared(s.positions, s.values)


def _cov(B=2, D=6):
    g = torch.Generator().manual_seed(1)
    a = torch.randn(B, D, D, generator=g, dtype=torch.float64)
    return a @ a.transpose(-2, -1) + 0.1 * torch.eye(D)


def _policy(target="CMAES", **kw):
    torch.manual_seed(0)
    policy = TranslationPolicy(
        "MADDE", target, hidden=16, n_layers=1, cov_residual="spectral", **kw
    ).eval()
    with torch.no_grad():  # real structure in every head
        for p in [*policy.translator.decoder.parameters(), *policy.std_token_head.parameters()]:
            p.normal_(0, 0.5)
    return policy


@pytest.mark.parametrize("target", TARGETS)
def test_zero_action_is_exactly_the_prior(target):
    s = _state()
    dec = StateDecoder(target, cov_residual="spectral")
    prior = computed_specific(target, s, _ctx(s))
    zero = dec.build_state(torch.zeros(2, dec.action_dim(8, 30)), _ctx(s), s)
    for k in prior:
        assert torch.equal(zero[k], prior[k]), k


def test_action_size_does_not_depend_on_the_rank():
    for rank in (1, 4, 8):
        dec = StateDecoder("CMAES", cov_rank=rank, cov_residual="spectral")
        assert dec.segment_names() == ["pd", "cov_eig", "cov_diag", "scalar"]
        assert dec.action_dim(5, 12) == (3 + 2) * 5 + 2


def test_along_the_axes_it_scales_eigenvalues_and_keeps_eigenvectors():
    cov = _cov()
    a = torch.linspace(-1.0, 1.0, 6, dtype=torch.float64).expand(2, 6)
    frame = EigenFrame.of(cov)
    out = apply_spectral(cov, torch.stack([a, torch.zeros_like(a)], -1), frame)
    diag = frame.vectors.transpose(-2, -1) @ out @ frame.vectors
    want = torch.diag_embed(torch.linalg.eigvalsh(cov) * a.exp())
    assert torch.allclose(diag, want, atol=1e-10)


def test_the_coordinate_part_rotates_and_stays_positive_definite():
    cov = _cov()
    act = torch.zeros(2, 6, 2, dtype=torch.float64)
    act[..., 1] = torch.linspace(-2, 2, 6)
    frame = EigenFrame.of(cov)
    out = apply_spectral(cov, act, frame)
    diag = frame.vectors.transpose(-2, -1) @ out @ frame.vectors
    assert (diag - torch.diag_embed(torch.diagonal(diag, dim1=-2, dim2=-1))).abs().max() > 0.1
    assert torch.linalg.eigvalsh(apply_spectral(cov, 50 * act, frame)).min() > 0


def test_tied_axes_do_not_depend_on_the_basis():
    """A rank-2 covariance: any basis of its empty directions gives the same tokens and
    the same change."""
    D = 6
    g = torch.Generator().manual_seed(2)
    q, _ = torch.linalg.qr(torch.randn(1, D, D, generator=g, dtype=torch.float64))
    val = torch.tensor([0, 0, 0, 0, 1.0, 3.0], dtype=torch.float64)
    frame = EigenFrame.of((q * val) @ q.transpose(-2, -1))
    assert frame.size[0].tolist() == [4, 4, 4, 4, 1, 1]
    turn, _ = torch.linalg.qr(torch.randn(4, 4, generator=g, dtype=torch.float64))
    vectors = frame.vectors.clone()
    vectors[..., :4] = vectors[..., :4] @ turn
    vectors[..., 5] *= -1
    other = EigenFrame(vectors, frame.log_var, frame.share, frame.size)
    tokens = torch.randn(1, D, 3, generator=g, dtype=torch.float64)
    along = torch.randn(1, D, generator=g, dtype=torch.float64)
    assert torch.allclose(frame.tokens(tokens), other.tokens(tokens))
    assert torch.allclose(frame.symmetric(along), other.symmetric(along))


@pytest.mark.parametrize("D", [10, 20])
def test_the_point_estimate_has_one_tie_of_empty_directions(D):
    frame = PRIORS["CMAES"].frame(_state(N=100, D=D))
    n_parents = (4 + int(3 * math.log(D))) // 2
    assert (frame.size.max(-1).values == D - n_parents).all()
    assert (frame.size[:, -n_parents:] == 1).all()


@pytest.mark.parametrize("target", TARGETS)
def test_translation_and_std_permute_with_the_coordinates(target):
    policy, s = _policy(target), _state(B=1)
    p = torch.randperm(8, generator=torch.Generator().manual_seed(3))
    sp = CanonicalState(
        "MADDE",
        s.positions[..., p],
        s.values,
        s.best_x[..., p],
        s.best_y,
        {"archive": s.specific["archive"][..., p]},
    )
    field = TARGETS[target]
    with torch.no_grad():
        cov = policy.translator.translate(s, _ctx(s)).specific[field]
        cov_p = policy.translator.translate(sp, _ctx(sp)).specific[field]
        std = policy.action_std(policy.translator.encode(s, _ctx(s)), s.n)[0]
        std_p = policy.action_std(policy.translator.encode(sp, _ctx(sp)), s.n)[0]
    prior = computed_specific(target, s, _ctx(s))[field]
    assert not torch.allclose(cov, prior, rtol=1e-2)
    assert torch.allclose(cov[:, p][:, :, p], cov_p, rtol=1e-3, atol=1e-4)
    start = policy.translator.decoder._n_shift * 8
    eig, diag = slice(start, start + 8), slice(start + 8, start + 16)
    assert torch.allclose(std[eig], std_p[eig], atol=1e-4)
    assert torch.allclose(std[diag][p], std_p[diag], atol=1e-4)


def test_log_probs_match_between_rollout_and_batched_update():
    policy = _policy()
    states = [_state(B=1, N=100, D=20, seed=i).index(0) for i in range(3)]
    dists = []
    with torch.no_grad():
        for s in states:
            one = collate([s])
            dists.append(policy._distribution(one, _ctx(one)))
        actions = torch.stack([d.mean + d.stddev for d in dists])  # (S, 1, A)
        got, _ = policy.log_prob_entropy(states, actions)
    want = torch.stack([d.log_prob(a).sum(-1) for d, a in zip(dists, actions, strict=True)])
    assert torch.allclose(got, want, atol=1e-2, rtol=1e-4)


def test_only_spectral_has_a_gradient_at_the_zero_action():
    cov, g = _cov(), torch.Generator().manual_seed(4)
    weights = torch.randn(2, 6, 6, generator=g, dtype=torch.float64)

    def grad(change, width):
        x = torch.full((2, 6, width), 1e-6, dtype=torch.float64)
        return float(((change(x) - change(-x)) * weights).sum().abs()) / 2e-6

    frame = EigenFrame.of(cov)
    one = torch.ones(2, dtype=torch.float64)
    assert grad(lambda x: apply_spectral(cov, x, frame), 2) > 1e-2
    for kind in ("widen", "reshape"):
        assert grad(lambda f, k=kind: apply_factor(cov, f, one, k), 4) == 0.0


def test_cov_only_and_checkpoint(tmp_path):
    policy = _policy(cov_only=True)
    dec = policy.translator.decoder
    assert dec.segment_names() == ["cov_eig", "cov_diag"]
    path = tmp_path / "m.pt"
    torch.save(make_checkpoint(policy, {}), path)
    translator, s = load_translator(str(path)), _state()
    prior = computed_specific("CMAES", s, _ctx(s))
    with torch.no_grad():
        got = translator.translate(s, _ctx(s)).specific
        want = policy.translator.translate(s, _ctx(s)).specific
    for k in prior:
        assert torch.equal(got[k], want[k]), k
        assert torch.equal(got[k], prior[k]) == (k != "sigma_cov"), k


def test_targets_without_a_covariance_ignore_it():
    for target in ("UMDA", "BOBYQA", "MADDE"):
        plain, spectral = StateDecoder(target), StateDecoder(target, cov_residual="spectral")
        assert plain.layout(5, 12) == spectral.layout(5, 12)
