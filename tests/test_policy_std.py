"""Population-conditioned, coordinate-equivariant exploration std.

The policy's per-coordinate std is a learnable per-segment base plus a bounded
residual read from the encoder latent: per dimension-token for the D-indexed
segments, one global value for scalar segments. These tests pin the three
properties that matter — backward-compatible init, genuine per-dimension
adaptivity, and coordinate-permutation equivariance."""

import math

import torch

from algorithm_translation.models.norm import NormContext
from algorithm_translation.rl.policy import TranslationPolicy
from algorithm_translation.state.canonical import CanonicalState


def _state(algo, B=1, N=8, D=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos, vals = torch.randn(B, N, D, generator=g), torch.randn(B, N, generator=g)
    bx, by = torch.randn(B, D, generator=g), torch.randn(B, generator=g)
    A = torch.randn(B, D, D, generator=g)
    if algo == "BOBYQA":
        spec = {
            "grad": torch.randn(B, D, generator=g),
            "hessian": A @ A.transpose(-2, -1) + torch.eye(D),
            "radius": torch.rand(B, generator=g) + 0.5,
        }
    elif algo == "CMAES":
        spec = {
            "mean": torch.randn(B, D, generator=g),
            "sigma_cov": A @ A.transpose(-2, -1) + torch.eye(D),
            "p_c": torch.randn(B, D, generator=g),
            "p_s": torch.randn(B, D, generator=g),
        }
    else:  # PSO
        spec = {
            "velocity": torch.randn(B, N, D, generator=g),
            "pbest_x": torch.randn(B, N, D, generator=g),
        }
    return CanonicalState(algo, pos, vals, bx, by, spec)


def _ctx(s):
    return NormContext.from_shared(s.positions, s.values)


def test_std_shape_and_finite_all_targets():
    """Runs for every segment kind: ppd (PSO), prior residuals pd+cov_L+scalar
    (BOBYQA, CMAES), set (MADDE)."""
    for a, b in (("PSO", "BOBYQA"), ("CMAES", "PSO"), ("PSO", "CMAES"), ("PSO", "MADDE")):
        policy = TranslationPolicy(a, b, hidden=32, n_layers=1).eval()
        s = _state(a)
        std = policy.action_std(policy.translator.encode(s, _ctx(s)), s.n)
        assert std.shape == (1, policy.translator.decoder.action_dim(s.d, s.n))
        assert torch.isfinite(std).all()
        assert (std > 0).all()


def test_std_matches_base_at_init():
    """Zero-init std heads => std is state-independent and equals exp(base) per
    segment, i.e. identical to the pre-adaptive per-segment behaviour."""
    policy = TranslationPolicy("PSO", "BOBYQA", hidden=32, n_layers=1).eval()
    s = _state("PSO")
    z = policy.translator.encode(s, _ctx(s))
    dec = policy.translator.decoder
    std = policy.action_std(z, s.n)
    sizes = torch.tensor([math.prod(shape) for _, shape in dec.layout(s.d, s.n)])
    expected = policy.log_std.repeat_interleave(sizes).exp().unsqueeze(0)
    assert torch.allclose(std, expected, atol=1e-6)


def test_std_becomes_per_dimension_after_head_learns():
    """Once the token head is non-trivial, a D-indexed segment's std varies
    across dimensions (not one flat value per segment)."""
    policy = TranslationPolicy("PSO", "BOBYQA", hidden=32, n_layers=1).eval()
    with torch.no_grad():
        policy.std_token_head.weight.normal_(0, 0.5)
        policy.std_token_head.bias.normal_(0, 0.5)
    s = _state("PSO")
    z = policy.translator.encode(s, _ctx(s))
    std = policy.action_std(z, s.n)
    grad_seg = std[0, : s.d]  # first segment is grad, one coord per dimension
    assert grad_seg.std() > 1e-4  # genuinely varies across dimensions


def test_std_is_coordinate_permutation_equivariant():
    """Permuting the coordinate axes of the source state permutes the per-
    dimension std identically — the policy stays coordinate-equivariant."""
    policy = TranslationPolicy("PSO", "BOBYQA", hidden=32, n_layers=1).eval()
    with torch.no_grad():  # give the residual head real, non-zero structure
        policy.std_token_head.weight.normal_(0, 0.7)
        policy.std_token_head.bias.normal_(0, 0.3)

    s = _state("PSO", D=5, seed=1)
    perm = torch.randperm(s.d)
    s_perm = CanonicalState(
        "PSO",
        s.positions[..., perm],
        s.values,
        s.best_x[..., perm],
        s.best_y,
        {k: v[..., perm] for k, v in s.specific.items()},
    )
    with torch.no_grad():
        std = policy.action_std(policy.translator.encode(s, _ctx(s)), s.n)
        std_perm = policy.action_std(policy.translator.encode(s_perm, _ctx(s_perm)), s.n)

    D = s.d
    # grad segment: one std per dimension -> should permute with the coords.
    assert torch.allclose(std[0, :D][perm], std_perm[0, :D], atol=1e-4)
    # cov_L segment (the Hessian factor, D x rank): its rows permute too.
    dec = policy.translator.decoder
    sizes = [math.prod(shape) for _, shape in dec.layout(D, s.n)]
    off = sum(sizes[: dec.segment_names().index("cov_L")])
    rows = std[0, off : off + D * dec.cov_rank].reshape(D, dec.cov_rank)
    rows_perm = std_perm[0, off : off + D * dec.cov_rank].reshape(D, dec.cov_rank)
    assert torch.allclose(rows[perm], rows_perm, atol=1e-4)
