"""The per-state normalization statistics."""

import torch

from algorithm_translation.models import Translator
from algorithm_translation.models.norm import _CLIP, NormContext
from algorithm_translation.state.canonical import CanonicalState
from algorithm_translation.state.schema import Struct


def test_value_stats_ignore_unevaluated_points():
    """All finite: the same mean and (unbiased) std as before. With infinite
    values: the statistics of the finite ones, and an infinite value clips to
    the top of the band instead of making the context NaN."""
    g = torch.Generator().manual_seed(0)
    pos, vals = torch.randn(3, 8, 4, generator=g), torch.randn(3, 8, generator=g)
    ctx = NormContext.from_shared(pos, vals)
    assert torch.allclose(ctx.val_mean, vals.mean(-1))
    assert torch.allclose(ctx.val_std, vals.std(-1))

    with_inf = vals.clone()
    with_inf[0, :3] = float("inf")
    with_inf[1, :7] = float("inf")  # one finite value: no spread
    with_inf[2, :] = float("inf")  # nothing evaluated
    ctx = NormContext.from_shared(pos, with_inf)
    assert torch.isfinite(ctx.val_mean).all() and torch.isfinite(ctx.val_std).all()
    assert torch.allclose(ctx.val_mean[0], vals[0, 3:].mean())
    assert torch.allclose(ctx.val_std[0], vals[0, 3:].std())
    assert torch.allclose(ctx.val_mean[1], vals[1, 7])
    assert ctx.val_std[1] > 0 and ctx.val_mean[2] == 0
    norm = ctx.normalize(with_inf, Struct.PER_PARTICLE, False)
    assert (norm[0, :3] == _CLIP).all() and torch.isfinite(norm).all()


def test_converged_population_keeps_the_latent_bounded():
    """A converged population (near-identical values -> val_std at its 1e-6 floor)
    must not blow up the encoder's best_y feature."""
    D, N = 4, 10
    A = torch.randn(1, D, D)
    s = CanonicalState(
        "CMAES",
        torch.randn(1, N, D) * 1e-3,
        torch.full((1, N), 100.0) + torch.randn(1, N) * 1e-7,  # ~identical values
        torch.zeros(1, D),
        torch.tensor([99.9]),
        {
            "mean": torch.randn(1, D) * 1e-3,
            "sigma_cov": (A @ A.transpose(-2, -1) + torch.eye(D)) * 1e-6,
            "p_c": torch.randn(1, D),
            "p_s": torch.randn(1, D),
        },
    )
    ctx = NormContext.from_state(s)
    # The unbounded feature was best_y_std; it is now clamped to the shared band.
    best_y_std = (s.best_y - ctx.val_mean) / ctx.val_std
    assert best_y_std.abs().item() > 1e4  # the raw ratio really is pathological
    assert (best_y_std.clamp(-_CLIP, _CLIP)).abs().item() == _CLIP  # ...but clamped

    torch.manual_seed(0)
    translator = Translator("CMAES", "SPSO", hidden=32, n_layers=1).eval()
    with torch.no_grad():
        z = translator.encode(s, ctx)
    assert torch.isfinite(z.global_vec).all()
    assert z.global_vec.abs().max() < 100.0
