"""Encoder latent ``g`` and the monotone-warp invariance probe (compute only;
the latent figures and the probe/OOD report live in ``plot_latent.py``)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from algorithm_translation.analysis.geometry import cmaes_geometry
from algorithm_translation.evaluation.heldout import translate_with_action
from algorithm_translation.models.norm import NormContext
from algorithm_translation.state.canonical import CanonicalState, collate


def encode_g(translator, state) -> np.ndarray:
    """The encoder's global latent vector g (R^H) for a canonical source state."""
    batch = collate([state])
    ctx = NormContext.from_shared(batch.positions, batch.values)
    with torch.no_grad():
        lat = translator.encode(batch, ctx)
    return lat.global_vec[0].cpu().numpy()


@lru_cache(maxsize=1024)
def psi_grid(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``(t, psi(t))`` for a random strictly increasing ``psi`` with ``psi(0)=0`` and
    ``psi(1)=1``: the normalized integral of ``exp`` of a cubic spline through 5-8
    N(0, 1) knots (arXiv:2611.20440, Eq. 9)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xB0B]))
    k = int(rng.integers(4, 8))
    spline = CubicSpline(np.arange(k + 1) / k, rng.normal(size=k + 1), bc_type="not-a-knot")
    t = np.linspace(0.0, 1.0, 2049)
    dens = np.exp(spline(t))
    cdf = np.concatenate(([0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]))))
    return t, cdf / cdf[-1]


def warp_values(state, seed: int):
    """A copy of ``state`` with its objective VALUE channel pushed through a
    random strictly-increasing map (``psi_grid``, min-max normalized over the
    state's own values). Positions and specifics are untouched: this isolates the
    encoder's sensitivity to monotone rescaling of fitness. NB only the shared
    value channel (+ best_y) is warped, not any value-like specific/aux field.
    Points the source never evaluated (inf: a switch inside its first
    population) stay inf, and the range comes from the finite values only."""
    y = state.values.cpu().numpy().astype(float)
    by = float(state.best_y)
    known = np.append(y, by)
    known = known[np.isfinite(known)]
    lo = float(known.min()) if known.size else 0.0
    span = (float(known.max()) - lo if known.size else 0.0) or 1.0
    tg, pg = psi_grid(int(seed))

    def w(val):
        val = np.asarray(val, dtype=float)
        warped = lo + span * np.interp(np.clip((val - lo) / span, 0, 1), tg, pg)
        return np.where(np.isfinite(val), warped, val)

    return CanonicalState(
        state.algo,
        state.positions,
        torch.as_tensor(w(y), dtype=state.values.dtype),
        state.best_x,
        torch.as_tensor(float(w(by)), dtype=state.values.dtype),
        state.specific,
        state.aux,
    )


def warp_invariance(translator, src_state, n_handoff, seg_seed, g0, cond0, warp_seeds):
    """Median relative change in the latent g, and in the decoded CMA-ES
    condition number, when the source state's value channel is monotonically
    warped. Small = the representation/behaviour ignore the value scale."""
    dg, dcond = [], []
    for s in warp_seeds:
        ws = warp_values(src_state, s)
        dg.append(np.linalg.norm(encode_g(translator, ws) - g0) / (np.linalg.norm(g0) + 1e-9))
        if translator.algo_b == "CMAES" and np.isfinite(cond0):
            st, _ = translate_with_action(
                translator, ws, n_handoff, np.random.default_rng(seg_seed)
            )
            c = cmaes_geometry(st).get("condition", float("nan"))
            if np.isfinite(c):
                dcond.append(abs(c - cond0) / (cond0 + 1e-9))
    return (
        float(np.median(dg)) if dg else float("nan"),
        float(np.median(dcond)) if dcond else float("nan"),
    )
