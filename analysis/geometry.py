"""Decoded CMA-ES geometry of a canonical state (compute only; the figures that
read these columns live in ``plot_geometry.py``)."""

from __future__ import annotations

import numpy as np


def cmaes_geometry(state, *, swarm_x=None, prior_cov=None) -> dict:
    """Decoded CMA-ES geometry of a canonical state (``sigma_cov`` = Sigma =
    sigma^2 C, plus ``mean`` and the evolution paths ``p_c`` / ``p_s``).

    Returns step scale, anisotropy, the sorted eigenvalues of the *shape* C
    (det(C)=1), the principal-axis orientation vs the source swarm and vs the
    prior, the mean offset from the incumbent (in sigmas), and the path norms."""
    sig = state.specific.get("sigma_cov")
    if sig is None:
        return {}
    cov = np.asarray(sig.detach().cpu().numpy(), dtype=float)
    cov = 0.5 * (cov + cov.T)
    w, V = np.linalg.eigh(cov)
    w = np.clip(w, 1e-24, None)
    step = float(np.exp(0.5 * np.mean(np.log(w))))  # det(Sigma)^(1/2D)
    out = {
        "step_scale": step,
        "condition": float(np.sqrt(w.max() / w.min())),
        "c_eig": sorted((w / step**2).tolist(), reverse=True),  # eigenvalues of C
    }
    top = V[:, int(np.argmax(w))]
    pc = state.specific.get("p_c")
    ps = state.specific.get("p_s")
    if pc is not None:
        out["pc_norm"] = float(np.linalg.norm(pc.detach().cpu().numpy()))
    if ps is not None:
        out["ps_norm"] = float(np.linalg.norm(ps.detach().cpu().numpy()))
    mean = state.specific.get("mean")
    if mean is not None:
        m = np.asarray(mean.detach().cpu().numpy(), dtype=float).ravel()
        inc = np.asarray(state.best_x.detach().cpu().numpy(), dtype=float).ravel()
        out["mean_shift"] = float(np.linalg.norm(m - inc) / max(step, 1e-12))
    if swarm_x is not None and np.ndim(swarm_x) == 2 and len(swarm_x) > 1:
        Xc = swarm_x - swarm_x.mean(0)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        out["orient_cos_swarm"] = float(abs(np.dot(top, Vt[0])))
    if prior_cov is not None:
        wp, Vp = np.linalg.eigh(0.5 * (prior_cov + prior_cov.T))
        out["orient_cos_prior"] = float(abs(np.dot(top, Vp[:, int(np.argmax(wp))])))
    return out
