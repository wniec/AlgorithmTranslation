"""Conversion between an optimizer's native warm-start dict and a typed,
tensor-based ``CanonicalState``.

``CanonicalState`` is the common currency the neural translator operates on. It
separates the shared population (positions / values / best) from the
algorithm-specific fields declared in ``algorithm_translation/state/schema.py``. Tensors are
float64 in *raw* units, so what is handed over is exactly what the source had: in
float32 a value next to a large objective offset would round past the optimum. The
model normalizes its inputs and only then drops to its own precision
(``NormContext.normalize``).

A single state has no batch dimension: ``positions`` is ``(N, D)``,
``best_x`` is ``(D,)``, scalars are 0-dim. Batched states (built by ``collate``)
carry a leading batch dimension and are handled transparently by the
shape-agnostic ``n`` / ``d`` properties.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from algorithm_translation.state.schema import Struct, get_spec


@dataclass
class CanonicalState:
    algo: str
    positions: Tensor  # (..., N, D)
    values: Tensor  # (..., N)
    best_x: Tensor  # (..., D)
    best_y: Tensor  # (...,)
    specific: dict[str, Tensor]
    # Side data that is neither translated nor serialized back to the optimizer
    # (a swarm's ``pbest_y``, which ranks its personal bests).
    aux: dict[str, Tensor] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.positions.shape[-2]

    @property
    def d(self) -> int:
        return self.positions.shape[-1]

    @property
    def device(self) -> torch.device:
        return self.positions.device

    def to(self, device) -> CanonicalState:
        return CanonicalState(
            algo=self.algo,
            positions=self.positions.to(device),
            values=self.values.to(device),
            best_x=self.best_x.to(device),
            best_y=self.best_y.to(device),
            specific={k: v.to(device) for k, v in self.specific.items()},
            aux={k: v.to(device) for k, v in self.aux.items()},
        )

    def index(self, i: int) -> CanonicalState:
        """Select one sample from a batched state, returning an un-batched state."""
        return CanonicalState(
            algo=self.algo,
            positions=self.positions[i],
            values=self.values[i],
            best_x=self.best_x[i],
            best_y=self.best_y[i],
            specific={k: v[i] for k, v in self.specific.items()},
            aux={k: v[i] for k, v in self.aux.items()},
        )


# The source's best evaluated points for the hand-off (``augment_native`` with
# ``pool_size``): when the target's population is larger than the source's, it
# is filled with these real evaluations rather than synthesized points
# (``resample_population``). Native-only: never part of a CanonicalState.
POOL_X, POOL_Y = "pool_x", "pool_y"


def _point_key(x) -> bytes:
    return np.asarray(x, dtype=np.float64).tobytes()


def best_evaluated(x_history, y_history, d: int, k: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The best ``k`` *distinct* evaluated points (positions (<=k, D), values),
    best first; fewer when fewer were evaluated. None without a finite one."""
    if not len(y_history) or k < 1:
        return None
    x = np.asarray(x_history, dtype=float).reshape(-1, d)
    y = np.asarray(y_history, dtype=float).reshape(-1)
    finite = np.flatnonzero(np.isfinite(y))
    seen, rows = set(), []
    for i in finite[np.argsort(y[finite], kind="stable")]:
        key = _point_key(x[i])
        if key not in seen:
            seen.add(key)
            rows.append(i)
            if len(rows) == k:
                break
    if not rows:
        return None
    return x[rows], y[rows]


def native_pool(native: dict | None) -> tuple[np.ndarray, np.ndarray] | None:
    """The hand-off pool a native state carries (``POOL_X`` / ``POOL_Y``)."""
    if not native or native.get(POOL_X) is None or native.get(POOL_Y) is None:
        return None
    return native[POOL_X], native[POOL_Y]


def new_pool_points(positions, pool) -> tuple[np.ndarray, np.ndarray]:
    """The pool's points not already in ``positions`` (best first, as stored)."""
    if pool is None:
        return np.empty((0, np.shape(positions)[-1])), np.empty(0)
    px = np.asarray(pool[0], dtype=float)
    py = np.asarray(pool[1], dtype=float).reshape(-1)
    have = {_point_key(p) for p in np.asarray(positions)}
    new = [i for i in range(len(py)) if _point_key(px[i]) not in have]
    return px[new].reshape(-1, px.shape[-1]), py[new]


def _as_tensor(x, device, dtype=torch.float64) -> Tensor:
    if isinstance(x, Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


# --------------------------------------------------------------------------- #
# native dict  ->  CanonicalState                                              #
# --------------------------------------------------------------------------- #


def augment_native(opt, dim: int, pool_size: int | None = None) -> dict:
    """Snapshot an optimizer's native warm-start dict, plus the attributes
    canonical conversion needs (``sigma``, ``best_x`` / ``best_y``). The result
    is exactly the ``native`` dict ``to_canonical`` consumes.

    ``pool_size``: the population the next optimizer takes
    (``runs.handoff_pool_size``). When it exceeds the current population, the
    best that many distinct points ever evaluated are kept as ``POOL_X`` /
    ``POOL_Y``, to fill the larger population with (``resample_population``)."""
    native = {
        k: (np.copy(v) if isinstance(v, np.ndarray) else v)
        for k, v in opt.get_data().items()
        if v is not None
    }
    native["sigma"] = getattr(opt, "sigma", None)
    x = native.get("x")
    if pool_size is not None and (x is None or pool_size > len(x)):
        pool = best_evaluated(opt.x_history, opt.y_history, dim, pool_size)
        if pool is not None:
            native[POOL_X], native[POOL_Y] = pool
    native["best_x"] = (
        np.copy(opt.best_so_far_x) if opt.best_so_far_x is not None else np.zeros(dim)
    )
    native["best_y"] = float(opt.best_so_far_y)
    return native


def has_full_state(algo: str, native: dict) -> bool:
    """A state is usable only if every native key the spec needs is present."""
    required = ["x", "y"] + [f.native_key for f in get_spec(algo).specific]
    return all(native.get(k) is not None for k in required)


def to_canonical(algo: str, native: dict, device="cpu") -> CanonicalState:
    """Build a ``CanonicalState`` from an augmented native warm-start dict.

    ``native`` must contain the shared keys (``x``, ``y``, ``best_x``,
    ``best_y``) plus the optimizer's specific native keys (e.g. ``v`` / ``cm`` /
    ``sigma``). ``augment_native`` produces exactly such a dict.
    """
    spec = get_spec(algo)
    if spec.to_canonical is not None:
        native = spec.to_canonical(native)

    def _get(native_key: str):
        if native_key not in native or native[native_key] is None:
            raise ValueError(
                f"{algo}: missing native field {native_key!r} required by canonical state"
            )
        return native[native_key]

    positions = _as_tensor(_get("x"), device)
    values = _as_tensor(_get("y"), device).reshape(-1)
    best_x = _as_tensor(_get("best_x"), device).reshape(-1)
    best_y = _as_tensor(_get("best_y"), device).reshape(())

    D = positions.shape[-1]
    specific: dict[str, Tensor] = {}
    for f in spec.specific:
        raw = _get(f.native_key)
        t = _as_tensor(raw, device)
        if f.struct is Struct.SCALAR:
            t = t.reshape(())
        elif f.struct in (Struct.PER_PARTICLE, Struct.PER_DIM):
            t = t.reshape(-1)
        elif f.struct is Struct.POINT_SET:
            t = t.reshape(-1, D)
        specific[f.name] = t

    # A swarm's personal-best values rank its personal bests
    # (``models/prior/cmaes.py``).
    aux: dict[str, Tensor] = {}
    if "pbest_x" in specific and native.get("p_y") is not None:
        pbest_y = _as_tensor(native["p_y"], device).reshape(-1)
        if pbest_y.shape[0] == specific["pbest_x"].shape[0]:
            aux["pbest_y"] = pbest_y

    return CanonicalState(algo, positions, values, best_x, best_y, specific, aux)


def resample_population(
    state: CanonicalState,
    n_target: int,
    rng: np.random.Generator,
    pool: tuple[np.ndarray, np.ndarray] | None = None,
) -> CanonicalState:
    """Resize an *un-batched* state's population to exactly ``n_target`` rows.

    Downsampling keeps the best ``n_target`` individuals by ``values`` —
    mirrors the truncation every optimizer's own ``set_data``/``initialize``
    already performs internally.

    Upsampling with a ``pool`` (the source's best evaluated points,
    ``native_pool``) hands over the best ``n_target`` distinct points of the
    population and the pool together: real evaluations, not synthesized ones.
    A pool point's per-individual fields are copied from a random population
    row. Whatever the pool cannot fill, and every extra row without a pool, is
    synthesized by resampling rows with replacement and jittering their
    positions (scaled to the population's own spread); the synthesized rows'
    ``values`` and any per-individual specific field are copied from their
    parent row unchanged — no objective-function evaluation happens here, so
    such a row is a warm-start seed, not a ground-truth fitness.

    Only fields that scale with population size (shared ``positions``/
    ``values`` plus any ``Struct.PER_PARTICLE_PER_DIM``/``PER_PARTICLE``
    specific field, e.g. PSO's ``velocity``/``pbest_x``) are resampled;
    per-distribution fields (``best_x``, ``best_y``, CMA-ES's mean/covariance,
    MadDE's archive) pass through unchanged.
    """
    if state.positions.dim() != 2:
        raise ValueError("resample_population expects a single un-batched state")
    n = state.n
    if n_target == n:
        return state

    per_row = {
        f.name
        for f in get_spec(state.algo).specific
        if f.struct in (Struct.PER_PARTICLE_PER_DIM, Struct.PER_PARTICLE)
    }
    device = state.positions.device

    n_keep, n_pool = n, 0
    if n_target < n:
        idx = torch.argsort(state.values)[:n_target]
        n_keep = n_target
    else:
        keep = torch.arange(n, device=device)
        px, py = new_pool_points(state.positions.detach().cpu().numpy(), pool)
        if len(py):
            # The best n_target of population + pool (as many as there are).
            cand_y = torch.cat(
                [state.values, torch.as_tensor(py, dtype=state.values.dtype, device=device)]
            )
            order = torch.argsort(cand_y, stable=True)[: min(n_target, n + len(py))]
            keep = order[order < n].to(device)
            take = (order[order >= n] - n).cpu().numpy()
            px, py = px[take], py[take]
        n_keep, n_pool = len(keep), len(py)
        # Parents for the pool rows' per-individual fields and for the
        # synthesized rows.
        extra = n_target - n_keep
        extra_idx = torch.as_tensor(rng.integers(0, n, size=extra), dtype=torch.long, device=device)
        idx = torch.cat([keep, extra_idx])

    positions = state.positions[idx].clone()
    values = state.values[idx].clone()
    specific = {
        name: (val[idx] if name in per_row else val) for name, val in state.specific.items()
    }

    if n_pool:
        rows = slice(n_keep, n_keep + n_pool)
        positions[rows] = torch.as_tensor(px, dtype=positions.dtype, device=device)
        values[rows] = torch.as_tensor(py, dtype=values.dtype, device=device)
    n_synth = n_target - n_keep - n_pool
    if n_synth > 0:
        std = state.positions.std(dim=0, keepdim=True).clamp_min(1e-6)
        noise = torch.as_tensor(
            rng.normal(size=(n_synth, state.d)),
            dtype=positions.dtype,
            device=device,
        )
        positions[n_target - n_synth :] = positions[n_target - n_synth :] + 0.1 * std * noise

    aux = {name: val[idx] for name, val in state.aux.items()}
    return CanonicalState(state.algo, positions, values, state.best_x, state.best_y, specific, aux)


# --------------------------------------------------------------------------- #
# CanonicalState  ->  native dict (for set_data)                               #
# --------------------------------------------------------------------------- #


def from_canonical(state: CanonicalState) -> dict:
    """Serialize a (single, un-batched) ``CanonicalState`` into a numpy dict
    accepted by the target optimizer's ``set_data(**dict)``.

    The spec's ``from_canonical`` hook (CMA-ES: splitting ``Sigma`` into
    ``sigma`` and ``C``) runs last.
    """
    if state.positions.dim() != 2:
        raise ValueError("from_canonical expects a single un-batched state")

    spec = get_spec(state.algo)

    def _np(t: Tensor) -> np.ndarray:
        return t.detach().cpu().numpy().astype(np.float64)

    native: dict = {
        "x": _np(state.positions),
        "y": _np(state.values),
        "best_x": _np(state.best_x),
        "best_y": float(state.best_y),
    }

    for f in spec.specific:
        val = state.specific[f.name]
        if f.struct is Struct.SCALAR:
            native[f.native_key] = float(val)
        else:
            native[f.native_key] = _np(val)

    if spec.from_canonical is not None:
        native = spec.from_canonical(native)
    return native


def warm_start_optimizer(opt, native: dict) -> None:
    """Warm-start a freshly constructed optimizer from a native state dict."""
    opt.set_data(**native)


def collate(states: list[CanonicalState]) -> CanonicalState:
    """Stack single states (same algo, D, N) into one batched CanonicalState.

    Different problem dimension ``D`` or population size ``N`` cannot be stacked
    into one tensor, so all ``states`` must share ``(algo, D, N)``.
    """
    algo = states[0].algo
    return CanonicalState(
        algo=algo,
        positions=torch.stack([s.positions for s in states]),
        values=torch.stack([s.values for s in states]),
        best_x=torch.stack([s.best_x for s in states]),
        best_y=torch.stack([s.best_y for s in states]),
        specific={k: torch.stack([s.specific[k] for s in states]) for k in states[0].specific},
        aux={k: torch.stack([s.aux[k] for s in states]) for k in states[0].aux},
    )
