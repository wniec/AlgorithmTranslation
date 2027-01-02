[← README](../README.md)

# Method

## State

Each optimizer exposes a warm-start state via `get_data()` / `set_data()`. That
state splits into:

- **shared** fields — positions, values, best-so-far — the fixed "circumstances"
  of a switch, carried verbatim and never translated;
- **specific** fields — the algorithm's own machinery, which a translator learns to
  map from the source to the target.

## Optimizers

Translatable optimizers (`algorithm_translation/optimizers/`): **SPSO** (standard
PSO; per-particle velocities + personal bests),
**CMA-ES** (mean + covariance + step-size + evolution paths), **MadDE** (Biswas
et al., CEC 2021 — a self-adaptive DE whose translated field is its **external
archive**, a variable-size *point-set*), and two estimation-of-distribution algorithms: **UMDA** (continuous UMDA_c with
smoothed updates, translating its diagonal Gaussian: mean + per-coordinate std)
and **AMALGAM** (AMaLGaM, Bosman et al. 2008/2013 — a full Gaussian whose
covariance has memory, plus its anticipated mean shift and distribution
multiplier `c_mult`). Plain UMDA_c has no memory (its distribution is a function
of the last population, which is already shared), hence the smoothing.
The archive is a distinct `POINT_SET` field type: the encoder pools it
(set-equivariant). Into MadDE, the computed prior fills its `round(2.3·N)` slots with
copies of the carried population, and the decoder moves and stretches that cloud with
one shift and one log-scale per coordinate (`2·D` numbers). Any pair can be translated.

## Computed warm start (the prior)

CMA-ES's search distribution, the EDAs' distributions and MadDE's archive are **computed**
rather than decoded from scratch (`algorithm_translation/models/prior/`):

- CMA-ES: the mean is CMA-ES's own weighted recombination of the source's best
  points (a swarm's personal bests, otherwise its population), and the
  covariance has the form of its rank-μ update, blended 10% with its isotropic
  part.
- UMDA / AMALGAM: the distribution the EDA itself estimates from the
  handed-over points (maximum likelihood over the best 30% / 35%), with
  `ams_shift = 0` and `c_mult = 1`. Their residuals use two shift columns (mean
  + per-coordinate log-std for UMDA, which can therefore narrow a single
  coordinate; mean + anticipated mean shift for AMaLGaM).
- **Source covariance:** when both the source and the target keep a full search
  covariance, the target's prior is the source's own distribution, not an
  estimate from the points. A field declares this with a role in its `StateSpec`
  (`Role.MEAN`, `Role.COVARIANCE`, optional `Role.COV_SCALE`;
  `models/prior/source.py`), so a new optimizer opts in by tagging its fields.
  Currently that covers CMA-ES (`mean`, `σ²C`) and AMaLGaM (`mean`,
  `c_mult · cov`). Into CMA-ES the covariance is blended only 1% with its
  isotropic part; into AMaLGaM, `c_mult` restarts at 1 with the multiplier
  folded into `cov`. UMDA keeps a diagonal (its `std` is tagged `Role.STD`),
  so from such a source it takes the mean and the per-coordinate marginal
  std, `sqrt(diag(cov))`; from any other source it uses the estimate.

## The learned correction

The decoder head only predicts a residual around the computed state. For CMA-ES it is a
per-coordinate shift of the mean, a low-rank factor added to the covariance
(`--cov-rank`, `F Fᵀ`; `--cov-residual reshape` lets it be narrowed too, and
`--cov-only` leaves everything but the covariance at the prior), two global log-scale
shifts (step size and blend) and the two evolution paths, one more value per coordinate
each: `p_s` in CMA-ES's whitened units and `p_c` in units of `C`'s per-coordinate std (both
paths' stationary scales). Its action therefore has `(3 + rank)·D + 2` numbers. A zero
action reproduces the computed state, whose paths are zero.

### Covariance corrections

![Low-rank corrections of the same computed covariance](images/corrections.png)

The default `widen` adds `τ² F Fᵀ` to the computed covariance, so it can only add
variance. `--cov-residual reshape` decodes `C^½ exp(S) C^½` with
`S = F diag(+1, −1, …) Fᵀ`: its positive columns stretch and its negative columns
narrow, in units of the prior's own spread (rank ≥ 2 to narrow).

## Network

A `Translator` is one direction, `A -> B`: an encoder of A's state and a decoder of
B's. It reuses A's population and only decodes B's specific fields. It is trained
with reinforcement learning ([GRPO](training.md#grpo)) on the downstream optimization reward.

The network is **set-equivariant**: permutation-invariant over particles
(DeepSets pooling) and permutation-equivariant over coordinate axes (attention
over per-dimension tokens with a covariance-derived bias). One model spans all
problem dimensions `D` and population sizes `N`. A decoded covariance is
PSD by construction.

### What the encoder sees

The encoder sees the source's state at the switch: its current population, its own
memory (archive, personal bests, covariance, ...) and the best point so far.
