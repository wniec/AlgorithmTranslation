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

Translatable optimizers (`algorithm_translation/optimizers/`): **PSO** (alias
`SPSO`; per-particle velocities + personal bests),
**CMA-ES** (mean + covariance + step-size + evolution paths), **MadDE** (Biswas
et al., CEC 2021 — a self-adaptive DE whose translated field is its **external
archive**, a variable-size *point-set*), and **BOBYQA** (a model-based trust
region, translating its quadratic model's gradient/Hessian and its radius), and
two estimation-of-distribution algorithms: **UMDA** (continuous UMDA_c with
smoothed updates, translating its diagonal Gaussian: mean + per-coordinate std)
and **AMALGAM** (AMaLGaM, Bosman et al. 2008/2013 — a full Gaussian whose
covariance has memory, plus its anticipated mean shift and distribution
multiplier `c_mult`). Plain UMDA_c has no memory (its distribution is a function
of the last population, which is already shared), hence the smoothing.
**LBFGS** is a plain derivative-free L-BFGS (forward-difference gradients,
two-loop recursion, Armijo backtracking, a step-length cap). Its memory
represents a quadratic model, so it translates BOBYQA's fields: the gradient at
the current point, the Hessian approximation `B = H⁻¹` (loaded back into the
memory exactly, with `|λ|` so saddles still give descent) and the step cap as
`radius`. Its shared population is the last `N` evaluated points.
The archive is a distinct `POINT_SET` field type: the encoder pools it
(set-equivariant). Into MadDE, the computed prior fills its `round(2.3·N)` slots with
copies of the carried population, and the decoder moves and stretches that cloud with
one shift and one log-scale per coordinate (`2·D` numbers). Any pair can be translated.

## Computed warm start (the prior)

CMA-ES's search distribution, BOBYQA's quadratic model and the EDAs'
distributions are **computed**
rather than decoded from scratch (`algorithm_translation/models/prior/`):

- CMA-ES: the mean is CMA-ES's own weighted recombination of the source's best
  points (a swarm's personal bests, otherwise its population), and the
  covariance has the form of its rank-μ update, blended 10% with its isotropic
  part.
- BOBYQA: the quadratic model BOBYQA itself fits to the handed-over positions
  and values (minimum-norm interpolation, centred on the best point), so it is
  the same whichever optimizer produced them; the radius is the population's
  mean per-coordinate std. BOBYQA refits its model to the points on start-up,
  which would erase any residual the points determine, so the decoded
  gradient/Hessian residual is projected onto the null space of the design
  matrix first: what the network outputs is what BOBYQA runs with. With a full
  quadratic's worth of points (`N ≥ 1 + 2D + D(D−1)/2`, e.g. D ≤ 3 at N = 12)
  that space is empty and only the radius is learned. L-BFGS uses the same
  prior, since it translates the same fields, but its action is just two
  global log-scales (Hessian scale and step cap): it re-measures the gradient
  after its first step and replaces its memory, so per-coordinate residuals
  barely reach the reward.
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

For CMA-ES and BOBYQA (L-BFGS: only the two log-scales), the decoder head only predicts a residual around the computed state: a
per-coordinate shift (mean / gradient), a low-rank factor added to the
matrix (`--cov-rank`; PSD `F Fᵀ` for the covariance, signed `F·diag(+1, −1, …)·Fᵀ`
for the Hessian, which may be indefinite, so it needs rank ≥ 2 to remove
curvature; `--cov-residual reshape` lets a covariance be narrowed too,
`--cov-residual spectral` replaces the factor, see [below](#spectral-covariance-correction), and
`--cov-only` leaves everything but the covariance at the prior) and two global log-scale shifts (step size and blend /
curvature scale and radius), i.e. `(1 + rank)·D + 2` numbers. For CMA-ES it
also sets the two evolution paths, one more value per coordinate each: `p_s` in
CMA-ES's whitened units and `p_c` in units of `C`'s per-coordinate std (both
paths' stationary scales), so its action has `(3 + rank)·D + 2` numbers. A zero
action reproduces the computed state, whose paths are zero.

### Spectral covariance correction

![Low-rank and spectral corrections of the same computed covariance](images/corrections.png)

`--cov-residual spectral` (CMA-ES, AMaLGaM) decomposes the prior's covariance
`C = U Λ Uᵀ` and decodes `C^½ exp(S) C^½` with `S = U diag(a) Uᵀ + diag(m)`: `a`
stretches or narrows each principal axis and `m` each coordinate, which also rotates
the axes. That is `2·D` numbers whatever `--cov-rank` is. Unlike `F Fᵀ`, which is the
same for `F` and `−F` and so gives the mean of `F` no expected gradient at
`F = 0`, close to where training starts, `S` is linear in the action. Axes with equal
variance (the empty directions of an estimate from few points) share one value of `a`.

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

By default the encoder sees only the source's state at the switch: its current
population, its own memory (archive, personal bests, covariance, ...) and the
best point so far. With `--use-history` it also reads the best
`10·D` points the source evaluated before the switch, as one more point set
(coordinates and values, pooled like the archive). They are input only: the
target still receives the current population. The option is stored in the
checkpoint, so `uv run eval` picks it up.
