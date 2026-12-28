# Algorithm Translation

Studying whether a neural network can **translate the internal state of one
metaheuristic into another** — turning a PSO swarm (positions + **velocities** +
personal bests) into an equivalent CMA-ES search distribution (mean +
**covariance** + step-size + evolution paths).

When a dynamic-algorithm-selection controller switches optimizers mid-run, the
hand-off is normally *lossy*: the shared population is carried but every
algorithm-specific structure (velocities, covariance) is discarded. This project
**learns** that hand-off instead.

## Idea

Each optimizer exposes a warm-start state via `get_data()` / `set_data()`. That
state splits into:

- **shared** fields — positions, values, best-so-far — the fixed "circumstances"
  of a switch, carried verbatim and never translated;
- **specific** fields — the algorithm's own machinery, which a translator learns to
  map from the source to the target.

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

For CMA-ES and BOBYQA (L-BFGS: only the two log-scales), the decoder head only predicts a residual around the computed state: a
per-coordinate shift (mean / gradient), a low-rank factor added to the
matrix (`--cov-rank`; PSD `F Fᵀ` for the covariance, signed `F·diag(+1, −1, …)·Fᵀ`
for the Hessian, which may be indefinite, so it needs rank ≥ 2 to remove
curvature; `--cov-residual reshape` lets a covariance be narrowed too,
`--cov-residual spectral` replaces the factor, see below, and
`--cov-only` leaves everything but the covariance at the prior) and two global log-scale shifts (step size and blend /
curvature scale and radius), i.e. `(1 + rank)·D + 2` numbers. For CMA-ES it
also sets the two evolution paths, one more value per coordinate each: `p_s` in
CMA-ES's whitened units and `p_c` in units of `C`'s per-coordinate std (both
paths' stationary scales), so its action has `(3 + rank)·D + 2` numbers. A zero
action reproduces the computed state, whose paths are zero.

`--cov-residual spectral` (CMA-ES, AMaLGaM) decomposes the prior's covariance
`C = U Λ Uᵀ` and decodes `C^½ exp(S) C^½` with `S = U diag(a) Uᵀ + diag(m)`: `a`
stretches or narrows each principal axis and `m` each coordinate, which also rotates
the axes. That is `2·D` numbers whatever `--cov-rank` is. Unlike `F Fᵀ`, which is the
same for `F` and `−F` and so gives the mean of `F` no expected gradient at
`--zero-mean-init`'s starting point, `S` is linear in the action. Axes with equal
variance (the empty directions of an estimate from few points) share one value of `a`.

A `Translator` is one direction, `A -> B`: an encoder of A's state and a decoder of
B's. It reuses A's population and only decodes B's specific fields. It is trained
with reinforcement learning (GRPO, below) on the downstream optimization reward.

The network is **set-equivariant**: permutation-invariant over particles
(DeepSets pooling) and permutation-equivariant over coordinate axes (attention
over per-dimension tokens with a covariance-derived bias). One model spans all
problem dimensions `D` and population sizes `N`. A decoded covariance is
PSD by construction.

By default the encoder sees only the source's state at the switch: its current
population, its own memory (archive, personal bests, covariance, ...) and the
best point so far. With `--use-history` it also reads the best
`10·D` points the source evaluated before the switch, as one more point set
(coordinates and values, pooled like the archive). They are input only: the
target still receives the current population. The option is stored in the
checkpoint, so `uv run eval` picks it up.

## Install

Python 3.11, dependencies via [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Logging (Weights & Biases)

The trainer can log metrics to W&B. Copy the example env file and fill in your
credentials (the file is git-ignored and loaded automatically):

```bash
cp .env.example .env      # then edit WANDB_API_KEY / WANDB_PROJECT / WANDB_ENTITY
```

Then pass `--wandb` (optionally `--wandb-project` / `--wandb-run-name`) to
`uv run train`. Per-update metrics are logged. Set
`WANDB_MODE=offline` to sync later, or `disabled` to turn it off. Without
`--wandb` nothing W&B-related is touched.

## Train with reinforcement learning (GRPO)

We want the translated state to make the target optimizer *optimize well*, which
is non-differentiable. The trainer optimizes that true objective directly, with the
set-equivariant translator network as the policy:

```bash
uv run train PSO CMAES -d 2 3 5 --n-individuals 12 \
    --updates 100 --groups-per-update 128 --group-size 8
```

- **Environment** (`algorithm_translation/rl/env.py`): one episode is a BBOB run
  with a single hand-off at a log-sampled switch point (the target then runs to
  the end of the budget, `--fe-multiplier` × D evaluations, default 1000 × D in
  training and evaluation alike); the observation is the source optimizer's
  state, the action is the target optimizer's state (the translation). Each algo
  may run its own population size (`--n-individuals-a` / `--n-individuals-b`); the
  action is decoded onto the source's `N` and the assembled warm-start resized to
  the target's, so the action dimension stays a pure function of `(algo, D, N)`
  (BOBYQA, whose model is fitted to the points it receives, is decoded on the
  resized population). Without a size for the target, a hand-off carries the
  target's own default population (BOBYQA: `2D + 1`), never synthesizing points;
  with one, it is resized to exactly that. A target population larger than the
  source's is filled with the source's best evaluated points (the best `N` of its
  population and evaluation history together); only an explicit size the
  history cannot fill gets jittered copies. Translated, prior and population
  hand-offs are sized the same way, in training and in evaluation.
- **Reward** (`--reward-mode`): every mode is `score(translated run) −
  score(baseline run)`. Each run's segment is scored by **AOCC** (area over the
  convergence curve, relative to the gap to the optimum at the switch; every training and test
  problem knows its optimum), or
  by the log-scaled best-so-far improvement with `--endpoint-reward`. Modes
  differ only in the baseline:
  - `noswitch` **(default)** — the source optimizer simply continuing. Signed:
    positive when switching (with the translated state) beats staying,
    negative when it does worse.
  - `absolute` — no baseline (0): the translated run's own score.
  - `relative` — the hand-off available without a network: the computed warm
    start into CMA-ES, BOBYQA, LBFGS, UMDA or AMALGAM (see above), only the
    shared population for other targets.
  - `coldtarget` — the target optimizer run cold for the whole budget.

  A comma-separated list sums several modes (`mixed` = `noswitch,relative`).
  Each non-`absolute` mode runs one extra counterfactual optimizer per step
  (~2× cost each). With several modes each one's mean is logged as
  `reward/<mode>`.

  `--loss-penalty c` (default 1) makes the reward asymmetric: a negative reward, i.e.
  a hand-off that does worse than the baseline on average over the `--reward-seeds`, is
  multiplied by `c`. It trades some average gain for fewer harmful switches. Only the
  training reward changes: the unpenalized gain is still logged as `reward/<mode>`, and
  the evaluations do not use the penalty.
- **Action**: the decoded target fields, with the covariance emitted in factor
  space → stays PSD. The policy (`TranslationPolicy`) puts a Gaussian over these
  coordinates. Its log-std is learned **per action segment** (e.g. CMA-ES's mean
  shift, its covariance factor, and PSO's per-particle velocities each get their own),
  since a single global scalar can't express the different natural scales of those
  fields, plus a bounded per-dimension residual read from the encoder, so exploration
  adapts to the population. The base log-stds sit in their own optimizer param group
  at `lr × --std-lr-mult`: these few scalars need a far larger step than the network.

The action mean starts near 0 (the decoder's output layers are scaled by 0.01),
i.e. near the computed prior for targets that have one. `--zero-mean-init` makes it
exactly 0, so the initial deterministic translation is the prior itself. For targets
without a prior (PSO) a zero action is only the raw decoder's zero, and the
trainer prints a warning.

**GRPO** (`algorithm_translation/rl/grpo/`): with a single switch per episode the task
is a contextual bandit, so instead of a learned value baseline every switch state gets
a group of `--group-size` sampled translations. Each is scored from that same state
under the same post-switch seeds (`TranslationEnv.evaluate_action`), and its
advantage is its reward minus the group mean (Dr. GRPO: not divided by the
group std, so low-signal groups give small gradients). Between-problem and
seed variance cancel inside a group. The action-independent reward baselines
(`noswitch` / `relative` / `coldtarget`) cancel exactly, so `--reward-mode` only
affects what is logged (unless `--loss-penalty` makes the reward depend on which side
of the baseline a candidate falls); each baseline is run once per group and cached. The
update is PPO's clipped surrogate over these advantages (`--epochs`, `--clip`), without
a critic:

- A minibatch is a random set of about `--minibatch-size / --group-size` **whole
  groups**. Groups whose states differ in `D` or `N` cannot be stacked (MadDE's
  population shrinks during a run, so its `N` depends on the switch point), so each
  shape is a batch of its own and their gradients accumulate into one step.
- After each epoch the KL divergence from the policy that sampled the actions is
  measured over all of the update's samples (`approx_kl/epoch<e>`); above
  `1.5 × --target-kl` the remaining epochs are skipped.

Other logged metrics: `group_reward_std` (how much the action matters within a state),
`zero_adv_group_frac`, `clip_frac`. Cost per update: `--groups-per-update` warmups plus
`groups × group-size × --reward-seeds` target runs plus one set of baselines per
group. Saves `models/PSO_CMAES_grpo.pt`, which `uv run eval` reads.

**Reproducibility**: a `--seed` determines the run. Every episode (problem, switch
point, optimizer seeds, sampled actions) is a function of the seed and its index alone,
so `--n-workers` only changes the speed. (Different CPUs or library versions can still
differ in the last digits, which optimizer runs amplify.)

**Train/test scenario** (`--scenario`): every run is either
`lopo` (**leave-some-problems-out**, default: held-out BBOB *functions*, chosen
by `--split easy|hard|random|cv`, where `cv` holds out fold `--fold` of `--n-folds`
(default 3, stratified by BBOB group, seeded by `--split-seed`); instances are ignored, both sides use all 15
unless `--instances` restricts them) or `loio` (**leave-some-instances-out**: the
same functions, `--functions` default all 24, trained on `--instances`, default
1-5 and 71-75, and tested on the held-out `--test-instances`, default 76-80). Envs only ever see the train problems; the split
is stored in every checkpoint (`ckpt["split"]`), and `uv run eval` defaults to that
held-out set and always drops training problems.

**Mixtures** (`--mixture-fraction f`, default 0): adds MA-BBOB-style mixtures (IOH
`ManyAffine`, `suite/mixtures.py`) so they make up a fraction `f` of each dimension's
problems, **in training and in the test set alike**; `0.5` adds one per BBOB problem.
Each mixes 2-4 functions with random weights, sub-function instances and a shared
optimum in [-4, 4]^D. Training problems mix only training functions and test problems
only test functions, so nothing leaks between the two (with `loio` the functions are the
same on both sides, but no mixture is shared). Ids such as
`mabbob_f04-10-13_s00017_d10` rebuild the problem exactly (`--mixture-seed` picks the
set). The test set grows with `f`: `0.9` makes it ten times larger. A mixture evaluates
all 24 BBOB functions per call, about 35 µs per evaluation at D=10 against about 2.5 µs
for a single function. `--max-problems` caps an evaluation (`hpc/post_training.sh`:
1500, a seeded random sample).

The flag is given to `train` only and stored in the checkpoint; `uv run eval` follows it.
A checkpoint from before it covered the test set keeps the plain BBOB test set stored in
it, so its scores are not comparable with newer ones. Models trained with the removed
`--rubber-ruler` (warped objective values) are refused; commit `ab8f3b4` can still
evaluate them.

**Autosave + evaluation**: every `--save-every` updates (default 1; 0
disables) the weights are saved to `<out>_upd00001.pt`, `<out>_upd00002.pt`, ... and that checkpoint
is evaluated on up to `--eval-max-problems` held-out problems
(same episodes every time, fixed by `--eval-seed`), each re-run under
`--eval-reps` optimizer seeds (default: `--reward-seeds`) and averaged. The scores are stored in the
checkpoint (`ckpt["eval"]`) and, with `--wandb`, logged as `eval/*`
(`log10_prec/{translated,prior,population,cold}`, `win_rate/translated_vs_*` on
final values).

Each episode also runs the **prior** hand-off, the exact training `relative`
baseline (same seed and hand-off size), and scores every hand-off with the
training reward's AOCC term. So `reward/relative` (translated minus prior AOCC)
is directly comparable to the training reward under `--reward-mode relative`.
`win_rate/aocc_vs_{prior,population,cold}` are AOCC-based with ties counted as half
(`tie_rate/*` reports them). The older `win_rate/translated_vs_*` compare final
values only and count an exact tie as a loss, and the AOCC floor makes such
ties common. `by_fn/fNN/{reward/relative,win_rate/aocc_vs_prior}` break both
down per function; these are not sent to W&B, only to `<stem>.metrics.jsonl`
and the checkpoint, where `uv run analyze` reads them. `--eval-train-problems N` also scores
N *training* problems as `eval_train/*`. Comparing `eval_train/*` with `eval/*` isolates the generalization gap; comparing it with
the training reward isolates the effect of sampled vs mean actions.

## Train on a Slurm cluster (`hpc/`)

Set `SLURM_PARTITION_NAME`, `SLURM_ACCOUNT_NAME` and, optionally,
`SLURM_MAIL_USER` in `.env` (see `.env.example`), then:

```bash
hpc/pairs/MADDE_CMAES.sh                  # one pair, 3-fold CV: runs _s1.._s3
SEEDS_PER_FOLD=3 hpc/pairs/MADDE_CMAES.sh # 3 seeds on each of the 3 folds: _s1.._s9
CV_FOLDS=0 hpc/pairs/MADDE_CMAES.sh       # fixed easy split, one run (seed 42)
CV_FOLDS=0 hpc/pairs/MADDE_CMAES.sh --array=1-3   # fixed split, seeds 1-3
hpc/sweeps/pairs.sh                       # every pair in hpc/pairs/
hpc/submit.sh SPSO BOBYQA --updates 200   # any pair, with train overrides
```

`hpc/train.slurm` holds the resources and the shared training options. Each pair
runner overrides them for its pair (`PAIR_ARGS`), with the reason next to each. To add
a pair, copy a runner in `hpc/pairs/`.

The pair runners cross-validate by default, like the grid sweep: with `CV_FOLDS=3`
(default) the job array `--array=1-3` (added when none is given) trains run `_s<k>`
with `--split cv --fold <k-1>`, so a pair's three models together are tested on all
24 functions, each by a model that never trained on it. `CV_FOLDS=0` restores the
fixed `--split easy` (8 held-out functions).

One model per fold cannot tell training randomness from differences between folds.
`SEEDS_PER_FOLD=n` trains `n` models on every fold, all with different seeds: run `_s<k>`
has seed `k` and fold `(k-1) mod CV_FOLDS`. It multiplies the number of jobs by `n`. To add
seeds to finished runs, submit only the new ones, e.g. `--array=4-9`. The report averages
each problem over its fold's seeds and gives the spread between seeds of one fold
(`seed_sd`) and between folds (`fold_sd`) separately. The grid sweep takes it too.

## Evaluate (the headline metric)

```bash
uv run eval PSO CMAES -d 2 3 5 --n-individuals 12 --max-problems 60
```

On the BBOB **test** split, warms up the source optimizer to a switch point
sampled log-uniformly over the budget (one switch per problem, drawn
independently), then switches to the target under four hand-offs and reports
the best objective reached by each:

- **translated** — source state run through the trained translator;
- **prior** — the hand-off available without a network: the computed warm start for a
  target that has one, otherwise the same as **population**;
- **population** — only the shared population. The target takes what it can use: CMA-ES,
  for one, only the best point;
- **cold** — fresh target, ignores the source, with only the budget left.

Two runs without a switch are scored on the same evaluations after the switch:
**source_only** (the same source run, not stopped) and **target_only** (the target
from the first evaluation, with the full budget).

Success = translated beats the **prior** on average (AOCC): what the network adds to
what can be computed without it.

It scores the whole test set by default; `--max-problems N` takes a random N of it
(always the same N for a given `--seed`) for a quick check.

Add `--save results/<name>.csv` to keep every episode (one row per problem ×
seed) for `uv run analyze`, and `--reps K` to re-run each episode
with K optimizer seeds (default: 5).

## Analyze (figures and tables)

```bash
# everything in one command: evaluate, analyze, and the behaviour analysis
uv run --group analysis eval MADDE CMAES --model models/MADDE_CMAES_grpo.pt \
    --analyze results/madde_cmaes
# training run(s): pass the --out path the trainer used
uv run analyze models/MADDE_CMAES_grpo.pt
# held-out episodes saved by eval
uv run eval MADDE CMAES --model models/MADDE_CMAES_grpo.pt --save results/madde_cmaes.csv
uv run analyze --eval results/madde_cmaes.csv
# everything at once, several runs overlaid, custom names
uv run analyze models/a.pt models/b.pt --label rank4 --label rank8 \
    --eval results/a.csv --eval results/b.csv --out-dir analysis/rank --format pdf
# a run that exists only in W&B (needs WANDB_API_KEY in .env)
uv run analyze --wandb ENTITY/PROJECT/RUN_ID
```

What it needs on disk:

- **for a training run**: `<stem>.metrics.jsonl` next to the checkpoint. The
  trainer writes it (with or without `--wandb`), so copy it back from the
  cluster together with the `.pt`. For older runs without it, the autosaves
  `<stem>_upd#####.pt` are enough for the checkpoint-eval figures (each
  stores its held-out scores); the training curves then come only from `--wandb`;
- **for episodes**: the CSV written by `uv run eval --save`.

Output, in `--out-dir` (default `analysis/out`, git-ignored):

| file | shows |
|---|---|
| `training.png` | reward, within-group reward std, policy std, KL, clip fraction, epochs per update (raw and `--smooth`-update rolling mean) |
| `eval_curves.png` | checkpoint evals over training: gain over the prior, win rates, precision; held-out solid, held-in (`--eval-train-problems`) dashed |
| `by_function_<run>_<split>.png` | gain over the prior per BBOB function × checkpoint |
| `episodes_gain.png` | per function: every episode's AOCC gain over the prior, mean and 95% CI (over problems) |
| `episodes_outcomes.png` | win / tie / loss shares against the prior, population and cold hand-offs and each optimizer alone |
| `episodes_precision.png` | final log10 precision of each hand-off and each optimizer alone |
| `episodes_ert.png` | Expected Running Time (FEs/dimension) and success rate per precision target (1e1 … 1e-7), for each hand-off and each optimizer alone |
| `episodes_ert_by_function.png` | ERT speedup over the prior (ERT prior / ERT translated) per function × target |
| `summary.md`, `runs.csv`, `episodes.csv`, `ert.csv` | the numbers: last checkpoint per run, per-function episode statistics, ERT per function × dimension × target |

ERT is COCO's: FEs spent by all runs, failed ones their whole budget, divided by the
number of successes. FEs are counted from the start of the run, so they include the
warmup every hand-off shares, and targets reached before the switch (`before_switch`)
pull the speedup towards 1. Use `--reps` for enough runs per function × dimension.
CSVs saved before the `fe_<run>_<target>` columns existed have no ERT: re-run
`uv run eval --save`. Older files call the population hand-off `lossy`; they are read
as `population`.

The size of the network's action is logged as `action/*` (per episode in the CSV, and at
every autosave in W&B): `action/rms` over all its numbers, `action/factor_rms` over the
covariance factor F alone (0 at `--cov-rank 0`; with `spectral`, over `a` and `m`), and `action/cov_change`, the relative change
of the whole covariance, `||Sigma - Sigma_0|| / ||Sigma_0||`, by F, scale and blend together.
Use the last one to compare ranks.

`uv run eval --analyze DIR` writes the above to `DIR`, and to `DIR/behaviour` the
output of `algorithm_translation/analysis/behaviour_analysis.py` on the same episodes (interactive HTML,
plus PNG when Chrome is available: `uv run --group analysis plotly_get_chrome`):

| file | shows |
|---|---|
| `dynamics.html` | convergence after the switch, ERT speedup over the prior, function × dimension win rates |
| `geometry.html` | the decoded CMA-ES state vs the prior: step scale, eigenvalues, orientation, mean offset, evolution paths (CMA-ES target only) |
| `latent.html` | the encoder's latent: PCA, distance to the training states vs gain, invariance to value rescaling, linear probes |
| `summary.md`, `rows.csv`, `g_held.npy`, `g_train.npy` | the numbers, one row per episode, and the latents |

### What to report

There is no validation set: the only held-out problems are the test problems. So a final
claim uses the **last checkpoint** of a run (`<out>.pt`, what `hpc/post_training.sh`
evaluates) and **settings chosen before training**. Picking the best autosave, or the best
cell of a sweep, by its held-out score makes that score optimistic. The checkpoint curves
and the other cells show how sensitive the result is, not which number to quote.

### Everything after training, in one command

```bash
hpc/post_training.sh                                   # every finished model in models/
hpc/post_training.sh models/MADDE_CMAES_grpo*_s?.pt    # a selection
hpc/post_training.sh -- --switch-cdb 4                 # options after -- go to `eval`
LOCAL=1 hpc/post_training.sh -- --max-problems 10      # without Slurm
```

Submits one evaluation task per model and a report job that waits for them, and
writes to `results/post_training` (`OUT=...` changes it): `report.md` /
`summary.csv` compare all runs (`algorithm_translation/analysis/compare_variants.py`:
gain over the prior per seed, function and dimension, Wilcoxon tests with Holm correction, and how much of
the gain comes from the points, the computed warm start and learning;
`gain_sources.csv`; BBOB problems and mixtures are reported apart), and whether switching beats either optimizer alone
(`versus_alone.csv`),
`runs/<run>/` holds each model's figures and `pairs/<A>_<B>/` the overlaid runs.
Rerunning skips models already evaluated with the same options (`FORCE=1` redoes
them).

### Sweeps

Each sweep keeps its models in `models/sweeps/<sweep>/` and its results in
`results/sweeps/<sweep>/`:

| sweep | trained by | analyzed by |
|---|---|---|
| `pairs` | `hpc/sweeps/pairs.sh`, or one `hpc/pairs/<A>_<B>.sh` | `hpc/sweeps/pairs_eval.sh` (= `SWEEP=pairs hpc/post_training.sh`) |
| `MADDE_CMAES_grid` | `hpc/sweeps/MADDE_CMAES_grid.sh` (`--switch-cdb` × `--cov-rank`) | `hpc/sweeps/MADDE_CMAES_grid_eval.sh`, then `... report` |

`SWEEP=list hpc/post_training.sh` lists the sweeps found. `--use-history` runs carry
a `_hist` tag in the same folder. A plain `hpc/submit.sh` run still goes to `models/`.
The grid sweep trains every `CDB_VALUES` × `RANK_VALUES` cell (default 6 × 5, × 3
seeds = 90 jobs; `DRY_RUN=1` lists them). `MADDE_CMAES_grid_eval.sh` runs the
post-training (`hpc/post_training.sh`) on them, each model once at the `--switch-cdb` it
was trained with and `REPS` (default 5) optimizer seeds per problem, into
`results/sweeps/MADDE_CMAES_grid/own_cdb/` (CSVs, figures per model, the runs overlaid,
a report). `report`, run after the jobs, writes `grid.md`, the gain over the prior as a
cdb × rank table. Models trained at different cdbs switch at different points, so compare
ranks within a cdb row; `EVAL_CDBS="1 4"` evaluates every model at those cdbs instead
(into `evalcdb<c>/`), which makes the rows comparable too.

By default (`CV_FOLDS=3`) a cell's three runs are a 3-fold cross-validation over BBOB
functions: run `_s<k>` trains with `--split cv --fold <k-1>` (folds stratified by BBOB
group, the same for every cell), so the three models together are tested on all 24
functions, each by a model that never trained on it. `CV_FOLDS=0` goes back to the
fixed lopo split with three seeds. The report tests the gain over the prior with
functions as samples (`p_fn_holm`) and every cell against the reference rank at its cdb
(the rank of `GRID_REFERENCE`, default `cdb4_rank4`, the pair's current setting; with
`EVAL_CDBS` set, that cell itself) with a paired Wilcoxon test over functions,
Holm-corrected (`versus_reference.csv`; marked ▲/▼ in `grid.md`).

## Layout

```
algorithm_translation/
├── optimizers/      # vendored SubOptimizer base + PSO, CMA-ES, MadDE, BOBYQA, EDAs, L-BFGS
├── suite/           # IOH/BBOB problem loader + train/test splits
├── state/           # StateSpec schema + native<->canonical conversion, batching
├── models/          # norm, set-equivariant layers, encoder, heads, translator
├── runs.py          # building / running an optimizer segment (shared everywhere)
├── seeding.py       # derive_seed: every random stream from (seed, stream tag, ...)
├── train_loop.py    # device resolution + checkpoint io
├── rl/              # RL core
│   ├── episode.py   #   warm-up to the switch point (training and evaluation)
│   ├── env.py       #   TranslationEnv: one switch per episode
│   ├── scoring.py   #   SwitchScorer: translated run(s) minus the reward baselines
│   ├── reward.py    #   scoring one segment (AOCC / endpoint)
│   ├── policy.py    #   TranslationPolicy: the translator + its exploration std
│   └── grpo/        #   GRPO: config / rollout / update / loop
├── evaluation/      # evaluating a trained translator (no CLI)
│   ├── heldout.py   #   one switch per held-out problem (eval + checkpoint eval)
│   └── ert.py       #   Expected Running Time
├── analysis/        # figures and tables: `analyze`, behaviour analysis, run comparison
└── cli/             # console-script entry points + shared CLI/env plumbing
    ├── common.py    #   training CLI args, env/logger construction, autosave
    ├── scenario.py  #   lopo/loio train/test split flags + checkpoint split
    ├── train.py     #   `uv run train <ALG_A> <ALG_B>`
    ├── evaluate.py  #   `uv run eval`: translated vs prior vs population vs cold hand-off
    ├── analyze.py   #   `uv run analyze`: figures and tables
    └── headroom.py  #   is there a better action than the policy's mean?
tests/               # round-trip, equivariance/PSD, RL env + GRPO, evaluation
```
