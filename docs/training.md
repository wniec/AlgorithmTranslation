[← README](../README.md)

# Training

![One switch state, a group of sampled corrections, and their rewards relative to the group mean](images/training.png)

We want the translated state to make the target optimizer *optimize well*, which
is non-differentiable. The trainer optimizes that true objective directly, with the
set-equivariant translator network as the policy:

```bash
uv run train PSO CMAES -d 2 3 5 --n-individuals 12 \
    --updates 100 --groups-per-update 128 --group-size 8
```

## Environment, reward and action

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
    start into CMA-ES, BOBYQA, LBFGS, UMDA or AMALGAM (see [Method](method.md)), only the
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

### Starting point

The action mean starts near 0 (the decoder's output layers are scaled by 0.01),
i.e. near the computed prior for targets that have one. `--zero-mean-init` makes it
exactly 0, so the initial deterministic translation is the prior itself. For targets
without a prior (PSO) a zero action is only the raw decoder's zero, and the
trainer prints a warning.

## GRPO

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

## Reproducibility

**Reproducibility**: a `--seed` determines the run. Every episode (problem, switch
point, optimizer seeds, sampled actions) is a function of the seed and its index alone,
so `--n-workers` only changes the speed. (Different CPUs or library versions can still
differ in the last digits, which optimizer runs amplify.)

## Train/test split

**Train/test scenario** (`--scenario`): every run is either
`lopo` (**leave-some-problems-out**, default: held-out BBOB *functions*, chosen
by `--split easy|hard|random|cv`, where `cv` holds out fold `--fold` of `--n-folds`
(default 3, stratified by BBOB group, seeded by `--split-seed`); instances are ignored, both sides use all 15
unless `--instances` restricts them) or `loio` (**leave-some-instances-out**: the
same functions, `--functions` default all 24, trained on `--instances`, default
1-5 and 71-75, and tested on the held-out `--test-instances`, default 76-80). Envs only ever see the train problems; the split
is stored in every checkpoint (`ckpt["split"]`), and `uv run eval` defaults to that
held-out set and always drops training problems.

## Mixtures of BBOB functions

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

## Autosave and evaluation during training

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
