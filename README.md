# Algorithm Translation

**Can a neural network hand a running optimization over from one algorithm to another?**

Switching optimizers in the middle of a run normally loses information: the new
algorithm gets the current points, but not what the old one had learned about the
problem. This project computes a warm start for the new optimizer from the old one's
state, and trains a network with reinforcement learning to correct it.

![Overview: the source run is stopped, a warm start for the target is computed, and a network corrects it](docs/images/overview.png)

1. **Source run.** Optimizer *A* runs until the switch.
2. **Computed warm start.** *B*'s state is estimated from *A*'s state with a fixed
   formula, for example a mean and a covariance for CMA-ES.
3. **Correction.** The network reads *A*'s state and adjusts that estimate. A correction
   of zero leaves it unchanged.
4. **Target run.** *B* continues from the corrected state.

## Quick start

Python 3.11, dependencies via [uv](https://docs.astral.sh/uv/):

```bash
uv sync

# train a translator from PSO to CMA-ES; saves models/PSO_CMAES_grpo.pt
uv run train PSO CMAES -d 2 3 5 --n-individuals 12 \
    --updates 100 --groups-per-update 128 --group-size 8

# score it on BBOB functions it was not trained on
uv run eval PSO CMAES -d 2 3 5 --n-individuals 12 --max-problems 60 \
    --save results/pso_cmaes.csv

# figures and tables, in analysis/out
uv run analyze models/PSO_CMAES_grpo.pt --eval results/pso_cmaes.csv
```

`--help` lists every option of a command.

## Optimizers

Any of them can be the source or the target.

| name | algorithm | state that is translated |
|---|---|---|
| `PSO` / `SPSO` | particle swarm | velocities, personal bests |
| `CMAES` | CMA-ES | mean, covariance, step size, evolution paths |
| `MADDE` | self-adaptive differential evolution | external archive |
| `BOBYQA` | model-based trust region | gradient and Hessian of its model, radius |
| `LBFGS` | derivative-free L-BFGS | gradient, Hessian approximation, step cap |
| `UMDA` | Gaussian EDA, diagonal | mean, standard deviations |
| `AMALGAM` | Gaussian EDA, full covariance | mean, covariance, mean shift, multiplier |

PSO is the only target without a computed warm start: there the network decodes the
state from scratch. One network handles all dimensions and population sizes.

## How it is trained

![Training: several corrections are sampled for the same state and compared with their mean](docs/images/training.png)

The goal is a state from which the target *optimizes well*, and that cannot be
differentiated. So the network samples several corrections for the same switch state,
the target runs from each, and corrections that score above their group's mean become
more likely (GRPO).

## How it is evaluated

![The hand-offs compared by eval](docs/images/handoffs.png)

On held-out problems, `eval` compares four hand-offs and two runs without a switch.
The main question is whether **translated** beats **prior**, i.e. whether the network
adds anything to what can be computed without it.

## Documentation

| | |
|---|---|
| [Method](docs/method.md) | states, computed warm starts, covariance corrections, network |
| [Training](docs/training.md) | rewards, GRPO, train/test splits, mixtures, W&B logging |
| [Evaluation and analysis](docs/evaluation.md) | metrics, every figure and table, what to report |
| [Slurm cluster](docs/cluster.md) | job scripts, cross-validation, sweeps |

The figures in `docs/images`, except `overview.png`, are drawn by `docs/figures.py`.

<details>
<summary>Code layout</summary>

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
    ├── scenario.py  #   train/test split flags (CV over functions) + checkpoint split
    ├── train.py     #   `uv run train <ALG_A> <ALG_B>`
    ├── evaluate.py  #   `uv run eval`: translated vs prior vs population vs cold hand-off
    ├── analyze.py   #   `uv run analyze`: figures and tables
    └── headroom.py  #   is there a better action than the policy's mean?
tests/               # round-trip, equivariance/PSD, RL env + GRPO, evaluation
```

</details>

## License

See [LICENSE](LICENSE).
