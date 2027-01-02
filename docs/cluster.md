[← README](../README.md)

# Running on a Slurm cluster

## Training jobs

Set `SLURM_PARTITION_NAME`, `SLURM_ACCOUNT_NAME` and, optionally,
`SLURM_MAIL_USER` in `.env` (see `.env.example`), then:

```bash
hpc/pairs/MADDE_CMAES.sh                  # one pair, 3-fold CV: runs _s1.._s3
SEEDS_PER_FOLD=3 hpc/pairs/MADDE_CMAES.sh # 3 seeds on each of the 3 folds: _s1.._s9
hpc/sweeps/pairs.sh                       # every pair in hpc/pairs/
hpc/submit.sh SPSO CMAES --updates 200    # any pair, with train overrides
```

`hpc/train.slurm` holds the resources and the shared training options. Each pair
runner overrides them for its pair (`PAIR_ARGS`), with the reason next to each. To add
a pair, copy a runner in `hpc/pairs/`.

### Cross-validation

The pair runners cross-validate by default, like the ablation sweep: with `CV_FOLDS=3`
(default) the job array `--array=1-3` (added when none is given) trains run `_s<k>`
with `--fold <k-1>`, so a pair's three models together are tested on all
24 functions, each by a model that never trained on it. There is no other split.
`hpc/sweeps/pairs.sh` trains 3 seeds on
every fold (`SEEDS_PER_FOLD=3`, `--array=1-9`); a runner on its own trains one.

### Several seeds per fold

One model per fold cannot tell training randomness from differences between folds.
`SEEDS_PER_FOLD=n` trains `n` models on every fold, all with different seeds: run `_s<k>`
has seed `k` and fold `(k-1) mod CV_FOLDS`. It multiplies the number of jobs by `n`. To add
seeds to finished runs, submit only the new ones, e.g. `--array=4-9`. The report averages
each problem over its fold's seeds and gives the spread between seeds of one fold
(`seed_sd`) and between folds (`fold_sd`) separately. The ablation sweep takes it too.

## Everything after training, in one command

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
`gain_sources.csv`; wins, ties and losses, `outcomes.csv`; BBOB problems and MA-BBOB mixtures are reported apart), and whether switching beats either optimizer alone
(`versus_alone.csv`),
`runs/<run>/` holds each model's figures and `pairs/<A>_<B>/` the overlaid runs.
Rerunning skips models already evaluated with the same options (`FORCE=1` redoes
them).

Each evaluation runs over the 16 cores of its job (`--cpus-per-task=N` changes that) and
covers every held-out BBOB problem plus 480 mixtures (`-- --max-mixtures N`). Finished
episodes are kept, so if a job hits its time limit, rerunning the script continues it.

## Sweeps

Each sweep keeps its models in `models/sweeps/<sweep>/` and its results in
`results/sweeps/<sweep>/`:

| sweep | trained by | analyzed by |
|---|---|---|
| `pairs` | `hpc/sweeps/pairs.sh`, or one `hpc/pairs/<A>_<B>.sh` | `hpc/sweeps/pairs_eval.sh` (= `SWEEP=pairs hpc/post_training.sh`) |
| `MADDE_CMAES_ablations` | `hpc/sweeps/MADDE_CMAES_ablations.sh` (one factor at a time) | `hpc/sweeps/MADDE_CMAES_ablations_eval.sh`, then `... report` |

`SWEEP=list hpc/post_training.sh` lists the sweeps found. A plain `hpc/submit.sh` run still goes to `models/`.

The ablation sweep varies one factor at a time around a centre cell (`--switch-cdb 8
--cov-rank 4`; `CENTER_CDB`, `CENTER_RANK`), everything else frozen at
`hpc/train.slurm`'s config: `--switch-cdb` over `CDB_VALUES` at rank 4, `--cov-rank`
over `RANK_VALUES` at cdb 8, training on BBOB alone (`--mixture-fraction 0`)
against the default 0.9 at the centre, `--cov-only` (only the covariance corrected)
against the centre and rank 0 (everything but the covariance), and training on fewer
dimensions (up to 10 and up to 20, `DIMS_VALUES`) against the centre's 2-40. The centre is trained
once. One command submits them all, each with 3 seeds per fold (`SEEDS_RANK`,
`SEEDS_COV_ONLY`, `SEEDS_CDB`, `SEEDS_BBOB`, `SEEDS_DIMS`; `SEEDS_PER_FOLD=n` for all): 126 jobs,
rank and cov-only queued first (`ABLATIONS="rank cov_only"` picks some; `DRY_RUN=1`
lists them).
`MADDE_CMAES_ablations_eval.sh` evaluates every model at its own `--switch-cdb`
(`own_cdb/`), all on the held-out problems at every dimension (`--test-dims 2 3 5 10 20
40`) with the mixtures of `--test-mixture-fraction 0.9`, so the BBOB-only model and the
ones trained on fewer dimensions are scored on the same problems as the others. The cdb ablation's models
are also evaluated at `EVAL_CDBS` (default 8, `evalcdb<c>/`), where they share
episodes. `report`, run after the jobs, writes `rank/`, `bbob/`, `cov_only/` and `dims/` reports and
`ablations.md`: the gain over the prior of every run, tested against the centre cell
with a paired Wilcoxon test over functions, Holm-corrected (▲/▼).

By default (`CV_FOLDS=3`) a cell's three runs are a 3-fold cross-validation over BBOB
functions: run `_s<k>` trains with `--fold <k-1>` (folds stratified by BBOB
group, the same for every cell), so the three models together are tested on all 24
functions, each by a model that never trained on it. The report tests the gain over the prior with
functions as samples (`p_fn_holm`).
