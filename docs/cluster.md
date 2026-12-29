[← README](../README.md)

# Running on a Slurm cluster

## Training jobs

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

### Cross-validation

The pair runners cross-validate by default, like the grid sweep: with `CV_FOLDS=3`
(default) the job array `--array=1-3` (added when none is given) trains run `_s<k>`
with `--split cv --fold <k-1>`, so a pair's three models together are tested on all
24 functions, each by a model that never trained on it. `CV_FOLDS=0` restores the
fixed `--split easy` (8 held-out functions).

### Several seeds per fold

One model per fold cannot tell training randomness from differences between folds.
`SEEDS_PER_FOLD=n` trains `n` models on every fold, all with different seeds: run `_s<k>`
has seed `k` and fold `(k-1) mod CV_FOLDS`. It multiplies the number of jobs by `n`. To add
seeds to finished runs, submit only the new ones, e.g. `--array=4-9`. The report averages
each problem over its fold's seeds and gives the spread between seeds of one fold
(`seed_sd`) and between folds (`fold_sd`) separately. The grid sweep takes it too.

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
`gain_sources.csv`; BBOB problems and mixtures are reported apart), and whether switching beats either optimizer alone
(`versus_alone.csv`),
`runs/<run>/` holds each model's figures and `pairs/<A>_<B>/` the overlaid runs.
Rerunning skips models already evaluated with the same options (`FORCE=1` redoes
them).

## Sweeps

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
