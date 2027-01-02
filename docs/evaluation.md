[← README](../README.md)

# Evaluation and analysis

## Hand-offs compared

![The six runs compared by eval](images/handoffs.png)

```bash
uv run eval SPSO CMAES --model models/SPSO_CMAES_grpo.pt --max-problems 60
```

Episodes are run as in training: the budget (`--fe-multiplier`), population sizes
(`--n-individuals[-a|-b]`), switch-point warp (`--switch-cdb`) and AOCC scale
(`--aocc-decades`, `--endpoint-reward`) default to the values stored in the checkpoint
(`ckpt["episode"]`); each flag overrides its own value. A checkpoint saved before the
episode configuration was stored (commit 2522be5) gets the trainer's defaults and its
split's `--switch-cdb`, and `eval` says so. `-d` filters the stored held-out problems.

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
(always the same N for a given `--seed`) for a quick check, and `--max-mixtures N` keeps
every BBOB problem but only N mixtures. Neither changes the episodes of the problems kept.

`--n-workers N` runs the episodes over N processes, with the same results. With `--save`,
finished episodes are kept in `<csv>.partial` until the end, so the same command continues
an evaluation that was interrupted.

Add `--save results/<name>.csv` to keep every episode (one row per problem ×
seed) for `uv run analyze`, and `--reps K` to re-run each episode
with K optimizer seeds (default: 5).

## Figures and tables

Every figure is written as interactive HTML, and as `--format` (PNG by default) when
kaleido can drive Chrome (`uv run plotly_get_chrome` once).

```bash
# everything in one command: evaluate, analyze, and the behaviour analysis
uv run eval MADDE CMAES --model models/MADDE_CMAES_grpo.pt \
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

### Input files

What it needs on disk:

- **for a training run**: `<stem>.metrics.jsonl` next to the checkpoint. The
  trainer writes it (with or without `--wandb`), so copy it back from the
  cluster together with the `.pt`. For older runs without it, the autosaves
  `<stem>_upd#####.pt` are enough for the checkpoint-eval figures (each
  stores its held-out scores); the training curves then come only from `--wandb`;
- **for episodes**: the CSV written by `uv run eval --save`.

### Output files

Plain BBOB problems and MA-BBOB mixtures are never pooled: tables have a `set` column and
figures a panel (or row) per set. The behaviour analysis writes `BBOB/` and `MA-BBOB/`
folders when the test set has both.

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
| `outcomes.csv` | wins, ties and losses against every other run, in problems and in episodes |
| `summary.md`, `runs.csv`, `episodes.csv`, `ert.csv` | the numbers: last checkpoint per run, per-function episode statistics, ERT per function × dimension × target |

### Expected Running Time

ERT is COCO's: FEs spent by all runs, failed ones their whole budget, divided by the
number of successes. FEs are counted from the start of the run, so they include the
warmup every hand-off shares, and targets reached before the switch (`before_switch`)
pull the speedup towards 1. Use `--reps` for enough runs per function × dimension.
CSVs saved before the `fe_<run>_<target>` columns existed have no ERT: re-run
`uv run eval --save`. Older files call the population hand-off `lossy`; they are read
as `population`.

### Size of the correction

The size of the network's action is logged as `action/*` (per episode in the CSV, and at
every autosave in W&B): `action/rms` over all its numbers, `action/factor_rms` over the
covariance factor F alone (0 at `--cov-rank 0`), and `action/cov_change`, the relative change
of the whole covariance, `||Sigma - Sigma_0|| / ||Sigma_0||`, by F, scale and blend together.
Use the last one to compare ranks.

### Behaviour analysis

`uv run eval --analyze DIR` writes the above to `DIR`, and to `DIR/behaviour` the
output of `algorithm_translation/analysis/behaviour_analysis.py` on the same episodes (interactive HTML,
plus PNG when Chrome is available: `uv run plotly_get_chrome`):

| file | shows |
|---|---|
| `dynamics.html` | convergence after the switch, ERT speedup over the prior, function × dimension win rates |
| `geometry.html` | the decoded CMA-ES state vs the prior: step scale, eigenvalues, orientation, mean offset, evolution paths (CMA-ES target only) |
| `latent.html` | the encoder's latent: PCA, distance to the training states vs gain, invariance to value rescaling, linear probes |
| `summary.md`, `rows.csv`, `g_held.npy`, `g_train.npy` | the numbers, one row per episode, and the latents |

## What to report

There is no validation set: the only held-out problems are the test problems. So a final
claim uses the **last checkpoint** of a run (`<out>.pt`, what `hpc/post_training.sh`
evaluates) and **settings chosen before training**. Picking the best autosave, or the best
cell of a sweep, by its held-out score makes that score optimistic. The checkpoint curves
and the other cells show how sensitive the result is, not which number to quote.
