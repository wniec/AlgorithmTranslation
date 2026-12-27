#!/bin/bash
# Grid sweep for MADDE -> CMAES: every combination of the switch-point warp
# (--switch-cdb) and the rank of CMA-ES's covariance residual (--cov-rank). Each
# cell is a normal hpc/pairs/MADDE_CMAES.sh job array (one task per seed).
#
#   hpc/sweeps/MADDE_CMAES_grid.sh [sbatch options...]
#   DRY_RUN=1 hpc/sweeps/MADDE_CMAES_grid.sh              # list the cells, submit nothing
#   CDB_VALUES="1 4 8" RANK_VALUES="2 4" hpc/sweeps/MADDE_CMAES_grid.sh --array=1-6
#   hpc/sweeps/MADDE_CMAES_grid.sh --use-history          # with the evaluation history
#
# Cost: cells x folds x seeds per fold; the defaults are 6 x 5 x 3 x 1 = 90 jobs.
# SEEDS_PER_FOLD=n (hpc/cv_array.sh) trains n seeds on every fold, n times the jobs.
#
# --use-history trains every run with the source's evaluation history as extra
# encoder input; its runs are tagged _hist (e.g. ..._cdb4_rank2_hist_s1), so they
# sit next to the plain ones and MADDE_CMAES_grid_eval.sh picks them up too.
#
# Cross-validation: the CV_FOLDS (default 3) runs of a cell are the folds of a
# k-fold cross-validation over BBOB functions (hpc/train.slurm: task s trains on
# fold (s-1) mod CV_FOLDS of `--split cv`, stratified by BBOB group). Each run
# holds out a different third of the functions, so together they test on all 24,
# each function by a model that never trained on it. Every cell uses the same
# folds, so cells stay comparable problem by problem. --array=1-CV_FOLDS by
# default; CV_FOLDS=0 goes back to the pair's fixed lopo split with plain seeds.
# Runs are named MADDE_CMAES_grpo_cdb<c>_rank<r>_s<seed> (fold (s-1) mod CV_FOLDS) and
# saved to models/sweeps/MADDE_CMAES_grid/.
#
# The checkpoint evaluation in W&B and hpc/sweeps/MADDE_CMAES_grid_eval.sh both use
# each run's own --switch-cdb, so different cdb values are scored on different switch
# points. EVAL_CDBS="1 4" on the latter evaluates every model at the same cdbs.
set -euo pipefail
cd "$(dirname "$0")/../.."

CDB_VALUES="${CDB_VALUES:-0.25 1 2 4 8 14}"
# 0 = no covariance residual (the computed prior's covariance only).
RANK_VALUES="${RANK_VALUES:-0 1 2 4 8}"

SBATCH_ARGS=() extra=() suffix=""
for a in "$@"; do
  if [[ "${a}" == --use-history ]]; then
    extra=(--use-history) suffix="_hist"
  else
    SBATCH_ARGS+=("${a}")
  fi
done
export CV_FOLDS="${CV_FOLDS:-3}"
[[ "${CV_FOLDS}" == 0 ]] && SEEDS_PER_FOLD="${SEEDS_PER_FOLD:-3}"
source hpc/cv_array.sh
set_cv_array
unset SEEDS_PER_FOLD   # the array is set; the pair runner must not read it again

export MODEL_DIR="models/sweeps/MADDE_CMAES_grid"

n=0
for c in ${CDB_VALUES}; do
  for r in ${RANK_VALUES}; do
    tag="cdb${c}_rank${r}${suffix}"
    echo "== ${tag}: --switch-cdb ${c} --cov-rank ${r}"
    n=$((n + 1))
    [[ -n "${DRY_RUN:-}" ]] && continue
    RUN_TAG="${tag}" hpc/pairs/MADDE_CMAES.sh "${SBATCH_ARGS[@]}" -- \
      --switch-cdb "${c}" --cov-rank "${r}" ${extra[@]+"${extra[@]}"}
  done
done
echo "${n} cell(s) x ${SBATCH_ARGS[*]} (CV_FOLDS=${CV_FOLDS}) -> ${MODEL_DIR}/${DRY_RUN:+ (dry run, nothing submitted)}"
