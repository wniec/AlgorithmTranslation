#!/bin/bash
# Grid sweep for MADDE -> CMAES: every combination of the switch-point warp
# (--switch-cdb) and the rank of CMA-ES's covariance residual (--cov-rank). Each
# cell is a normal hpc/pairs/MADDE_CMAES.sh job array (one task per seed).
#
#   hpc/sweeps/MADDE_CMAES_grid.sh [sbatch options...]
#   DRY_RUN=1 hpc/sweeps/MADDE_CMAES_grid.sh              # list the cells, submit nothing
#   CDB_VALUES="1 4 8" RANK_VALUES="2 4" hpc/sweeps/MADDE_CMAES_grid.sh --array=1-5
#   hpc/sweeps/MADDE_CMAES_grid.sh --use-history          # with the evaluation history
#
# Cost: cells x seeds training jobs; the defaults are 6 x 5 x 3 = 90.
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
# Runs are named MADDE_CMAES_grpo_cdb<c>_rank<r>_s<seed> (seed s = fold s-1) and
# saved to models/sweeps/MADDE_CMAES_grid/.
#
# The checkpoint evaluation in W&B uses each run's own --switch-cdb, so it does
# not compare different cdb values on the same problems. Compare them with
# hpc/sweeps/MADDE_CMAES_grid_eval.sh, which evaluates every model at the same cdbs.
set -euo pipefail
cd "$(dirname "$0")/../.."

CDB_VALUES="${CDB_VALUES:-0.25 1 2 4 8 14}"
# 0 = no covariance residual (the computed prior's covariance only).
RANK_VALUES="${RANK_VALUES:-0 1 2 4 8}"

sbatch_args=() extra=() suffix=""
for a in "$@"; do
  if [[ "${a}" == --use-history ]]; then
    extra=(--use-history) suffix="_hist"
  else
    sbatch_args+=("${a}")
  fi
done
export CV_FOLDS="${CV_FOLDS:-3}"
if [[ ! " ${sbatch_args[*]-} " =~ " --array" ]]; then
  sbatch_args+=(--array=1-$(( CV_FOLDS > 0 ? CV_FOLDS : 3 )))
elif [[ "${CV_FOLDS}" != 0 && ! " ${sbatch_args[*]} " =~ " --array=1-${CV_FOLDS} " ]]; then
  echo "warning: with CV_FOLDS=${CV_FOLDS}, --array=1-${CV_FOLDS} runs each fold once;" \
    "other arrays skip or repeat folds" >&2
fi
export MODEL_DIR="models/sweeps/MADDE_CMAES_grid"

n=0
for c in ${CDB_VALUES}; do
  for r in ${RANK_VALUES}; do
    tag="cdb${c}_rank${r}${suffix}"
    echo "== ${tag}: --switch-cdb ${c} --cov-rank ${r}"
    n=$((n + 1))
    [[ -n "${DRY_RUN:-}" ]] && continue
    RUN_TAG="${tag}" TRAINER=grpo hpc/pairs/MADDE_CMAES.sh "${sbatch_args[@]}" -- \
      --switch-cdb "${c}" --cov-rank "${r}" ${extra[@]+"${extra[@]}"}
  done
done
echo "${n} cell(s) x ${sbatch_args[*]} (CV_FOLDS=${CV_FOLDS}) -> ${MODEL_DIR}/${DRY_RUN:+ (dry run, nothing submitted)}"
