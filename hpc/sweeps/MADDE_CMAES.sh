#!/bin/bash
# One-at-a-time sweeps for MADDE -> CMAES: the switch-point warp (--switch-cdb)
# and the rank of CMA-ES's covariance residual (--cov-rank). Each value is a
# normal hpc/pairs/MADDE_CMAES.sh job; the other parameter stays at the pair's
# setting (cdb 4, rank 4) unless CDB / RANK set it.
#
#   hpc/sweeps/MADDE_CMAES.sh cdb  [sbatch options...]
#   hpc/sweeps/MADDE_CMAES.sh rank [sbatch options...]
#   CDB=2 hpc/sweeps/MADDE_CMAES.sh rank          # rank sweep at the best cdb
#   CDB_VALUES="1 4 8" hpc/sweeps/MADDE_CMAES.sh cdb --array=1-5
#   hpc/sweeps/MADDE_CMAES.sh cdb --use-history  # with the evaluation history
#
# --use-history trains every run with the source's evaluation history as extra
# encoder input; its runs are tagged _hist (e.g. ..._cdb4_hist_s1), so they sit
# next to the plain ones and eval_MADDE_CMAES.sh picks them up too.
#
# Seeds: --array=1-3 by default (pass your own --array to change it); results
# differ a lot between seeds, so one seed per value cannot rank them.
# Runs are named MADDE_CMAES_grpo_<param><value>_s<seed>.
#
# The checkpoint evaluation in W&B uses each run's own --switch-cdb, so it does
# not compare different cdb values on the same problems. Compare them with
# hpc/sweeps/eval_MADDE_CMAES.sh, which evaluates every model at the same cdbs.
set -euo pipefail
cd "$(dirname "$0")/../.."

PARAM="${1:?usage: $0 cdb|rank [sbatch options...]}"
shift
CDB_VALUES="${CDB_VALUES:-0.25 1 2 4 8 14}"
# 0 = no covariance residual (the computed prior's covariance only).
RANK_VALUES="${RANK_VALUES:-0 1 2 4 8}"
CDB="${CDB:-4}"
RANK="${RANK:-4}"

sbatch_args=() extra=() suffix=""
for a in "$@"; do
  if [[ "${a}" == --use-history ]]; then
    extra=(--use-history) suffix="_hist"
  else
    sbatch_args+=("${a}")
  fi
done
if [[ ! " ${sbatch_args[*]-} " =~ " --array" ]]; then
  sbatch_args+=(--array=1-3)
fi

case "${PARAM}" in
  cdb)  values="${CDB_VALUES}" ;;
  rank) values="${RANK_VALUES}" ;;
  *) echo "error: parameter must be 'cdb' or 'rank', got '${PARAM}'" >&2; exit 2 ;;
esac

for v in ${values}; do
  if [[ "${PARAM}" == cdb ]]; then
    tag="cdb${v}" train=(--switch-cdb "${v}" --cov-rank "${RANK}")
  else
    tag="rank${v}" train=(--switch-cdb "${CDB}" --cov-rank "${v}")
  fi
  echo "== ${tag}: ${train[*]}"
  RUN_TAG="${tag}${suffix}" TRAINER=grpo hpc/pairs/MADDE_CMAES.sh "${sbatch_args[@]}" -- \
    "${train[@]}" ${extra[@]+"${extra[@]}"}
done
