#!/bin/bash
# Ablations for MADDE -> CMAES, one factor at a time around a centre cell (no grid):
# everything else is frozen at hpc/train.slurm's config.
#
#   cdb    the switch-point warp, --switch-cdb in CDB_VALUES, at --cov-rank CENTER_RANK
#   rank   the covariance residual's rank, --cov-rank in RANK_VALUES, at --switch-cdb CENTER_CDB
#   bbob   training on BBOB alone (--mixture-fraction 0) against the default 0.9 mixtures,
#          at the centre cell
#   cov_only  the network corrects only the covariance (--cov-only; mean, paths and step
#          size stay at the computed warm start), at the centre cell. With the centre
#          (everything corrected) and rank 0 (everything but the covariance) it splits
#          the gain between the covariance correction and the rest
#   dims   training on fewer dimensions: up to each of DIMS_VALUES (default 10 and 20)
#          against the centre's hpc/train.slurm dims (2 3 5 10 20 40). All are scored on
#          the same held-out problems at every dimension, the unseen ones included
#
#   hpc/sweeps/MADDE_CMAES_ablations.sh [sbatch options...]   # all of them, 126 jobs
#   DRY_RUN=1 hpc/sweeps/MADDE_CMAES_ablations.sh           # list the runs, submit nothing
#   ABLATIONS="rank cov_only" hpc/sweeps/MADDE_CMAES_ablations.sh
#
# The centre cell (default cdb 8, rank 4) belongs to all of them; it is trained once.
# Seeds per fold, per ablation: SEEDS_RANK, SEEDS_COV_ONLY, SEEDS_CDB, SEEDS_BBOB and
# SEEDS_DIMS (default 3 each; 3 seeds let the reports tell a difference between cells from training
# noise, seed_sd). A run in several ablations gets the most seeds of them.
# SEEDS_PER_FOLD=n gives every run n instead. Cost: runs x folds x seeds; the defaults
# are 14 x 3 x 3 = 126 jobs (the dims runs are much shorter: no D=40). They are submitted in the order of ABLATIONS, so rank and
# cov_only, on which the paper's claims about the covariance correction rest, are
# queued first.
#
# Runs are named MADDE_CMAES_grpo_cdb<c>_rank<r>[_bbob|_covonly|_dims<D>]_s<seed>,
# saved to
# models/sweeps/MADDE_CMAES_ablations/; hpc/sweeps/MADDE_CMAES_ablations_eval.sh
# evaluates them and writes one report per ablation.
#
# Cross-validation: the CV_FOLDS (default 3) runs of a cell are the folds of a
# k-fold cross-validation over BBOB functions (hpc/train.slurm: task s trains on
# fold (s-1) mod CV_FOLDS of the function cross-validation, stratified by BBOB group). Every cell uses
# the same folds, so cells stay comparable problem by problem. --array=1-(CV_FOLDS x
# SEEDS_PER_FOLD) by default, task s on fold (s-1) mod CV_FOLDS.
set -euo pipefail
cd "$(dirname "$0")/../.."

ABLATIONS="${ABLATIONS:-rank cov_only cdb bbob dims}"
CENTER_CDB="${CENTER_CDB:-8}"
CENTER_RANK="${CENTER_RANK:-4}"
CDB_VALUES="${CDB_VALUES:-0.25 1 2 4 8 14}"
# 0 = no covariance residual (the computed prior's covariance only).
RANK_VALUES="${RANK_VALUES:-0 1 2 4 8}"
# The largest training dimension of each dims run; it trains on the centre's dims up to it.
DIMS_VALUES="${DIMS_VALUES:-10 20}"
CENTER_DIMS="2 3 5 10 20 40"   # hpc/train.slurm's --dims
SEEDS_RANK="${SEEDS_RANK:-3}" SEEDS_COV_ONLY="${SEEDS_COV_ONLY:-3}"
SEEDS_CDB="${SEEDS_CDB:-3}" SEEDS_BBOB="${SEEDS_BBOB:-3}" SEEDS_DIMS="${SEEDS_DIMS:-3}"
ALL_SEEDS="${SEEDS_PER_FOLD:-}"
unset SEEDS_PER_FOLD   # set per run below; the pair runner must not read it again

SBATCH_ARGS=("$@")
for a in ${ABLATIONS}; do
  [[ " cdb rank bbob cov_only dims " == *" ${a} "* ]] || {
    echo "error: unknown ablation '${a}' (cdb, rank, bbob, cov_only, dims)" >&2; exit 2; }
done
export CV_FOLDS="${CV_FOLDS:-3}"
source hpc/cv_array.sh

export MODEL_DIR="models/sweeps/MADDE_CMAES_ablations"

# The runs: tags in order, each with "cdb rank mixture-fraction cov-only max-dim" and its seeds
# per fold (the most of the ablations it belongs to), the centre only once.
tags=()
declare -A spec seeds
add() {  # add <tag> <spec> <seeds>
  [[ -n "${spec[$1]:-}" ]] || { tags+=("$1"); spec[$1]="$2"; seeds[$1]=0; }
  (( $3 > seeds[$1] )) && seeds[$1]=$3
  return 0
}
centre="cdb${CENTER_CDB}_rank${CENTER_RANK}"
for a in ${ABLATIONS}; do
  case "${a}" in
    rank) for r in ${RANK_VALUES}; do
            add "cdb${CENTER_CDB}_rank${r}" "${CENTER_CDB} ${r} - - -" "${SEEDS_RANK}"; done ;;
    cov_only)
          add "${centre}_covonly" "${CENTER_CDB} ${CENTER_RANK} - 1 -" "${SEEDS_COV_ONLY}"
          # Compared with everything corrected and with everything but the covariance.
          add "${centre}" "${CENTER_CDB} ${CENTER_RANK} - - -" "${SEEDS_COV_ONLY}"
          add "cdb${CENTER_CDB}_rank0" "${CENTER_CDB} 0 - - -" "${SEEDS_COV_ONLY}" ;;
    cdb)  for c in ${CDB_VALUES}; do
            add "cdb${c}_rank${CENTER_RANK}" "${c} ${CENTER_RANK} - - -" "${SEEDS_CDB}"; done ;;
    bbob) add "${centre}_bbob" "${CENTER_CDB} ${CENTER_RANK} 0 - -" "${SEEDS_BBOB}"
          # Its counterpart with mixtures is the centre cell.
          add "${centre}" "${CENTER_CDB} ${CENTER_RANK} - - -" "${SEEDS_BBOB}" ;;
    dims) for d in ${DIMS_VALUES}; do
            add "${centre}_dims${d}" "${CENTER_CDB} ${CENTER_RANK} - - ${d}" "${SEEDS_DIMS}"
          done
          # Its counterpart with all dimensions is the centre cell.
          add "${centre}" "${CENTER_CDB} ${CENTER_RANK} - - -" "${SEEDS_DIMS}" ;;
  esac
done

base=(${SBATCH_ARGS[@]+"${SBATCH_ARGS[@]}"}) jobs=0
for t in "${tags[@]}"; do
  tag="${t}"
  read -r c r mix cov_only max_dim <<< "${spec[$t]}"
  args=(--switch-cdb "${c}" --cov-rank "${r}")
  [[ "${mix}" != - ]] && args+=(--mixture-fraction "${mix}")
  [[ "${cov_only}" != - ]] && args+=(--cov-only)
  if [[ "${max_dim}" != - ]]; then
    dims=()
    for d in ${CENTER_DIMS}; do (( d <= max_dim )) && dims+=("${d}"); done
    args+=(--dims "${dims[@]}")
  fi
  n="${ALL_SEEDS:-${seeds[$t]}}"
  SBATCH_ARGS=(${base[@]+"${base[@]}"})
  SEEDS_PER_FOLD="${n}" set_cv_array   # --array for n seeds on every fold
  jobs=$(( jobs + CV_FOLDS * n ))
  echo "== ${tag}: ${args[*]} | ${SBATCH_ARGS[*]}"
  [[ -n "${DRY_RUN:-}" ]] && continue
  RUN_TAG="${tag}" hpc/pairs/MADDE_CMAES.sh "${SBATCH_ARGS[@]}" -- \
    "${args[@]}"
done
echo "${#tags[@]} run(s), ~${jobs} job(s) (CV_FOLDS=${CV_FOLDS}) -> ${MODEL_DIR}/${DRY_RUN:+ (dry run, nothing submitted)}"
