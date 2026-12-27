# Sourced by hpc/pair_runner.sh and hpc/sweeps/MADDE_CMAES_grid.sh.
#
# Job array of a cross-validation with SEEDS_PER_FOLD (default 1) training seeds per fold.
# hpc/train.slurm trains task s with seed s on fold (s-1) mod CV_FOLDS, so tasks
# 1..CV_FOLDS*SEEDS_PER_FOLD give every fold that many models, all with different seeds.
# With 3 folds and 3 seeds: fold 0 has seeds 1 4 7, fold 1 has 2 5 8, fold 2 has 3 6 9.
# --array=4-9 adds the last two seeds of each fold to an existing --array=1-3.
# CV_FOLDS=0 (fixed split): SEEDS_PER_FOLD, if set, is the number of seeds.

# Adds --array to SBATCH_ARGS unless it is there; warns when it covers folds unevenly.
set_cv_array() {
  local a array="" folds="${CV_FOLDS}" seeds="${SEEDS_PER_FOLD:-1}"
  [[ "${seeds}" =~ ^[1-9][0-9]*$ ]] || {
    echo "error: SEEDS_PER_FOLD must be a positive integer, got '${seeds}'" >&2; exit 2; }
  for a in ${SBATCH_ARGS[@]+"${SBATCH_ARGS[@]}"}; do
    [[ "${a}" == --array=* || "${a}" == -a* ]] && array="${a}"
  done
  if [[ -z "${array}" ]]; then
    if [[ "${folds}" != 0 ]]; then
      SBATCH_ARGS+=(--array=1-"$((folds * seeds))")
    elif [[ -n "${SEEDS_PER_FOLD:-}" ]]; then
      SBATCH_ARGS+=(--array=1-"${seeds}")
    fi
    return
  fi
  [[ -n "${SEEDS_PER_FOLD:-}" ]] &&
    echo "warning: ${array} overrides SEEDS_PER_FOLD=${SEEDS_PER_FOLD}" >&2
  [[ "${folds}" == 0 ]] && return
  # A range trains every fold equally often when its length is a multiple of the folds.
  if [[ ! "${array}" =~ ^(--array=|-a)([0-9]+)-([0-9]+)(%[0-9]+)?$ ]] ||
     (( (BASH_REMATCH[3] - BASH_REMATCH[2] + 1) % folds != 0 )); then
    echo "warning: with CV_FOLDS=${folds}, ${array} may skip folds or train some more" \
      "often than others; use a range whose length is a multiple of ${folds}" >&2
  fi
  return 0
}
