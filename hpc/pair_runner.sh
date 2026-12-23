# Sourced by the runners in hpc/pairs/. Before sourcing, a runner sets:
#   ALGO1, ALGO2     the pair (source -> target)
#   PAIR_ARGS        train options for this pair, for either trainer
#   GRPO_PAIR_ARGS   options only `train --grpo` accepts (e.g. --group-size)
#   PPO_PAIR_ARGS    options only `train --ppo` accepts (e.g. --rollout-steps)
# They come after train.slurm's defaults, so they override them.
# Runner arguments are sbatch options; after a `--` they are train options, which
# come last and so override PAIR_ARGS, e.g. hpc/pairs/MADDE_CMAES.sh --array=1-3 -- --cov-rank 8
# TRAINER=ppo|grpo (default grpo) picks the trainer.
# Checkpoints go to models/sweeps/pairs/ (the pairs sweep; hpc/sweeps/pairs.sh runs
# all of them) unless MODEL_DIR is set, as hpc/sweeps/ scripts do for theirs.
#
# Cross-validation (default, as in hpc/sweeps/MADDE_CMAES_grid.sh): the job array is a
# CV_FOLDS-fold (default 3) cross-validation over BBOB functions, task s training
# on fold (s-1) mod CV_FOLDS of `--split cv` (hpc/train.slurm), so --array=1-3
# (the default when no --array is given) holds out every function once. The
# evaluation reads each model's held-out fold from its checkpoint.
# CV_FOLDS=0 goes back to the fixed split (--split easy) with plain seeds.

export MODEL_DIR="${MODEL_DIR:-models/sweeps/pairs}"
export CV_FOLDS="${CV_FOLDS:-3}"

SBATCH_ARGS=() EXTRA_TRAIN_ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == -- ]]; then
    shift; EXTRA_TRAIN_ARGS=("$@"); break
  fi
  SBATCH_ARGS+=("$1"); shift
done

if [[ "${CV_FOLDS}" != 0 ]]; then
  array=""
  for a in ${SBATCH_ARGS[@]+"${SBATCH_ARGS[@]}"}; do
    [[ "${a}" == --array=* || "${a}" == -a* ]] && array="${a}"
  done
  if [[ -z "${array}" ]]; then
    SBATCH_ARGS+=(--array=1-"${CV_FOLDS}")
  elif [[ "${array}" != --array=1-"${CV_FOLDS}" ]]; then
    echo "warning: with CV_FOLDS=${CV_FOLDS}, --array=1-${CV_FOLDS} runs each fold once;" \
      "${array} skips or repeats folds" >&2
  fi
fi

TRAINER="${TRAINER:-grpo}"
case "${TRAINER,,}" in
  grpo) TRAINER_ARGS=(${GRPO_PAIR_ARGS[@]+"${GRPO_PAIR_ARGS[@]}"}) ;;
  ppo)  TRAINER_ARGS=(${PPO_PAIR_ARGS[@]+"${PPO_PAIR_ARGS[@]}"}) ;;
  *) echo "error: TRAINER must be 'ppo' or 'grpo', got '${TRAINER}'" >&2; exit 2 ;;
esac

exec "$(dirname "${BASH_SOURCE[0]}")/submit.sh" ${SBATCH_ARGS[@]+"${SBATCH_ARGS[@]}"} \
  "${ALGO1}" "${ALGO2}" "${TRAINER,,}" \
  ${PAIR_ARGS[@]+"${PAIR_ARGS[@]}"} ${TRAINER_ARGS[@]+"${TRAINER_ARGS[@]}"} \
  ${EXTRA_TRAIN_ARGS[@]+"${EXTRA_TRAIN_ARGS[@]}"}
