# Sourced by the runners in hpc/pairs/. Before sourcing, a runner sets:
#   ALGO1, ALGO2     the pair (source -> target)
#   PAIR_ARGS        train options for this pair, for either trainer
#   GRPO_PAIR_ARGS   options only `train --grpo` accepts (e.g. --group-size)
#   PPO_PAIR_ARGS    options only `train --ppo` accepts (e.g. --rollout-steps)
# They come after train.slurm's defaults, so they override them.
# Runner arguments are sbatch options; after a `--` they are train options, which
# come last and so override PAIR_ARGS, e.g. hpc/pairs/MADDE_CMAES.sh --array=1-3 -- --cov-rank 8
# TRAINER=ppo|grpo (default grpo) picks the trainer.
# Checkpoints go to models/sweeps/pairs/ (the pairs sweep; hpc/submit_all.sh runs
# all of them) unless MODEL_DIR is set, as hpc/sweeps/ scripts do for theirs.

export MODEL_DIR="${MODEL_DIR:-models/sweeps/pairs}"

SBATCH_ARGS=() EXTRA_TRAIN_ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == -- ]]; then
    shift; EXTRA_TRAIN_ARGS=("$@"); break
  fi
  SBATCH_ARGS+=("$1"); shift
done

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
