#!/bin/bash

#SBATCH --job-name=algotrans
# --partition, --account and --mail-user are passed by hpc/submit.sh from .env.
# Submit from the project root (hpc/submit.sh does): logs/ and models/ are relative to it.
#SBATCH --nodes=1
#SBATCH --ntasks=1                     # one training process; parallelism is via --n-workers, not MPI
#SBATCH --cpus-per-task=48             # 46 rollout workers + main + headroom; keep >= (--n-workers + 1)
#SBATCH --mem-per-cpu=2G
#SBATCH --time=48:00:00                # 120 updates; adjust to your measured s/upd (watch the tqdm bar)
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

# --- what to train ------------------------------------------------------ #
ALGO1="${1:-${ALGO1:-MADDE}}"         # first optimizer (algo_a)
ALGO2="${2:-${ALGO2:-AMALGAM}}"     # second optimizer (algo_b)
TRAINER="${3:-${TRAINER:-grpo}}"     # ppo | grpo
# Anything after the third argument is appended to the train command; it comes
# after the defaults below, so it overrides them (argparse keeps the last value).
PAIR_ARGS=("${@:4}")

case "${TRAINER,,}" in
  ppo)  TRAINER=ppo ;;
  grpo) TRAINER=grpo ;;
  *) echo "error: TRAINER must be 'ppo' or 'grpo', got '${TRAINER}'" >&2; exit 2 ;;
esac
TRAIN_CMD=(uv run train "--${TRAINER}")

SEED="${SLURM_ARRAY_TASK_ID:-42}"
RUN_NAME="${ALGO1}_${ALGO2}_${TRAINER}"
# RUN_TAG (exported by the submitting shell, e.g. hpc/sweeps/) tells apart runs
# of the same pair and trainer, so their checkpoints and W&B runs don't collide.
if [[ -n "${RUN_TAG:-}" ]]; then
  RUN_NAME="${RUN_NAME}_${RUN_TAG}"
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  RUN_NAME="${RUN_NAME}_s${SEED}"
fi
# CV_FOLDS=k (exported by the submitting shell, e.g. hpc/sweeps/MADDE_CMAES_grid.sh)
# makes the array a k-fold cross-validation over BBOB functions: task s trains
# with --split cv on fold (s-1) mod k, so --array=1-k covers every fold once.
CV_ARGS=()
if [[ -n "${CV_FOLDS:-}" && "${CV_FOLDS}" != 0 ]]; then
  [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] || {
    echo "error: CV_FOLDS needs a job array (--array=1-${CV_FOLDS})" >&2; exit 2; }
  CV_ARGS=(--split cv --n-folds "${CV_FOLDS}" --fold "$(( (SEED - 1) % CV_FOLDS ))")
fi
# MODEL_DIR (exported by the submitting shell) keeps each sweep's checkpoints in
# their own folder, models/sweeps/<sweep>/, where hpc/post_training.sh finds them
# with SWEEP=<sweep>. Plain hpc/submit.sh runs stay in models/.
MODEL_DIR="${MODEL_DIR:-models}"

# --- run from the project directory ------------------------------------- #
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs "${MODEL_DIR}"

# Show the run name in squeue (the log files keep the name they were opened with).
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  scontrol update JobId="${SLURM_JOB_ID}" JobName="${RUN_NAME}" >/dev/null 2>&1 || true
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# --- Weights & Biases --------------------------------------------------- #
if [[ ! -f .env ]]; then
  echo "warning: no .env in $(pwd); W&B will use its own defaults/login" >&2
fi

# The core config; each runner in hpc/pairs/ adjusts it for its pair.
COMMON_ARGS=(
  --dims 2 3 5 10 20 --fe-multiplier 1000 --switch-cdb 14 --updates 120
  --n-workers 46 --reward-seeds 8 --ent-coef 1e-3
  --reward-mode relative --cov-rank 4 --rubber-ruler-fraction 0.5
  --lr 3e-5 --std-lr-mult 5 --log-std-init -1.5
  --zero-mean-init --mixture-fraction 0.9
  --save-every 10 --eval-max-problems 60 --eval-reps 2
)
# Options for one trainer only (see `uv run train --ppo --help` / `uv run train --grpo --help`).
PPO_ARGS=()
GRPO_ARGS=(--group-size 8 --groups-per-update 230 --epochs 2 --target-kl 0.05)

if [[ "${TRAINER}" == ppo ]]; then
  EXTRA_ARGS=("${PPO_ARGS[@]}")
else
  EXTRA_ARGS=("${GRPO_ARGS[@]}")
fi

echo "run: ${RUN_NAME} | ${TRAIN_CMD[*]} ${ALGO1} ${ALGO2} ${PAIR_ARGS[*]-} ${CV_ARGS[*]-} | seed ${SEED} | ${MODEL_DIR}/"
"${TRAIN_CMD[@]}" "${ALGO1}" "${ALGO2}" \
  "${COMMON_ARGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  ${PAIR_ARGS[@]+"${PAIR_ARGS[@]}"} ${CV_ARGS[@]+"${CV_ARGS[@]}"} \
  --seed "${SEED}" \
  --wandb --wandb-run-name "${RUN_NAME}" \
  --out "${MODEL_DIR}/${RUN_NAME}.pt"

echo "done: ${RUN_NAME} (${SLURM_JOB_ID:-local})"
