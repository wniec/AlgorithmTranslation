#!/bin/bash

#SBATCH --job-name=algotrans
#SBATCH --partition=<ADD>              # queue/partition, e.g. plgrid-gpu-a100 / gpu
#SBATCH --account=<ADD>                # grant / project account to charge
#SBATCH --nodes=1
#SBATCH --ntasks=1                     # one training process; parallelism is via --n-workers, not MPI
#SBATCH --cpus-per-task=32              # 30 rollout workers + main + headroom; keep >= (--n-workers + 1)
#SBATCH --mem-per-cpu=4G
#SBATCH --time=48:00:00                # 1000 updates; adjust to your measured s/upd (watch the tqdm bar)
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL           # optional: drop these two lines if your cluster has no mail
#SBATCH --mail-user=<ADD>

set -euo pipefail

# --- what to train ------------------------------------------------------ #
ALGO1="${1:-${ALGO1:-MADDE}}"         # first optimizer (algo_a)
ALGO2="${2:-${ALGO2:-CMAES}}"       # second optimizer (algo_b)
TRAINER="${3:-${TRAINER:-grpo}}"     # ppo | grpo

case "${TRAINER,,}" in
  ppo)  TRAINER=ppo ;;
  grpo) TRAINER=grpo ;;
  *) echo "error: TRAINER must be 'ppo' or 'grpo', got '${TRAINER}'" >&2; exit 2 ;;
esac
TRAIN_CMD=(uv run train "--${TRAINER}")

SEED="${SLURM_ARRAY_TASK_ID:-42}"
RUN_NAME="${ALGO1}_${ALGO2}_${TRAINER}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  RUN_NAME="${RUN_NAME}_s${SEED}"
fi

# --- run from the project directory ------------------------------------- #
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs models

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

COMMON_ARGS=(
  --dims 2 3 5 10 --fe-multiplier 1000 --switch-cdb 14 --updates 1000
  --n-workers 30 --reward-seeds 4 --ent-coef 1e-3
  --reward-mode relative --cov-rank 4 --rubber-ruler-fraction 0.5
  --lr 1e-4 --std-lr-mult 5 --log-std-init -1.5
  --zero-mean-init --mixture-fraction 0.9
)
# Options for one trainer only (see `uv run train --ppo --help` / `uv run train --grpo --help`).
PPO_ARGS=()
GRPO_ARGS=(--group-size 5 --groups-per-update 128
           --epochs 8 --target-kl 0.05
           )

if [[ "${TRAINER}" == ppo ]]; then
  EXTRA_ARGS=("${PPO_ARGS[@]}")
else
  EXTRA_ARGS=("${GRPO_ARGS[@]}")
fi

echo "run: ${RUN_NAME} | ${TRAIN_CMD[*]} ${ALGO1} ${ALGO2} | seed ${SEED}"
"${TRAIN_CMD[@]}" "${ALGO1}" "${ALGO2}" \
  "${COMMON_ARGS[@]}" "${EXTRA_ARGS[@]}" \
  --seed "${SEED}" \
  --wandb --wandb-run-name "${RUN_NAME}" \
  --out "models/${RUN_NAME}.pt"

echo "done: ${RUN_NAME} (${SLURM_JOB_ID:-local})"
