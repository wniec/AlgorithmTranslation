#!/bin/bash

#SBATCH --job-name=algoeval
# --partition, --account and --mail-user are passed by hpc/submit.sh from .env:
#   SLURM_SCRIPT=hpc/eval.slurm hpc/submit.sh [sbatch options...] ALGO1 ALGO2 MODEL CSV [eval options...]
# `uv run eval` runs its episodes over all cores of the job; rerun it to go on after a timeout.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
ALGO1="$1" ALGO2="$2" MODEL="$3" CSV="$4"
shift 4

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs "$(dirname "${CSV}")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "eval: ${MODEL} -> ${CSV} | $*"
uv run eval "${ALGO1}" "${ALGO2}" --model "${MODEL}" --save "${CSV}" \
  --n-workers "${SLURM_CPUS_PER_TASK:-1}" "$@"
echo "done: ${CSV} (${SLURM_JOB_ID:-local})"
