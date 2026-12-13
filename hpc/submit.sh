#!/bin/bash
# Submit hpc/train.slurm with partition/account/mail settings taken from .env.
#
#   hpc/submit.sh [sbatch options...] [ALGO1 ALGO2 TRAINER [train options...]]
#
# Options starting with '-' before the positional arguments go to sbatch; options
# after TRAINER go to `uv run train` and override the defaults in train.slurm, e.g.
#   hpc/submit.sh --array=1-5 MADDE CMAES grpo --updates 500
# Values already set in the environment override those in .env.

set -euo pipefail
cd "$(dirname "$0")/.."   # project root: .env, logs/, models/

if [[ -f .env ]]; then
  # Keep values exported in the calling shell; fill the rest from .env.
  while IFS='=' read -r key value; do
    [[ -z "${key}" || "${key}" == \#* ]] && continue
    key="${key// /}"
    [[ -n "${!key:-}" ]] && continue
    value="${value%\"}"; value="${value#\"}"
    export "${key}=${value}"
  done < <(grep -E '^[[:space:]]*[A-Za-z_][A-Za-z0-9_]*=' .env)
else
  echo "warning: no .env in $(pwd)" >&2
fi

: "${SLURM_PARTITION_NAME:?set SLURM_PARTITION_NAME in .env}"
: "${SLURM_ACCOUNT_NAME:?set SLURM_ACCOUNT_NAME in .env}"

opts=(--partition="${SLURM_PARTITION_NAME}" --account="${SLURM_ACCOUNT_NAME}")
if [[ -n "${SLURM_MAIL_USER:-}" ]]; then
  opts+=(--mail-type=BEGIN,END,FAIL --mail-user="${SLURM_MAIL_USER}")
fi

sbatch_args=()
while [[ $# -gt 0 && "$1" == -* ]]; do
  sbatch_args+=("$1"); shift
done

mkdir -p logs
# SLURM_SCRIPT picks another job script (e.g. hpc/eval.slurm); default: training.
exec sbatch "${opts[@]}" ${sbatch_args[@]+"${sbatch_args[@]}"} "${SLURM_SCRIPT:-hpc/train.slurm}" "$@"
