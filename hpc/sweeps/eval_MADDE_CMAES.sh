#!/bin/bash
# Evaluate every finished sweep model (hpc/sweeps/MADDE_CMAES.sh) on the same
# held-out problems and the same switch-point distributions, so cdb and rank
# values are compared like for like: one eval job per (model, eval cdb).
#
#   hpc/sweeps/eval_MADDE_CMAES.sh [sbatch options...]
#   EVAL_CDBS="1 4 14" hpc/sweeps/eval_MADDE_CMAES.sh
#
# Writes results/sweep_MADDE_CMAES/<run>_evalcdb<c>.csv, the input of
# `uv run analyze --eval`. Existing CSVs are skipped, so rerun it as models finish.
set -euo pipefail
cd "$(dirname "$0")/../.."

EVAL_CDBS="${EVAL_CDBS:-1 4}"
# Must match training (hpc/train.slurm's --fe-multiplier).
FE_MULTIPLIER="${FE_MULTIPLIER:-1000}"
REPS="${REPS:-2}"
OUT=results/sweep_MADDE_CMAES

shopt -s nullglob
models=(models/MADDE_CMAES_grpo_cdb*.pt models/MADDE_CMAES_grpo_rank*.pt)
n=0
for model in "${models[@]}"; do
  [[ "${model}" == *_upd[0-9]*.pt ]] && continue   # intermediate checkpoints
  run="$(basename "${model}" .pt)"
  for c in ${EVAL_CDBS}; do
    csv="${OUT}/${run}_evalcdb${c}.csv"
    [[ -f "${csv}" ]] && continue
    echo "== ${run} @ cdb ${c}"
    SLURM_SCRIPT=hpc/eval.slurm hpc/submit.sh "$@" MADDE CMAES "${model}" "${csv}" \
      --switch-cdb "${c}" --fe-multiplier "${FE_MULTIPLIER}" --reps "${REPS}"
    n=$((n + 1))
  done
done
echo "submitted ${n} eval job(s)"
