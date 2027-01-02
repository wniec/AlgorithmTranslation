#!/bin/bash

#SBATCH --job-name=algopost
# Submitted by hpc/post_training.sh; partition, account and mail come from .env.
#   post_training.slurm eval   OUT MANIFEST [eval options...]   (array: one model per task)
#   post_training.slurm report OUT MANIFEST [eval options...]
# `eval` runs its episodes over all cores of the job; the report needs only one.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
STAGE="$1" OUT="$2" MANIFEST="$3"
shift 3

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
UV=(uv run --no-sync)

if [[ "${STAGE}" == eval ]]; then
  model="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${MANIFEST}")"
  run="$(basename "${model}" .pt)"
  IFS=_ read -r algo1 algo2 _ <<< "${run}"
  dir="${OUT}/runs/${run}"
  mkdir -p "${dir}" "${OUT}/csv"
  # A failed or cancelled rerun must not leave the old results looking current. (The
  # finished episodes in <run>.csv.partial stay, for the next run to go on from.)
  rm -f "${dir}/.done" "${OUT}/csv/${run}.csv"
  echo "eval: ${model} | $*"
  "${UV[@]}" eval "${algo1}" "${algo2}" --model "${model}" "$@" \
    --n-workers "${SLURM_CPUS_PER_TASK:-${N_WORKERS:-1}}" \
    --save "${OUT}/csv/${run}.csv" --analyze "${dir}"
  echo "$*" > "${dir}/.done"
  echo "done: ${run}"
  exit 0
fi

# --- report over every selected model ------------------------------------ #
csvs=() missing=() pairs=()
while read -r model; do
  run="$(basename "${model}" .pt)"
  csv="${OUT}/csv/${run}.csv"
  # The CSV alone is enough here: only a later figure may have failed.
  if [[ ! -f "${csv}" ]]; then missing+=("${run}"); continue; fi
  [[ -f "${OUT}/runs/${run}/.done" ]] || echo "warning: ${run}: figures incomplete, see its log" >&2
  csvs+=("${csv}")
  IFS=_ read -r algo1 algo2 _ <<< "${run}"
  [[ " ${pairs[*]-} " == *" ${algo1}_${algo2} "* ]] || pairs+=("${algo1}_${algo2}")
done < "${MANIFEST}"
if [[ ${#csvs[@]} -eq 0 ]]; then
  echo "error: no model was evaluated; see logs/algoeval-*" >&2; exit 1
fi

missing_args=()
[[ ${#missing[@]} -gt 0 ]] && missing_args=(--missing "${missing[@]}")
# REPORT_REFERENCE (exported by the submitting shell): a variant every other one is
# tested against (versus_reference.csv), as hpc/sweeps/MADDE_CMAES_ablations_eval.sh sets.
ref_args=()
[[ -n "${REPORT_REFERENCE:-}" ]] && ref_args=(--reference "${REPORT_REFERENCE}")
"${UV[@]}" python -m algorithm_translation.analysis.compare_variants "${csvs[@]}" --out-dir "${OUT}" \
  --note "eval options: $*" ${missing_args[@]+"${missing_args[@]}"} ${ref_args[@]+"${ref_args[@]}"}

for pair in "${pairs[@]}"; do
  args=() evals=()
  while read -r model; do
    run="$(basename "${model}" .pt)"
    [[ "${run}" == "${pair}"_* && -f "${OUT}/csv/${run}.csv" ]] || continue
    [[ -f "${model%.pt}.metrics.jsonl" ]] && args+=("${model}")   # training curves
    evals+=(--eval "${OUT}/csv/${run}.csv")
  done < "${MANIFEST}"
  "${UV[@]}" analyze ${args[@]+"${args[@]}"} "${evals[@]}" --out-dir "${OUT}/pairs/${pair}"
done
echo "done: ${OUT}/report.md"
