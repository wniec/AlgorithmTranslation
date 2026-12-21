#!/bin/bash
# Submit every runner in hpc/pairs/, passing the same sbatch options to each.
#
#   hpc/submit_all.sh [sbatch options...]       e.g. --array=1-3
#   TRAINER=ppo hpc/submit_all.sh
#   hpc/submit_all.sh --use-history --array=1-3
#
# --use-history trains every pair with the source's evaluation history as extra
# encoder input; those runs are tagged "hist" (e.g. MADDE_CMAES_grpo_hist_s1),
# so they don't overwrite the plain runs.
#
# All of them go to models/sweeps/pairs/ (hpc/pair_runner.sh); analyze them with
# SWEEP=pairs hpc/post_training.sh, which writes to results/sweeps/pairs/.
set -euo pipefail
dir="$(dirname "$0")/pairs"

sbatch_args=() train_args=()
for a in "$@"; do
  if [[ "${a}" == --use-history ]]; then
    train_args=(--use-history)
    export RUN_TAG="${RUN_TAG:+${RUN_TAG}_}hist"
  else
    sbatch_args+=("${a}")
  fi
done

for runner in "${dir}"/*.sh; do
  echo "== $(basename "${runner}" .sh)"
  if [[ ${#train_args[@]} -gt 0 ]]; then
    "${runner}" ${sbatch_args[@]+"${sbatch_args[@]}"} -- "${train_args[@]}"
  else
    "${runner}" ${sbatch_args[@]+"${sbatch_args[@]}"}
  fi
done
