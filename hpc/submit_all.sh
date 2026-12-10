#!/bin/bash
# Submit every runner in hpc/pairs/, passing the same sbatch options to each.
#
#   hpc/submit_all.sh [sbatch options...]       e.g. --array=1-3
#   TRAINER=ppo hpc/submit_all.sh
set -euo pipefail
dir="$(dirname "$0")/pairs"
for runner in "${dir}"/*.sh; do
  echo "== $(basename "${runner}" .sh)"
  "${runner}" "$@"
done
