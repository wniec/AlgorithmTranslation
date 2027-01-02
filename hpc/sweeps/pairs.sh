#!/bin/bash
# Submit every runner in hpc/pairs/, passing the same sbatch options to each.
#
#   hpc/sweeps/pairs.sh [sbatch options...]       3-fold CV x 3 seeds per fold (--array=1-9)
#   SEEDS_PER_FOLD=1 hpc/sweeps/pairs.sh          one seed on every fold (--array=1-3)
#
# Each pair's runs are a 3-fold cross-validation (CV_FOLDS, see hpc/pair_runner.sh)
# with SEEDS_PER_FOLD (default 3) training seeds on every fold, as in the MADDE -> CMAES
# ablations: 7 pairs x 9 = 63 jobs. The seeds let the report separate training noise
# (seed_sd) from the differences between folds (fold_sd).
#
# All of them go to models/sweeps/pairs/ (hpc/pair_runner.sh); analyze them with
# hpc/sweeps/pairs_eval.sh, which writes to results/sweeps/pairs/.
set -euo pipefail
dir="$(dirname "$0")/../pairs"
# Read by hpc/cv_array.sh in each runner.
export SEEDS_PER_FOLD="${SEEDS_PER_FOLD:-3}"

for runner in "${dir}"/*.sh; do
  echo "== $(basename "${runner}" .sh)"
  "${runner}" "$@"
done
