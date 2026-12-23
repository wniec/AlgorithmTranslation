#!/bin/bash
# Evaluate the pairs study (hpc/sweeps/pairs.sh): every model in
# models/sweeps/pairs/ on its held-out functions (with cross-validation, each
# fold's model on the fold it never trained on), then one report over all pairs.
#
#   hpc/sweeps/pairs_eval.sh [sbatch options...] [models...] [-- eval options...]
#   hpc/sweeps/pairs_eval.sh models/sweeps/pairs/MADDE_CMAES_grpo_s?.pt   # one pair
#   FORCE=1 hpc/sweeps/pairs_eval.sh             # re-evaluate models already done
#
# Each pair is evaluated at its own --switch-cdb (the one it was trained with).
# Submits an eval job array and a report job that waits for it; rerun it as models
# finish. Output in results/sweeps/pairs/: report.md, *.csv, runs/<run>/ (figures
# per model), pairs/<A>_<B>/ (all runs of a pair). This is hpc/post_training.sh
# with SWEEP=pairs; see there for the options.
set -euo pipefail
cd "$(dirname "$0")/../.."
SWEEP=pairs exec hpc/post_training.sh "$@"
