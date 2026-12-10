#!/bin/bash
# AMALGAM -> CMAES: the reverse Gaussian hand-off; the translator also has to set
# CMA-ES's step size and evolution paths, which AMaLGaM does not have.
#
#   hpc/pairs/AMALGAM_CMAES.sh [sbatch options...]    e.g. --array=1-3
set -euo pipefail
ALGO1=AMALGAM ALGO2=CMAES

PAIR_ARGS=(
  # AMaLGaM samples 17 + 3 D^1.5 points per generation (111 at D=10, 285 at D=20):
  # the core's early switch (cdb 14) lands within its first few generations,
  # before its covariance memory and anticipated mean shift have adapted.
  --switch-cdb 4
  # Same reason as CMAES -> AMALGAM: transfer a nearly full-rank covariance.
  --cov-rank 8
)
GRPO_PAIR_ARGS=()
PPO_PAIR_ARGS=()

source "$(dirname "$0")/../pair_runner.sh"
