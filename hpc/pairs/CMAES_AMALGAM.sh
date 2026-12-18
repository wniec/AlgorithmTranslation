#!/bin/bash
# CMAES -> AMALGAM: both are full Gaussians, so the mapping is almost one-to-one.
#
#   hpc/pairs/CMAES_AMALGAM.sh [sbatch options...]    e.g. --array=1-3
set -euo pipefail
ALGO1=CMAES ALGO2=AMALGAM

PAIR_ARGS=(
  # AMaLGaM's prior is CMA-ES's own search distribution (mean, sigma^2 C;
  # models/prior/source.py), so the residual only corrects an already adapted
  # covariance: the core's rank 4 is enough, and less exploration noise suits a
  # strong prior.
  --log-std-init -2.0
)
GRPO_PAIR_ARGS=()
PPO_PAIR_ARGS=()

source "$(dirname "$0")/../pair_runner.sh"
