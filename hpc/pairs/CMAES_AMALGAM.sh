#!/bin/bash
# CMAES -> AMALGAM: both are full Gaussians, so the mapping is almost one-to-one.
#
#   hpc/pairs/CMAES_AMALGAM.sh [sbatch options...]    e.g. --array=1-3
set -euo pipefail
ALGO1=CMAES ALGO2=AMALGAM

PAIR_ARGS=(
  # AMaLGaM's prior is estimated from the best 35% of the points handed over, and
  # CMA-ES has only 6-12 (4 + 3 ln D): 2-4 points, i.e. a few sample directions
  # plus an isotropic blend. Copying CMA-ES's adapted covariance needs a residual
  # of much higher rank than the core's 4: rank 8 is nearly full up to D=10 and
  # keeps the action at (2 + 8) * 20 + 2 = 202 numbers at D=20.
  --cov-rank 8
  # The residual is the information here (the prior is weak), so less exploration
  # noise on the larger action; with --epochs 2 and --target-kl 0.05 a wide
  # policy on 200 coordinates would hit the KL limit early.
  --log-std-init -2.0
)
GRPO_PAIR_ARGS=()
PPO_PAIR_ARGS=()

source "$(dirname "$0")/../pair_runner.sh"
