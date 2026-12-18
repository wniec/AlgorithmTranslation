#!/bin/bash
# CMAES -> BOBYQA: CMA-ES's covariance approximates the inverse Hessian that
# BOBYQA's quadratic model needs.
#
#   hpc/pairs/CMAES_BOBYQA.sh [sbatch options...]     e.g. --array=1-3
set -euo pipefail
ALGO1=CMAES ALGO2=BOBYQA

PAIR_ARGS=(
  --dims 3 5 10 20
  --reward-seeds 1
)
GRPO_PAIR_ARGS=()
PPO_PAIR_ARGS=()

source "$(dirname "$0")/../pair_runner.sh"
