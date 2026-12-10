#!/bin/bash
# CMAES -> BOBYQA: CMA-ES's covariance approximates the inverse Hessian that
# BOBYQA's quadratic model needs.
#
#   hpc/pairs/CMAES_BOBYQA.sh [sbatch options...]     e.g. --array=1-3
set -euo pipefail
ALGO1=CMAES ALGO2=BOBYQA

PAIR_ARGS=(
  # Only the Hessian residual in the null space of BOBYQA's interpolation reaches
  # it. At D=2 the hand-off has min(6, 5) = 5 points against a full quadratic's
  # 6: one free direction, so little beyond the radius is learned. Drop D=2 and
  # keep the rest of the core's dimensions.
  --dims 3 5 10 20
  # Signed factor F diag(+1, -1, ...) F^T: the core's rank 4 = 2 positive + 2
  # negative curvature directions; a covariance gives mostly positive curvature,
  # so 4 is enough.
)
GRPO_PAIR_ARGS=()
PPO_PAIR_ARGS=()

source "$(dirname "$0")/../pair_runner.sh"
