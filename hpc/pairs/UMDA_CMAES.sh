#!/bin/bash
# UMDA -> CMAES: UMDA's smoothed mean and per-coordinate std are memory its
# population does not show, but it keeps no correlations: CMA-ES's full
# covariance has to come from the points (the rank-mu prior) and the translator.
# UMDA hands over max(20, 10 D) points, of which CMA-ES keeps its best 6-12.
#
#   hpc/pairs/UMDA_CMAES.sh [sbatch options...]       e.g. --array=1-3
set -euo pipefail
ALGO1=UMDA ALGO2=CMAES

PAIR_ARGS=(
  # Keep the core's early switch (--switch-cdb 14): a diagonal UMDA stalls on
  # rotated functions, so switching early is where CMA-ES has the most to add.
)
GRPO_PAIR_ARGS=()
PPO_PAIR_ARGS=()

source "$(dirname "$0")/../pair_runner.sh"
