#!/bin/bash
# SPSO -> CMAES: velocities and personal bests carry search direction and spread
# that a population-only hand-off loses.
#
#   hpc/pairs/SPSO_CMAES.sh [sbatch options...]       e.g. --array=1-3
set -euo pipefail
ALGO1=SPSO ALGO2=CMAES

PAIR_ARGS=(
  # Keep the core's early switch (--switch-cdb 14): the velocities are most
  # informative before the swarm collapses onto its global best.
  # The prior already uses the personal bests, so what remains to learn is mostly
  # the direction (mean shift): more exploration than the core's -1.5.
  --log-std-init -1.0
)
GRPO_PAIR_ARGS=()
PPO_PAIR_ARGS=()

source "$(dirname "$0")/../pair_runner.sh"
