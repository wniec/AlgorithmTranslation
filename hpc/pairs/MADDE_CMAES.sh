#!/bin/bash
# MADDE -> CMAES: MadDE's external archive (a point set of replaced parents)
# informs CMA-ES's covariance on top of the computed rank-mu prior.
#
#   hpc/pairs/MADDE_CMAES.sh [sbatch options...]      e.g. --array=1-3
set -euo pipefail
ALGO1=MADDE ALGO2=CMAES

PAIR_ARGS=(
  # CMA-ES keeps only its best 4 + 3 ln D points (6-12), so unlike MADDE -> AMALGAM
  # almost all of MadDE's population is dropped and the archive is the main extra
  # signal. It starts empty and fills only as trials replace parents, and MadDE
  # starts with 2*D^2 points (800 at D=20: ~25 generations in the whole budget),
  # so the core's --switch-cdb 14 puts most switches before it holds anything.
  --switch-cdb 4
)
GRPO_PAIR_ARGS=()
PPO_PAIR_ARGS=()

source "$(dirname "$0")/../pair_runner.sh"
