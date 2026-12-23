#!/bin/bash
# SPSO -> MADDE: the swarm's memory (personal bests, and the past positions its
# velocities point away from) informs MadDE's external archive, the
# point set that DE/current-to-pbest/1 and current-to-rand/1 draw their
# difference vectors from. A population-only hand-off starts MadDE with an empty
# archive, so its first generations mutate from the population alone.
#
# The computed prior (models/prior/madde.py) fills the archive's round(2.3 N) slots
# with copies of the population; the decoder moves and stretches that cloud with one
# shift and one log-scale per coordinate (2 D numbers, 40 at D=20). The `relative`
# reward compares against the unchanged archive, so a zero action scores exactly 0.
#
#   hpc/pairs/SPSO_MADDE.sh [sbatch options...]       e.g. --array=1-3
set -euo pipefail
ALGO1=SPSO ALGO2=MADDE

PAIR_ARGS=(
  # Keep the core's early switch (--switch-cdb 14): the personal bests are most
  # spread out before the swarm collapses onto its global best, and MadDE needs
  # the remaining budget for its few, large generations.
)

source "$(dirname "$0")/../pair_runner.sh"
