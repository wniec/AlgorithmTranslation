#!/bin/bash
# SPSO -> MADDE: the swarm's memory (personal bests, and the past positions its
# velocities point away from) is decoded into MadDE's external archive, the
# point set that DE/current-to-pbest/1 and current-to-rand/1 draw their
# difference vectors from. A population-only hand-off starts MadDE with an empty
# archive, so its first generations mutate from the population alone.
#
# MadDE has no computed prior (models/prior): the decoder writes the archive
# directly, round(2.3 N) points of D coordinates, and the `relative` reward
# compares it against the population-only hand-off. Under --zero-mean-init a
# zero action puts every archive point at the population centre, which is not
# the same as that baseline (an empty archive), so the reward can start below 0.
# MadDE's default population is 2 D^2 (800 at D=20), so the action is large
# (~37k numbers at D=20).
#
#   hpc/pairs/SPSO_MADDE.sh [sbatch options...]       e.g. --array=1-3
set -euo pipefail
ALGO1=SPSO ALGO2=MADDE

PAIR_ARGS=(
  # Keep the core's early switch (--switch-cdb 14): the personal bests are most
  # spread out before the swarm collapses onto its global best, and MadDE needs
  # the remaining budget for its few, large generations.
  # Keep the core's --log-std-init -1.5: the archive is decoded absolutely, not
  # as a residual, and over this many coordinates more noise would mostly scatter
  # the archive rather than explore.
)
GRPO_PAIR_ARGS=()
PPO_PAIR_ARGS=()

source "$(dirname "$0")/../pair_runner.sh"
