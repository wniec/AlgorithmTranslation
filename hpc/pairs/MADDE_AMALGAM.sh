#!/bin/bash
# MADDE -> AMALGAM: the core config in hpc/train.slurm, unchanged.
# The hand-off carries the best min(2*D^2, 17 + 3 D^1.5) of MadDE's points (8 at
# D=2, 111 at D=10, 285 at D=20), so AMaLGaM's own estimate is already a strong
# prior and the translator learns a residual from the archive.
#
#   hpc/pairs/MADDE_AMALGAM.sh [sbatch options...]    e.g. --array=1-3
set -euo pipefail
ALGO1=MADDE ALGO2=AMALGAM

PAIR_ARGS=()
GRPO_PAIR_ARGS=()
PPO_PAIR_ARGS=()

source "$(dirname "$0")/../pair_runner.sh"
