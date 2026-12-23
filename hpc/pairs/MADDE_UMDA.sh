#!/bin/bash
# MADDE -> UMDA: the control for MADDE -> AMALGAM. Both targets are EDAs with a
# computed prior and a small action, but UMDA keeps only a per-coordinate std and
# AMaLGaM a full covariance. A gain for AMALGAM but not here points to the
# covariance rather than to having a prior or a compact action.
#
#   hpc/pairs/MADDE_UMDA.sh [sbatch options...]       e.g. --array=1-3
set -euo pipefail
ALGO1=MADDE ALGO2=UMDA

# Same settings as MADDE_AMALGAM.sh (the core config), so that only the target
# differs; change both together.
PAIR_ARGS=()
GRPO_PAIR_ARGS=()
PPO_PAIR_ARGS=()

source "$(dirname "$0")/../pair_runner.sh"
