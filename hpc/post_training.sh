#!/bin/bash
# Everything after training, for all finished models: evaluate each on the held-out
# problems, analyze it, then compare all runs in one report.
#
#   hpc/post_training.sh [sbatch options...] [models...] [-- eval options...]
#
#   hpc/post_training.sh                                  # every model in models/
#   hpc/post_training.sh models/MADDE_CMAES_grpo*_s?.pt   # only these
#   hpc/post_training.sh --time=08:00:00 -- --switch-cdb 4 --reps 10
#   LOCAL=1 hpc/post_training.sh -- --max-problems 10     # no Slurm, one by one
#   SWEEP=pairs hpc/post_training.sh                      # one sweep's models
#   SWEEP=MADDE_CMAES_ablations hpc/post_training.sh -- --switch-cdb 4   # figures per model
#
# Sweeps: SWEEP=<name> takes the models in models/sweeps/<name>/ (where the
# sweep scripts save them: pairs, MADDE_CMAES_ablations) and writes
# to results/sweeps/<name>/ (OUT still overrides it). With no SWEEP and no models
# given, it takes models/*.pt as before. SWEEP=list prints the sweeps found.
#
# Submits a job array (one task per model) and a report job that waits for it.
# An evaluation runs over the job's cores (--cpus-per-task=N changes them) and keeps its
# finished episodes, so one that hit the time limit goes on when this is rerun.
# Rerun it any time: models already done with the same options are not evaluated
# again (FORCE=1 redoes them), and the report covers all selected models.
# sbatch options need the --name=value form.
# Installs nothing: it runs in the existing .venv (or UV_PROJECT_ENVIRONMENT).
#
# By default each model is evaluated at its own --switch-cdb. To compare variants
# trained with different ones, fix it with `-- --switch-cdb C` (the report warns).
#
# Output, in OUT (default results/post_training, or results/sweeps/<SWEEP>):
#   report.md, *.csv         gain over the prior per run, pair, function, dimension
#   runs/<run>/              figures and tables of one model 
#   pairs/<A>_<B>/           all runs of a pair overlaid
#   csv/<run>.csv            the episodes behind them
set -euo pipefail
cd "$(dirname "$0")/.."

SWEEP="${SWEEP:-}"
if [[ "${SWEEP}" == list ]]; then
  shopt -s nullglob
  for d in models/sweeps/*/; do
    n=0
    for m in "${d}"*.pt; do [[ "${m}" =~ _upd[0-9]+\.pt$ ]] || n=$((n + 1)); done
    echo "$(basename "${d}"): ${n} model(s) -> results/sweeps/$(basename "${d}")"
  done
  exit 0
fi
if [[ -n "${SWEEP}" ]]; then
  [[ -d "models/sweeps/${SWEEP}" ]] || {
    echo "error: no models/sweeps/${SWEEP}/ (SWEEP=list shows the sweeps)" >&2; exit 2; }
  OUT="${OUT:-results/sweeps/${SWEEP}}"
fi
OUT="${OUT:-results/post_training}"
# Must match training (hpc/train.slurm's --fe-multiplier).
# With --mixture-fraction 0.9 a test set holds 720 BBOB problems and 6480 mixtures of them.
# Every BBOB problem is evaluated, and the same random mixtures for every model of a split;
# `-- --max-mixtures 100000` evaluates them all.
EVAL_ARGS=(--fe-multiplier 1000 --reps 5 --max-mixtures 480)

sbatch_args=() models=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --) shift; EVAL_ARGS+=("$@"); break ;;
    --array*|-a*|--dependency*|-d*) echo "error: $1 is set by this script" >&2; exit 2 ;;
    -*) sbatch_args+=("$1") ;;
    *) models+=("$1") ;;
  esac
  shift
done
if [[ ${#models[@]} -eq 0 ]]; then
  shopt -s nullglob
  if [[ -n "${SWEEP}" ]]; then
    models=(models/sweeps/"${SWEEP}"/*.pt)
  else
    models=(models/*.pt)
  fi
fi

selected=() todo=()
for model in ${models[@]+"${models[@]}"}; do
  run="$(basename "${model}" .pt)"
  [[ "${run}" =~ _upd[0-9]+$ ]] && continue   # intermediate checkpoints
  if [[ ! "${run}" =~ ^[A-Z]+_[A-Z]+_grpo(_|$) ]]; then
    echo "skip ${model}: not named <A>_<B>_grpo..." >&2; continue
  fi
  [[ -f "${model}" ]] || { echo "error: no such model: ${model}" >&2; exit 2; }
  selected+=("${model}")
  done_file="${OUT}/runs/${run}/.done"
  if [[ -z "${FORCE:-}" && "${done_file}" -nt "${model}" \
        && "$(cat "${done_file}")" == "${EVAL_ARGS[*]}" ]]; then
    echo "done already: ${run}"
  else
    todo+=("${model}")
    # An interrupted evaluation is continued from its .partial file, unless redone.
    [[ -z "${FORCE:-}" ]] || rm -f "${OUT}/csv/${run}.csv.partial"
  fi
done
if [[ ${#selected[@]} -eq 0 ]]; then
  echo "error: no finished models to analyze" >&2; exit 1
fi
if [[ -z "${LOCAL:-}" ]] && ! command -v sbatch >/dev/null; then
  echo "error: no sbatch here; use LOCAL=1 to run without Slurm" >&2; exit 1
fi

# Use the environment training already runs in, and never install anything: neither
# this script nor its jobs call uv, so they cannot fill a quota with packages.
VENV="${UV_PROJECT_ENVIRONMENT:-.venv}"
for tool in python eval analyze; do
  [[ -x "${VENV}/bin/${tool}" ]] || {
    echo "error: ${VENV}/bin/${tool} not found. Set UV_PROJECT_ENVIRONMENT to the" \
      "environment that training uses; nothing was installed or submitted." >&2; exit 1; }
done
export UV_PROJECT_ENVIRONMENT="${VENV}"
"${VENV}/bin/python" -c 'import sys; from importlib.util import find_spec as f
sys.exit(f("plotly") is None)' ||
  { echo "error: plotly is not installed in ${VENV}, and every report needs it: run" \
      "\`uv sync\` there once; nothing was submitted." >&2; exit 1; }

mkdir -p "${OUT}/manifests"
manifest="$(mktemp "${OUT}/manifests/$(date +%Y%m%d-%H%M%S)-XXXX")"
printf '%s\n' "${selected[@]}" > "${manifest}.all"
printf '%s\n' ${todo[@]+"${todo[@]}"} > "${manifest}"
job=hpc/post_training.slurm
echo "${#selected[@]} model(s), ${#todo[@]} to evaluate | eval options: ${EVAL_ARGS[*]}"

if [[ -n "${LOCAL:-}" ]]; then
  for ((i = 0; i < ${#todo[@]}; i++)); do
    SLURM_ARRAY_TASK_ID=$i bash "${job}" eval "${OUT}" "${manifest}" "${EVAL_ARGS[@]}" \
      || echo "FAILED: ${todo[$i]}" >&2
  done
  exec bash "${job}" report "${OUT}" "${manifest}.all" "${EVAL_ARGS[@]}"
fi

submit() { SLURM_SCRIPT="${job}" hpc/submit.sh --parsable ${sbatch_args[@]+"${sbatch_args[@]}"} "$@"; }
dependency=()
if [[ ${#todo[@]} -gt 0 ]]; then
  id="$(submit --array="0-$((${#todo[@]} - 1))" --job-name=algoeval \
    --output=logs/%x-%A_%a.out --error=logs/%x-%A_%a.err \
    eval "${OUT}" "${manifest}" "${EVAL_ARGS[@]}")"
  id="${id%%;*}"   # "<id>;<cluster>" on multi-cluster setups
  echo "evaluation: job array ${id}"
  # afterany: still report on the models that worked if some fail.
  dependency=(--dependency="afterany:${id}")
fi
id="$(submit ${dependency[@]+"${dependency[@]}"} --job-name=algoreport --cpus-per-task=1 --mem=8G \
  report "${OUT}" "${manifest}.all" "${EVAL_ARGS[@]}")"
echo "report: job ${id%%;*} -> ${OUT}/report.md"
