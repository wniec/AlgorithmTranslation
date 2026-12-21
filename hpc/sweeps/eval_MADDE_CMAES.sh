#!/bin/bash
# Evaluate every finished model of the MADDE -> CMAES grid sweep
# (hpc/sweeps/MADDE_CMAES.sh) on the same held-out problems and the same
# switch-point distributions, so the cdb x rank cells are compared like for like:
# one eval job per (model, eval cdb).
#
#   hpc/sweeps/eval_MADDE_CMAES.sh [sbatch options...]       # submit the evals
#   hpc/sweeps/eval_MADDE_CMAES.sh report                    # compare them (local)
#   EVAL_CDBS="1 4 14" hpc/sweeps/eval_MADDE_CMAES.sh
#
# Folders (sweep MADDE_CMAES_grid):
#   models/sweeps/MADDE_CMAES_grid/             the models
#   results/sweeps/MADDE_CMAES_grid/csv/<run>_evalcdb<c>.csv   one per (model, eval
#                                               cdb), the input of `uv run analyze --eval`
#   results/sweeps/MADDE_CMAES_grid/evalcdb<c>/ `report`: report.md, summary.csv, ...
#   results/sweeps/MADDE_CMAES_grid/grid.md     `report`: gain over the prior as
#                                               cdb x rank tables, one per eval cdb
# Existing CSVs are skipped, so rerun it as models finish.
#
# `report` runs compare_variants once per eval cdb: it only compares runs scored on
# the same episodes, and each eval cdb gives different ones. Use the same EVAL_CDBS
# as for the evals.
set -euo pipefail
cd "$(dirname "$0")/../.."

EVAL_CDBS="${EVAL_CDBS:-1 4}"
# Must match training (hpc/train.slurm's --fe-multiplier).
FE_MULTIPLIER="${FE_MULTIPLIER:-1000}"
REPS="${REPS:-2}"
MODELS=models/sweeps/MADDE_CMAES_grid
OUT=results/sweeps/MADDE_CMAES_grid
PY="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"

shopt -s nullglob
models=()
for m in "${MODELS}"/*.pt; do
  [[ "${m}" =~ _upd[0-9]+\.pt$ ]] || models+=("${m}")   # skip intermediate checkpoints
done
if [[ ${#models[@]} -eq 0 ]]; then
  echo "error: no models in ${MODELS}/ yet" >&2; exit 1
fi

if [[ "${1:-}" == report ]]; then
  dirs=()
  for c in ${EVAL_CDBS}; do
    csvs=() missing=()
    for m in "${models[@]}"; do
      csv="${OUT}/csv/$(basename "${m}" .pt)_evalcdb${c}.csv"
      if [[ -f "${csv}" ]]; then csvs+=("${csv}"); else missing+=("$(basename "${m}" .pt)"); fi
    done
    if [[ ${#csvs[@]} -eq 0 ]]; then
      echo "== eval cdb ${c}: no CSVs yet, skipped"; continue
    fi
    dir="${OUT}/evalcdb${c}"
    echo "== eval cdb ${c}: ${#csvs[@]} CSV(s) -> ${dir}/report.md"
    missing_args=()
    [[ ${#missing[@]} -gt 0 ]] && missing_args=(--missing "${missing[@]}")
    "${PY}" -m algorithm_translation.analysis.compare_variants "${csvs[@]}" --out-dir "${dir}" \
      --note "MADDE->CMAES cdb x rank grid, evaluated at --switch-cdb ${c}" \
      ${missing_args[@]+"${missing_args[@]}"} > /dev/null
    dirs+=("${dir}")
  done
  [[ ${#dirs[@]} -eq 0 ]] && exit 0
  # cdb x rank tables of each report's summary.csv.
  "${PY}" - "${OUT}/grid.md" "${dirs[@]}" <<'EOF'
import re, sys
from pathlib import Path
import pandas as pd

out, dirs = Path(sys.argv[1]), [Path(d) for d in sys.argv[2:]]
lines = [
    "# MADDE->CMAES cdb x rank grid\n",
    "Mean AOCC gain of the translated hand-off over the prior (positive = learning "
    "helps), averaged over held-out problems and seeds; `seeds improved` in brackets. "
    "Rows: training --switch-cdb; columns: --cov-rank. Full tables in each "
    "`evalcdb<c>/report.md`.\n",
]
for d in dirs:
    s = pd.read_csv(d / "summary.csv")
    m = s["variant"].str.extract(r"cdb([0-9.]+)_rank(\d+)(_hist)?")
    s = s.assign(cdb=m[0].astype(float), rank=m[1].astype(float).astype("Int64"),
                 hist=m[2].notna()).dropna(subset=["cdb"])
    for hist, g in s.groupby("hist"):
        cell = g.apply(lambda r: f"{r.gain_vs_prior:+.4f} ({r.seeds_improved})", axis=1)
        t = g.assign(cell=cell).pivot(index="cdb", columns="rank", values="cell").sort_index()
        title = d.name.replace("evalcdb", "evaluated at --switch-cdb ")
        lines += [f"\n## {title}{' (with history)' if hist else ''}\n",
                  "| cdb \\ rank | " + " | ".join(map(str, t.columns)) + " |",
                  "|---" * (len(t.columns) + 1) + "|"]
        for cdb, row in t.iterrows():
            lines.append(f"| {cdb:g} | " + " | ".join(
                "" if pd.isna(v) else v for v in row) + " |")
        best = g.loc[g.gain_vs_prior.idxmax()]
        lines.append(f"\nBest cell: cdb {best.cdb:g}, rank {best['rank']} "
                     f"({best.gain_vs_prior:+.4f}, p_holm {best.p_holm:.3g}).")
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"== grid tables -> {out}")
EOF
  exit 0
fi

n=0
for m in "${models[@]}"; do
  run="$(basename "${m}" .pt)"
  for c in ${EVAL_CDBS}; do
    csv="${OUT}/csv/${run}_evalcdb${c}.csv"
    [[ -f "${csv}" ]] && continue
    echo "== ${run} @ cdb ${c}"
    SLURM_SCRIPT=hpc/eval.slurm hpc/submit.sh "$@" MADDE CMAES "${m}" "${csv}" \
      --switch-cdb "${c}" --fe-multiplier "${FE_MULTIPLIER}" --reps "${REPS}"
    n=$((n + 1))
  done
done
echo "submitted ${n} eval job(s)"
