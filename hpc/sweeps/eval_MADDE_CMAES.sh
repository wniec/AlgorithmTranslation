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
# as for the evals. Every cell is tested against GRID_REFERENCE (default cdb4_rank4,
# the pair's current setting) with a paired Wilcoxon test over BBOB functions; with
# cross-validated runs (the sweep's default) those are all 24 functions, each scored
# by the fold's model that never trained on it.
set -euo pipefail
cd "$(dirname "$0")/../.."

EVAL_CDBS="${EVAL_CDBS:-1 4}"
# Must match training (hpc/train.slurm's --fe-multiplier).
FE_MULTIPLIER="${FE_MULTIPLIER:-1000}"
REPS="${REPS:-2}"
GRID_REFERENCE="${GRID_REFERENCE:-cdb4_rank4}"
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
      --reference "MADDE_CMAES_grpo_${GRID_REFERENCE}_evalcdb${c}" \
      ${missing_args[@]+"${missing_args[@]}"} > /dev/null
    dirs+=("${dir}")
  done
  [[ ${#dirs[@]} -eq 0 ]] && exit 0
  # cdb x rank tables of each report's summary.csv (+ versus_reference.csv).
  GRID_REFERENCE="${GRID_REFERENCE}" "${PY}" - "${OUT}/grid.md" "${dirs[@]}" <<'EOF'
import os, sys
from pathlib import Path
import pandas as pd

out, dirs = Path(sys.argv[1]), [Path(d) for d in sys.argv[2:]]
ref_cell = os.environ["GRID_REFERENCE"]
lines = [
    "# MADDE->CMAES cdb x rank grid\n",
    "Rows: training --switch-cdb; columns: --cov-rank. Each cell: mean AOCC gain of the "
    "translated hand-off over the prior (positive = learning helps), averaged over "
    "held-out problems and seeds (folds), ± the standard deviation over seeds, and the "
    "seeds that improved. Marks (5 % level, Holm-corrected; tests over BBOB functions):\n",
    "* `*` the gain over the prior is significant (`p_fn_holm`);",
    f"* `▲` / `▼` significantly better / worse than the reference cell `{ref_cell}` "
    "(paired Wilcoxon, `p_vs_ref_holm`), which is marked `(ref)`.\n",
    "Full tables in each `evalcdb<c>/report.md`.\n",
]
for d in dirs:
    s = pd.read_csv(d / "summary.csv")
    vr = d / "versus_reference.csv"
    if vr.exists():
        s = s.merge(pd.read_csv(vr)[["variant", "diff_vs_ref", "p_vs_ref_holm"]],
                    on="variant", how="left")
    else:
        s = s.assign(diff_vs_ref=float("nan"), p_vs_ref_holm=float("nan"))
    m = s["variant"].str.extract(r"cdb([0-9.]+)_rank(\d+)(_hist)?")
    s = s.assign(cdb=m[0].astype(float), rank=m[1].astype(float).astype("Int64"),
                 hist=m[2].notna(), is_ref=s["variant"].str.contains(f"_{ref_cell}_eval"))
    s = s.dropna(subset=["cdb"])

    def cell(r):
        sd = "" if pd.isna(r.seed_sd) else f" ±{r.seed_sd:.4f}"
        mark = "*" if r.p_fn_holm < 0.05 else ""
        if r.is_ref:
            mark += " (ref)"
        elif r.p_vs_ref_holm < 0.05:
            mark += " ▲" if r.diff_vs_ref > 0 else " ▼"
        return f"{r.gain_vs_prior:+.4f}{sd} ({r.seeds_improved}){mark}"

    for hist, g in s.groupby("hist"):
        t = g.assign(cell=g.apply(cell, axis=1)).pivot(index="cdb", columns="rank", values="cell")
        t = t.sort_index()
        title = d.name.replace("evalcdb", "evaluated at --switch-cdb ")
        lines += [f"\n## {title}{' (with history)' if hist else ''}\n",
                  "| cdb \\ rank | " + " | ".join(map(str, t.columns)) + " |",
                  "|---" * (len(t.columns) + 1) + "|"]
        for cdb, row in t.iterrows():
            lines.append(f"| {cdb:g} | " + " | ".join(
                "" if pd.isna(v) else v for v in row) + " |")
        best = g.loc[g.gain_vs_prior.idxmax()]
        lines.append(f"\nHighest gain: cdb {best.cdb:g}, rank {best['rank']} "
                     f"({best.gain_vs_prior:+.4f}, p_fn_holm {best.p_fn_holm:.3g}). "
                     "Picked after the fact among all cells, so it is optimistic: trust it "
                     "when it is ▲ against the reference and its neighbours are also good.")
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
