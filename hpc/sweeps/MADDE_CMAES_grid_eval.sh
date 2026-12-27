#!/bin/bash
# Post-training for the MADDE -> CMAES grid sweep (hpc/sweeps/MADDE_CMAES_grid.sh):
# evaluates every finished model once, at the --switch-cdb it was trained with (read
# from its checkpoint), each problem repeated with REPS (default 5) optimizer seeds.
# Runs hpc/post_training.sh on the sweep: one eval job per model, plus a report job.
#
#   hpc/sweeps/MADDE_CMAES_grid_eval.sh [sbatch options...]       # submit the evals
#   hpc/sweeps/MADDE_CMAES_grid_eval.sh report                    # grid table (local)
#   FORCE=1 hpc/sweeps/MADDE_CMAES_grid_eval.sh                   # redo evaluated models
#   EVAL_CDBS="1 4" hpc/sweeps/MADDE_CMAES_grid_eval.sh           # optional, see below
#
# Folders (sweep MADDE_CMAES_grid):
#   models/sweeps/MADDE_CMAES_grid/                  the models
#   results/sweeps/MADDE_CMAES_grid/own_cdb/         every model at its training cdb:
#     csv/<run>.csv          the episodes, the input of `uv run analyze --eval`
#     runs/<run>/            figures and tables of one model
#     pairs/MADDE_CMAES/     all runs overlaid (training curves, episodes)
#     report.md, *.csv       compare_variants over all cells
#     by_cdb/cdb<c>/         `report`: compare_variants over the ranks of one cdb
#   results/sweeps/MADDE_CMAES_grid/grid.md          `report`: gain over the prior as a
#                                                    cdb x rank table
# Models already evaluated with the same options are skipped, so rerun it as models
# finish. The report job runs by itself when the evals end; `report` (run it after
# them) adds by_cdb/ and grid.md.
#
# What is comparable: models trained at one cdb share the same episodes, so `report`
# tests each rank against the reference rank of GRID_REFERENCE (default cdb4_rank4,
# so rank 4) at the same cdb, with a paired Wilcoxon test over BBOB functions. Models
# trained at different cdbs switch at different points, so a difference between rows
# mixes the model with how much there is to gain at those points; the all-cells
# report.md warns about it. With cross-validated runs (the sweep's default) the
# functions are all 24, each scored by the fold's model that never trained on it.
#
# To compare the rows like for like, EVAL_CDBS="1 4" evaluates every model at each
# listed cdb instead (one job per model and cdb), into evalcdb<c>/, and tests every
# cell against GRID_REFERENCE. Give `report` the same EVAL_CDBS.
set -euo pipefail
cd "$(dirname "$0")/../.."

EVAL_CDBS="${EVAL_CDBS:-own}"   # own: each model at its training cdb
# Must match training (hpc/train.slurm's --fe-multiplier).
FE_MULTIPLIER="${FE_MULTIPLIER:-1000}"
REPS="${REPS:-5}"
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

# Where the evaluations at cdb $1 (or "own") go.
eval_dir() { if [[ "$1" == own ]]; then echo "${OUT}/own_cdb"; else echo "${OUT}/evalcdb$1"; fi; }

# compare <csv dir> <out dir> <note> <reference cell> <model>...
compare() {
  local csv_dir="$1" dir="$2" note="$3" ref="$4" m csv csvs=() missing=() missing_args=()
  shift 4
  for m in "$@"; do
    csv="${csv_dir}/$(basename "${m}" .pt).csv"
    if [[ -f "${csv}" ]]; then csvs+=("${csv}"); else missing+=("$(basename "${m}" .pt)"); fi
  done
  if [[ ${#csvs[@]} -eq 0 ]]; then echo "== ${note}: no CSVs yet, skipped"; return; fi
  echo "== ${note}: ${#csvs[@]} CSV(s) -> ${dir}/report.md"
  [[ ${#missing[@]} -gt 0 ]] && missing_args=(--missing "${missing[@]}")
  rm -f "${dir}/versus_reference.csv"   # not rewritten when the reference is missing
  "${PY}" -m algorithm_translation.analysis.compare_variants "${csvs[@]}" --out-dir "${dir}" \
    --note "MADDE->CMAES cdb x rank grid, ${note}" --reference "MADDE_CMAES_grpo_${ref}" \
    ${missing_args[@]+"${missing_args[@]}"} > /dev/null
  dirs+=("${dir}")
}

if [[ "${1:-}" == report ]]; then
  dirs=()
  for c in ${EVAL_CDBS}; do
    dir="$(eval_dir "${c}")"
    if [[ "${c}" != own ]]; then
      compare "${dir}/csv" "${dir}" "evaluated at --switch-cdb ${c}" "${GRID_REFERENCE}" "${models[@]}"
      continue
    fi
    # One comparison per training cdb: only those models share their episodes.
    for t in $(printf '%s\n' "${models[@]}" | sed -nE 's/.*_cdb([0-9.]+)_rank.*/\1/p' | sort -gu); do
      row=()
      for m in "${models[@]}"; do [[ "${m}" == *_cdb"${t}"_rank* ]] && row+=("${m}"); done
      compare "${dir}/csv" "${dir}/by_cdb/cdb${t}" "trained and evaluated at --switch-cdb ${t}" \
        "cdb${t}_${GRID_REFERENCE#*_}" "${row[@]}"
    done
  done
  [[ ${#dirs[@]} -eq 0 ]] && exit 0
  # cdb x rank tables of each report's summary.csv (+ versus_reference.csv).
  GRID_REFERENCE="${GRID_REFERENCE}" "${PY}" - "${OUT}/grid.md" "${dirs[@]}" <<'EOF'
import os, sys
from pathlib import Path
import pandas as pd

out, dirs = Path(sys.argv[1]), [Path(d) for d in sys.argv[2:]]
OWN = "each model evaluated at its training --switch-cdb"
ref_cell = os.environ["GRID_REFERENCE"]
lines = [
    "# MADDE->CMAES cdb x rank grid\n",
    "Rows: training --switch-cdb; columns: --cov-rank. Each cell: mean AOCC gain of the "
    "translated hand-off over the prior (positive = learning helps), averaged over "
    "held-out problems and seeds, ± the standard deviation between training seeds of one "
    "fold (absent with one seed per fold), and the models that "
    "improved. Report the reference cell, provided it was fixed without looking at held-out results. Picking the highest cell afterwards, on these same problems, would "
    "overstate it. Marks (5 % level, Holm-corrected; tests over BBOB functions):\n",
    "* `*` the gain over the prior is significant (`p_fn_holm`);",
    "* `▲` / `▼` significantly better / worse than the reference cell, marked `(ref)` "
    "(paired Wilcoxon, `p_vs_ref_holm`).\n",
]
tables = {}  # title -> summaries
for d in dirs:
    own = d.parent.name == "by_cdb"
    s = pd.read_csv(d / "summary.csv")
    vr = d / "versus_reference.csv"
    if vr.exists():
        s = s.merge(pd.read_csv(vr)[["variant", "diff_vs_ref", "p_vs_ref_holm"]],
                    on="variant", how="left")
        # The paired test is over functions, so it says nothing about the mixtures.
        s.loc[s["set"] != "BBOB", ["diff_vs_ref", "p_vs_ref_holm"]] = float("nan")
    else:
        s = s.assign(diff_vs_ref=float("nan"), p_vs_ref_holm=float("nan"))
    m = s["variant"].str.extract(r"cdb([0-9.]+)_rank(\d+)(_hist)?")
    s = s.assign(cdb=m[0].astype(float), rank=m[1].astype(float).astype("Int64"),
                 hist=m[2].notna())
    s = s.dropna(subset=["cdb"])
    # At its own cdb each row has its own reference: the reference cell's rank.
    ref = f"{d.name}_{ref_cell.split('_', 1)[1]}" if own else ref_cell
    s["is_ref"] = s["variant"].str.endswith(f"_{ref}")
    title = OWN if own else d.name.replace("evalcdb", "evaluated at --switch-cdb ")
    tables.setdefault(title, []).append(s)

for title, parts in tables.items():
    s = pd.concat(parts, ignore_index=True)

    def cell(r):
        sd = "" if pd.isna(r.seed_sd) else f" ±{r.seed_sd:.4f}"
        mark = "*" if r.p_fn_holm < 0.05 else ""
        if r.is_ref:
            mark += " (ref)"
        elif r.p_vs_ref_holm < 0.05:
            mark += " ▲" if r.diff_vs_ref > 0 else " ▼"
        return f"{r.gain_vs_prior:+.4f}{sd} ({r.seeds_improved}){mark}"

    for (problem_set, hist), g in s.groupby(["set", "hist"]):
        t = g.assign(cell=g.apply(cell, axis=1)).pivot(index="cdb", columns="rank", values="cell")
        t = t.sort_index()
        lines += [f"\n## {title}, {problem_set}{' (with history)' if hist else ''}\n",
                  "| cdb \\ rank | " + " | ".join(map(str, t.columns)) + " |",
                  "|---" * (len(t.columns) + 1) + "|"]
        note = "Full tables: `evalcdb<c>/report.md`."
        if title == OWN:
            note = ("The reference is the same rank in every row, and the tests stay within a "
                    "row (Holm per row). Rows switch at different points, so compare ranks "
                    "along a row; a difference between rows is not only the model's. "
                    "Full tables: `own_cdb/by_cdb/cdb<c>/report.md`.")
        for cdb, row in t.iterrows():
            lines.append(f"| {cdb:g} | " + " | ".join(
                "" if pd.isna(v) else v for v in row) + " |")
        lines.append(f"\n{note}")
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"== grid tables -> {out}")
EOF
  exit 0
fi

for c in ${EVAL_CDBS}; do
  dir="$(eval_dir "${c}")"
  echo "== eval cdb: ${c} -> ${dir}/"
  # At their own cdb the cells do not share episodes, so no reference over all of them.
  ref="MADDE_CMAES_grpo_${GRID_REFERENCE}" cdb_args=(--switch-cdb "${c}")
  [[ "${c}" == own ]] && ref="" cdb_args=()
  SWEEP=MADDE_CMAES_grid OUT="${dir}" REPORT_REFERENCE="${ref}" \
    hpc/post_training.sh "$@" -- ${cdb_args[@]+"${cdb_args[@]}"} \
    --fe-multiplier "${FE_MULTIPLIER}" --reps "${REPS}"
done
echo "when the jobs end: hpc/sweeps/MADDE_CMAES_grid_eval.sh report  (-> ${OUT}/grid.md)"
