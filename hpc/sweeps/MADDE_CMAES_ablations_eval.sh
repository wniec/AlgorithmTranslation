#!/bin/bash
# Post-training for the MADDE -> CMAES ablations (hpc/sweeps/MADDE_CMAES_ablations.sh).
# Runs hpc/post_training.sh on the sweep: eval jobs per model, plus a report job.
#
#   hpc/sweeps/MADDE_CMAES_ablations_eval.sh [sbatch options...] [-- eval options...]
#   hpc/sweeps/MADDE_CMAES_ablations_eval.sh report                # ablation tables (local)
#   FORCE=1 hpc/sweeps/MADDE_CMAES_ablations_eval.sh               # redo evaluated models
#
# What each ablation is scored on, so that its runs share their episodes:
#   rank, bbob, cov_only, dims
#                every model at its training --switch-cdb (they are all CENTER_CDB), each
#                problem repeated with REPS (default 5) optimizer seeds, into own_cdb/.
#                All models get the held-out problems at every dimension of TEST_DIMS
#                (default hpc/train.slurm's 2 3 5 10 20 40) with the mixtures of
#                --mixture-fraction TEST_MIX (default 0.9, training's), so the models
#                trained on BBOB alone or on fewer dimensions are scored on the same
#                problems as the others, their unseen dimensions included.
#   cdb          models trained at different cdbs switch at different points, so their
#                own-cdb scores mix the model with how much there is to gain there. They
#                are also evaluated at each of EVAL_CDBS (default: CENTER_CDB), into
#                evalcdb<c>/, where they share the episodes.
#
# Folders (results/sweeps/MADDE_CMAES_ablations/):
#   own_cdb/            every model at its training cdb: csv/, runs/<run>/, report.md
#   evalcdb<c>/         the cdb ablation's models at --switch-cdb c: csv/, report.md,
#                       versus_reference.csv (each against the centre cell)
#   rank/, bbob/, cov_only/, dims/   `report`: compare_variants over that ablation's runs
#   ablations.md        `report`: gain over the prior of every run, per ablation, with
#                       tests against the centre cell; for dims also by dimension
# Models already evaluated with the same options are skipped, so rerun it as models
# finish. Run `report` after the eval jobs end.
set -euo pipefail
cd "$(dirname "$0")/../.."

CENTER_CDB="${CENTER_CDB:-8}"
CENTER_RANK="${CENTER_RANK:-4}"
EVAL_CDBS="${EVAL_CDBS:-${CENTER_CDB}}"
TEST_MIX="${TEST_MIX:-0.9}"
TEST_DIMS="${TEST_DIMS:-2 3 5 10 20 40}"
# Must match training (hpc/train.slurm's --fe-multiplier).
FE_MULTIPLIER="${FE_MULTIPLIER:-1000}"
REPS="${REPS:-5}"
SWEEP=MADDE_CMAES_ablations
MODELS="models/sweeps/${SWEEP}"
OUT="results/sweeps/${SWEEP}"
PY="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
CENTER="MADDE_CMAES_grpo_cdb${CENTER_CDB}_rank${CENTER_RANK}"

shopt -s nullglob
# The finished models, by ablation.
all=() cdb_models=() rank_models=() bbob_models=() cov_only_models=() dims_models=()
for m in "${MODELS}"/*.pt; do
  run="$(basename "${m}" .pt)"
  [[ "${run}" =~ ^MADDE_CMAES_grpo_cdb([0-9.]+)_rank([0-9]+)(_bbob|_covonly|_dims[0-9]+)?_s[0-9]+$ ]] ||
    continue
  c="${BASH_REMATCH[1]}" r="${BASH_REMATCH[2]}" kind="${BASH_REMATCH[3]}"
  all+=("${m}")
  case "${kind}" in
    _bbob)    bbob_models+=("${m}"); continue ;;
    _covonly) cov_only_models+=("${m}"); continue ;;
    _dims*)   dims_models+=("${m}"); continue ;;
  esac
  [[ "${r}" == "${CENTER_RANK}" ]] && cdb_models+=("${m}")
  [[ "${c}" == "${CENTER_CDB}" ]] && rank_models+=("${m}")
  [[ "${c}" == "${CENTER_CDB}" && "${r}" == "${CENTER_RANK}" ]] &&
    bbob_models+=("${m}") && cov_only_models+=("${m}") && dims_models+=("${m}")
  [[ "${c}" == "${CENTER_CDB}" && "${r}" == 0 ]] && cov_only_models+=("${m}")
done
if [[ ${#all[@]} -eq 0 ]]; then
  echo "error: no ablation models in ${MODELS}/ yet" >&2; exit 1
fi

# compare <out dir> <note> <model>...: compare_variants on their own-cdb CSVs.
compare() {
  local dir="$1" note="$2" m csv csvs=() missing=() missing_args=()
  shift 2
  for m in "$@"; do
    csv="${OUT}/own_cdb/csv/$(basename "${m}" .pt).csv"
    if [[ -f "${csv}" ]]; then csvs+=("${csv}"); else missing+=("$(basename "${m}" .pt)"); fi
  done
  if [[ ${#csvs[@]} -eq 0 ]]; then echo "== ${note}: no CSVs yet, skipped"; return; fi
  echo "== ${note}: ${#csvs[@]} CSV(s) -> ${dir}/report.md"
  [[ ${#missing[@]} -gt 0 ]] && missing_args=(--missing "${missing[@]}")
  rm -f "${dir}/versus_reference.csv"   # not rewritten when the reference is missing
  "${PY}" -m algorithm_translation.analysis.compare_variants "${csvs[@]}" --out-dir "${dir}" \
    --note "MADDE->CMAES ablation, ${note}" --reference "${CENTER}" \
    ${missing_args[@]+"${missing_args[@]}"} > /dev/null
}

if [[ "${1:-}" == report ]]; then
  [[ ${#rank_models[@]} -gt 0 ]] &&
    compare "${OUT}/rank" "--cov-rank at --switch-cdb ${CENTER_CDB}" "${rank_models[@]}"
  [[ ${#bbob_models[@]} -gt 0 ]] &&
    compare "${OUT}/bbob" "--mixture-fraction 0 vs 0.9, at the centre cell" "${bbob_models[@]}"
  # Only a --cov-only run makes this ablation; the centre and rank 0 are its references.
  [[ "${cov_only_models[*]-}" == *_covonly* ]] &&
    compare "${OUT}/cov_only" \
      "what is corrected: only the covariance, everything, everything but the covariance" \
      "${cov_only_models[@]}"
  # Only a run trained on fewer dimensions makes this ablation; the centre is its reference.
  dims_csvs=()
  if [[ "${dims_models[*]-}" == *_dims* ]]; then
    compare "${OUT}/dims" "fewer training dimensions, all scored at D = ${TEST_DIMS}" \
      "${dims_models[@]}"
    for m in "${dims_models[@]}"; do
      csv="${OUT}/own_cdb/csv/$(basename "${m}" .pt).csv"
      [[ -f "${csv}" ]] && dims_csvs+=("${csv}")
    done
  fi
  dirs=("${OUT}/rank" "${OUT}/bbob" "${OUT}/cov_only"
        "${OUT}/dims")
  for c in ${EVAL_CDBS}; do dirs+=("${OUT}/evalcdb${c}"); done
  CENTER="${CENTER}" DIMS_CSVS="${dims_csvs[*]-}" \
    "${PY}" - "${OUT}/ablations.md" "${dirs[@]}" <<'EOF'
import os, re, sys
from pathlib import Path
import pandas as pd

from algorithm_translation.analysis.compare_variants import load

out, dirs = Path(sys.argv[1]), [Path(d) for d in sys.argv[2:]]
center = os.environ["CENTER"]
lines = [
    "# MADDE->CMAES ablations\n",
    f"One factor at a time around the centre cell `{center}`; everything else as in "
    "hpc/train.slurm. Gain: mean AOCC of the translated hand-off minus the prior "
    "(positive = learning helps), over held-out problems; `fold_sd` is the spread "
    "between the cross-validation folds. Marks (5 % level, Holm-corrected, tests over "
    "BBOB functions): `*` gain over the prior significant; `▲`/`▼` significantly "
    "better/worse than the centre cell (paired Wilcoxon; BBOB rows only).\n",
]
for d in dirs:
    if not (d / "summary.csv").exists():
        lines.append(f"\n## {d.name}\n\nnot evaluated yet\n")
        continue
    s = pd.read_csv(d / "summary.csv")
    vr = d / "versus_reference.csv"
    if vr.exists():
        s = s.merge(pd.read_csv(vr)[["variant", "diff_vs_ref", "p_vs_ref_holm"]],
                    on="variant", how="left")
        s.loc[s["set"] != "BBOB", ["diff_vs_ref", "p_vs_ref_holm"]] = float("nan")
    else:
        s = s.assign(diff_vs_ref=float("nan"), p_vs_ref_holm=float("nan"))

    def mark(r):
        m = "*" if r.p_fn_holm < 0.05 else ""
        if r.variant == center:
            return m + " (centre)"
        if r.p_vs_ref_holm < 0.05:
            m += " ▲" if r.diff_vs_ref > 0 else " ▼"
        return m

    title = {"rank": "--cov-rank", "bbob": "BBOB alone vs MA-BBOB mixtures (0.9)",
             "dims": "Training dimensions: dims<D> = up to D, the centre = up to 40",
             "cov_only": "What is corrected: covonly = only the covariance, rank0 = all but "
                         "the covariance, the centre = everything"}.get(
        d.name, d.name.replace("evalcdb", "--switch-cdb, evaluated at cdb "))
    lines += [f"\n## {title}\n", "| run | set | gain vs prior | fold_sd | vs centre | |",
              "|---|---|---|---|---|---|"]
    for _, r in s.sort_values(["set", "variant"]).iterrows():
        fsd = "" if pd.isna(r.get("fold_sd")) else f"{r.fold_sd:.4f}"
        dv = "" if pd.isna(r.diff_vs_ref) else f"{r.diff_vs_ref:+.4f}"
        run = r.variant.removeprefix("MADDE_CMAES_grpo_")
        lines.append(f"| {run} | {r.set} | {r.gain_vs_prior:+.4f} | {fsd} | {dv} | {mark(r)} |")
    lines.append(f"\nFull tables: `{d.name}/report.md`.")
    if d.name == "dims" and os.environ["DIMS_CSVS"]:
        df = load(os.environ["DIMS_CSVS"].split())
        # Average a problem over seeds first, so every problem counts once.
        t = df.groupby(["variant", "set", "dim", "problem_id"])["vs_prior"].mean()
        t = t.groupby(["variant", "set", "dim"]).mean().unstack("dim")

        def trained_up_to(variant):
            m = re.search(r"_dims(\d+)", variant)
            return int(m[1]) if m else max(t.columns)

        lines += ["\nGain over the prior by dimension (`†`: the model never trained on it):\n",
                  "| run | set | " + " | ".join(f"D={c}" for c in t.columns) + " |",
                  "|---|---|" + "---|" * len(t.columns)]
        for (variant, problem_set), row in t.iterrows():
            top = trained_up_to(variant)
            cells = ["" if pd.isna(v) else f"{v:+.4f}{'†' if c > top else ''}"
                     for c, v in row.items()]
            run = variant.removeprefix("MADDE_CMAES_grpo_")
            lines.append(f"| {run} | {problem_set} | " + " | ".join(cells) + " |")
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"== ablation tables -> {out}")
EOF
  exit 0
fi

sbatch_args=() eval_args=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == -- ]]; then shift; eval_args=("$@"); break; fi
  sbatch_args+=("$1"); shift
done
# shellcheck disable=SC2086  # TEST_DIMS is a list of numbers
common=(--fe-multiplier "${FE_MULTIPLIER}" --reps "${REPS}" --test-mixture-fraction "${TEST_MIX}"
        --test-dims ${TEST_DIMS}
        ${eval_args[@]+"${eval_args[@]}"})
echo "== every model at its own cdb -> ${OUT}/own_cdb/"
SWEEP="${SWEEP}" OUT="${OUT}/own_cdb" \
  hpc/post_training.sh ${sbatch_args[@]+"${sbatch_args[@]}"} "${all[@]}" -- "${common[@]}"
if [[ ${#cdb_models[@]} -gt 0 ]]; then
  for c in ${EVAL_CDBS}; do
    echo "== the cdb ablation at --switch-cdb ${c} -> ${OUT}/evalcdb${c}/"
    SWEEP="${SWEEP}" OUT="${OUT}/evalcdb${c}" REPORT_REFERENCE="${CENTER}" \
      hpc/post_training.sh ${sbatch_args[@]+"${sbatch_args[@]}"} "${cdb_models[@]}" -- \
      --switch-cdb "${c}" "${common[@]}"
  done
fi
echo "when the jobs end: hpc/sweeps/MADDE_CMAES_ablations_eval.sh report  (-> ${OUT}/ablations.md)"
