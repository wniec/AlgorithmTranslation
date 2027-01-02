"""The gain split of analysis/compare_variants.py."""

import numpy as np
import pandas as pd
import pytest

from algorithm_translation.analysis import compare_variants as cv


def _csv(path, warm, learned, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(1, 5):
        for i in range(3):
            cold = rng.uniform(0.2, 0.4)
            population = cold + 0.1
            prior = population + warm
            rows.append(
                {
                    "source": "MADDE",
                    "target": "CMAES",
                    "problem_id": f"f{f}_i{i}_d02",
                    "function": f"f{f}",
                    "dim": 2,
                    "best_after_warmup": 1.0 * i,
                    "aocc_cold": cold,
                    "aocc_population": population,
                    "aocc_prior": prior,
                    "aocc_translated": prior + learned * f,
                    "aocc_source_only": prior + learned * f,
                    "aocc_target_only": prior + learned * f,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def test_steps_recover_known_gains_and_add_up(tmp_path):
    df = cv.load(
        [_csv(tmp_path / "a_s1.csv", 0.03, 0.004), _csv(tmp_path / "a_s2.csv", 0.03, 0.004, 1)]
    )
    row = cv.gain_sources(df).iloc[0]
    assert row["points"] == pytest.approx(0.1)
    assert row["warm_start"] == pytest.approx(0.03)
    assert row["learning"] == pytest.approx(0.01)  # 0.004 * mean(1..4)
    assert row["learning_share"] == pytest.approx(25.0)
    assert row["warm_start_lo"] == pytest.approx(0.03) == row["warm_start_hi"]
    assert 0.004 <= row["learning_lo"] < row["learning"] < row["learning_hi"] <= 0.016
    total = (df["aocc_translated"] - df["aocc_cold"]).mean()
    assert row[list(cv.STEPS)].sum() == pytest.approx(total)


def test_share_is_blank_when_a_step_loses(tmp_path):
    df = cv.load([_csv(tmp_path / "a.csv", -0.02, 0.01)])
    assert np.isnan(cv.gain_sources(df).iloc[0]["learning_share"])


def test_cli_writes_the_split(tmp_path, monkeypatch):
    csv = _csv(tmp_path / "a.csv", 0.03, 0.01)
    monkeypatch.setattr("sys.argv", ["x", csv, "--out-dir", str(tmp_path / "out")])
    cv.main()
    assert "Where the gain comes from" in (tmp_path / "out" / "report.md").read_text()
    assert len(pd.read_csv(tmp_path / "out" / "gain_sources.csv")) == 1


def test_versus_alone(tmp_path):
    path = _csv(tmp_path / "a.csv", 0.0, 0.0)
    df = pd.read_csv(path)
    df["aocc_target_only"] = df["aocc_translated"] - 0.02
    df["aocc_source_only"] = df["aocc_translated"] + np.where(df["function"] == "f1", 0.1, -0.1)
    df.to_csv(path, index=False)
    new = cv.versus_alone(cv.load([path])).iloc[0]
    assert new["vs_source_only"] == pytest.approx(0.05)
    assert new["win_source_only"] == new["beats_both"] == 0.75


def _fold_csv(path, functions, learned, seed=0):
    """Rows for one cross-validation fold: only ``functions`` are held out."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in functions:
        for i in range(2):
            prior = rng.uniform(0.3, 0.5)
            rows.append(
                {
                    "source": "MADDE",
                    "target": "CMAES",
                    "problem_id": f"f{f}_i{i}_d02",
                    "function": f"f{f:02d}",
                    "dim": 2,
                    "best_after_warmup": f + 0.1 * i,
                    "aocc_cold": prior - 0.2,
                    "aocc_population": prior - 0.1,
                    "aocc_prior": prior,
                    "aocc_translated": prior + learned(f),
                    "aocc_source_only": prior,
                    "aocc_target_only": prior,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _cv_runs(tmp_path, variant, learned):
    folds = [range(1, 9), range(9, 17), range(17, 25)]
    return [
        _fold_csv(tmp_path / f"{variant}_s{k + 1}.csv", fold, learned, seed=k)
        for k, fold in enumerate(folds)
    ]


def test_cv_folds_are_not_flagged_and_tests_use_functions(tmp_path):
    good = _cv_runs(tmp_path, "good", lambda f: 0.01 + 0.001 * (f % 3))
    ref = _cv_runs(tmp_path, "ref", lambda f: 0.002 * ((f % 2) - 0.5))
    df = cv.load(good + ref)
    assert cv.mismatched_pairs(df) == []  # folds differ, but each fold agrees
    s = cv.summarize(df).set_index("variant")
    assert s.loc["good", "functions_improved"] == "24/24"
    assert s.loc["good", "p_fn_holm"] < 1e-3  # 24 positive functions
    assert s.loc["ref", "p_fn_holm"] > 0.5  # half up, half down
    v = cv.versus_reference(df, "ref").set_index("variant")
    assert v.loc["good", "functions"] == 24 and v.loc["good", "diff_vs_ref"] > 0
    assert v.loc["good", "p_vs_ref_holm"] < 1e-3


def test_mismatch_within_a_seed_is_flagged(tmp_path):
    a = _fold_csv(tmp_path / "a_s1.csv", range(1, 9), lambda f: 0.01)
    b = _fold_csv(tmp_path / "b_s1.csv", range(9, 17), lambda f: 0.01)
    assert cv.mismatched_pairs(cv.load([a, b])) == ["MADDE->CMAES"]


def test_mixtures_are_reported_apart(tmp_path, monkeypatch):
    path = _csv(tmp_path / "a_s1.csv", 0.03, 0.01)
    bbob = pd.read_csv(path)
    mix = bbob.assign(function="mix", problem_id="m" + bbob["problem_id"])
    mix["aocc_translated"] = mix["aocc_prior"] - 0.1
    pd.concat([bbob, mix]).to_csv(path, index=False)
    s = cv.summarize(cv.load([path])).set_index("set")
    assert s.loc["BBOB", "gain_vs_prior"] == pytest.approx(0.025)
    assert s.loc["BBOB", "functions_improved"] == "4/4"
    assert s.loc["MA-BBOB", "gain_vs_prior"] == pytest.approx(-0.1)
    # Mixtures are not independent functions: no test over functions.
    assert np.isnan(s.loc["MA-BBOB", "p_fn_holm"]) and s.loc["BBOB", "p_fn_holm"] < 1
    monkeypatch.setattr("sys.argv", ["x", path, "--out-dir", str(tmp_path / "out")])
    cv.main()
    assert "MA-BBOB" in (tmp_path / "out" / "report.md").read_text()


def test_holm_ignores_missing_tests():
    np.testing.assert_allclose(cv.holm(np.array([0.01, np.nan, 0.04])), [0.02, np.nan, 0.04])


def test_cli_reference_section(tmp_path, monkeypatch):
    runs = _cv_runs(tmp_path, "good", lambda f: 0.01) + _cv_runs(tmp_path, "ref", lambda f: 0.0)
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["x", *runs, "--out-dir", str(out), "--reference", "ref"])
    cv.main()
    assert "Versus the reference `ref`" in (out / "report.md").read_text()
    assert (out / "versus_reference.csv").exists()


def test_seeds_of_a_fold_are_pooled_apart_from_the_folds(tmp_path):
    """Two seeds on each of three folds, numbered as hpc/cv_array.sh does."""
    folds = [range(1, 9), range(9, 17), range(17, 25)]
    paths = [
        _fold_csv(
            tmp_path / f"a_s{s}.csv",
            folds[(s - 1) % 3],
            # folds differ by 0.1, the seeds of a fold by 0.02
            lambda f, s=s: 0.1 * ((s - 1) % 3) + (0.02 if s > 3 else 0.0),
            seed=(s - 1) % 3,
        )
        for s in range(1, 7)
    ]
    row = cv.summarize(cv.load(paths)).iloc[0]
    assert (row["seeds"], row["folds"], row["problems"]) == (6, 3, 48)
    assert row["gain_vs_prior"] == pytest.approx(0.11)
    assert row["seed_sd"] == pytest.approx(0.02 / np.sqrt(2))
    assert row["fold_sd"] == pytest.approx(0.1)
    # One seed per fold: no estimate of the training randomness.
    one = cv.summarize(cv.load(paths[:3])).iloc[0]
    assert np.isnan(one["seed_sd"]) and one["fold_sd"] == pytest.approx(0.1)
    # Seeds on one fixed split: no folds to compare.
    fixed = cv.summarize(cv.load([paths[0], paths[3]])).iloc[0]
    assert fixed["folds"] == 1 and np.isnan(fixed["fold_sd"]) and fixed["seed_sd"] > 0


def test_learning_by_dim_lays_out_the_pairs_it_is_given(tmp_path):
    """The figure's columns, dimensions and sources come from the CSVs."""
    from algorithm_translation.analysis import plot_learning_by_dim as lbd

    rows = []
    for source, target in (("MADDE", "CMAES"), ("UMDA", "CMAES"), ("SPSO", "AMALGAM")):
        for dim in (2, 7):
            for f in range(1, 5):
                prior = 0.3 + 0.01 * f
                rows.append({
                    "source": source, "target": target, "problem_id": f"f{f}_d{dim:02d}",
                    "function": f"f{f}", "dim": dim, "best_after_warmup": 1.0,
                    "aocc_cold": 0.2, "aocc_population": 0.25, "aocc_prior": prior,
                    "aocc_translated": prior + 0.01 * dim, "aocc_source_only": prior,
                    "aocc_target_only": prior,
                })  # fmt: skip
    csv = tmp_path / "run.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)

    table = lbd.by_dim([str(csv)])
    assert lbd.groups(set(table.pair)) == {
        "CMA-ES target": ["MADDE->CMAES", "UMDA->CMAES"],
        "Other targets": ["SPSO->AMALGAM"],
    }
    fig = lbd.plot(table, ["learning"], 400, 300)
    assert list(fig.layout.xaxis.tickvals) == [2, 7]
    gains = {t.name: list(t.y) for t in fig.data}
    assert gains["MadDE → CMA-ES"] == pytest.approx([0.02, 0.07])


def _with_mixtures(path, learned_on_mixtures):
    """``_csv``'s episodes plus as many mixtures, on which learning gains that much."""
    bbob = pd.read_csv(path)
    mix = bbob.assign(function="mix", problem_id="m" + bbob["problem_id"])
    mix["aocc_translated"] = mix["aocc_prior"] + learned_on_mixtures
    pd.concat([bbob, mix]).to_csv(path, index=False)
    return path


def test_ablation_compares_the_variants_on_each_problem_set(tmp_path):
    """BBOB-trained vs mixture-trained: one can win on BBOB and lose on the mixtures."""
    ref = _with_mixtures(_csv(tmp_path / "center_s1.csv", 0.03, 0.0), 0.05)
    bbob = _with_mixtures(_csv(tmp_path / "bbob_s1.csv", 0.03, 0.01), 0.02)
    v = cv.versus_reference(cv.load([ref, bbob]), "center").set_index("set")
    assert v.loc["BBOB", "diff_vs_ref"] == pytest.approx(0.025)
    assert v.loc["BBOB", "functions_better"] == "4/4"
    assert v.loc["MA-BBOB", "diff_vs_ref"] == pytest.approx(-0.03)
    assert v.loc["MA-BBOB", "problems_better"] == "0/12"
    p = v["p_vs_ref_holm"]
    assert np.isfinite(p["BBOB"]) and np.isnan(p["MA-BBOB"])


def test_outcome_counts_take_each_problem_once():
    from algorithm_translation.analysis.data import outcome_counts

    # (problem, translated - prior) per episode: p1 wins on average, p2 ties, p3 loses.
    runs = [("p1", 0.3), ("p1", -0.1), ("p2", 0.0), ("p2", 0.0), ("p3", -0.1), ("p3", -0.2)]
    df = pd.DataFrame(
        {"set": "BBOB", "problem_id": p, "aocc_prior": 0.5, "aocc_translated": 0.5 + d}
        for p, d in runs
    )
    row = outcome_counts(df, ["set"]).iloc[0]
    assert (row["wins"], row["ties"], row["losses"]) == (1, 1, 1)
    assert (row["episode_wins"], row["episode_ties"], row["episode_losses"]) == (1, 2, 3)
