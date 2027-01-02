"""uv run analyze: metric logging, loaders, summaries and the CLI end to end."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from algorithm_translation.analysis.data import (
    episode_summary,
    ert_summary,
    ert_table,
    load_episodes,
    load_run,
    run_summary,
    split_records,
)
from algorithm_translation.cli import analyze
from algorithm_translation.tracking import MetricsLogger


def _train_rec(u, ret):
    return {"update": u, "mean_return": ret, "group_reward_std": 0.1, "approx_kl": 0.01}


def _eval_rec(u, rel, split="eval"):
    return {
        "update": u,
        f"{split}/A_to_B/reward/relative": rel,
        f"{split}/A_to_B/win_rate/aocc_vs_prior": 0.5 + rel,
        f"{split}/A_to_B/by_fn/f02/reward/relative": rel,
        "eval/seconds": 3.0,
    }


def test_logger_writes_jsonl_without_wandb(tmp_path):
    path = tmp_path / "run.metrics.jsonl"
    log = MetricsLogger(str(path), config={"lr": 1e-4}, x_axis="update")
    log.log({"mean_return": np.float32(0.5), "approx_kl": float("nan")}, step=0)
    log.finish()
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert lines[0] == {"_config": {"lr": 1e-4}}
    assert lines[1] == {"mean_return": 0.5, "approx_kl": None, "update": 0}


def test_split_records_shifts_to_updates_completed():
    hist, evals = split_records([_train_rec(0, 0.1), _train_rec(1, 0.2), _eval_rec(1, 0.03)])
    assert hist["update"].tolist() == [1, 2]
    assert set(evals["update"]) == {2}
    assert set(evals["split"]) == {"held-out"}
    assert set(evals["direction"]) == {"A_to_B"}
    assert "seconds" not in set(evals["metric"])  # eval/seconds is not a metric row
    assert "by_fn/f02/reward/relative" in set(evals["metric"])


def test_load_run_prefers_jsonl_and_falls_back_to_checkpoints(tmp_path):
    stem = tmp_path / "m"
    recs = [{"_config": {}}, _train_rec(0, 0.1), _train_rec(1, 0.3), _eval_rec(1, 0.02),
            _eval_rec(1, -0.01, "eval_train")]
    (tmp_path / "m.metrics.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    run = load_run(str(stem) + ".pt")
    assert run.label == "m" and len(run.history) == 2
    assert set(run.evals["split"]) == {"held-out", "held-in"}

    old = tmp_path / "old"
    old.mkdir()
    for upd, rel in ((10, 0.01), (20, 0.04)):
        ev = {k: v for k, v in _eval_rec(upd - 1, rel).items() if k != "update"}
        torch.save({"eval": {"update": upd, **ev}}, old / f"o_upd{upd:05d}.pt")
    run = load_run(str(old / "o.pt"))
    assert run.history.empty
    rs = run_summary([run])
    assert rs.loc[0, "last reward/relative"] == 0.04 and rs.loc[0, "checkpoints"] == 2
    assert not any(c.startswith("best") for c in rs)  # no pick by held-out score

    with pytest.raises(FileNotFoundError):
        load_run(str(tmp_path / "missing.pt"))


def _episodes(path, diffs_by_problem):
    rows = []
    for pid, diffs in diffs_by_problem.items():
        for d in diffs:
            rows.append({"source": "A", "target": "B", "problem_id": pid, "function": pid[5:8],
                         "aocc_translated": 0.5 + d, "aocc_prior": 0.5, "aocc_population": 0.4,
                         "aocc_cold": 0.3, "best_translated": 1.0, "best_prior": 1.0,
                         "best_population": 1.0, "best_cold": 1.0, "optimum": 0.0})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_episode_summary_counts_ties_half_and_clusters_by_problem(tmp_path):
    path = tmp_path / "e.csv"
    _episodes(path, {"bbob_f02_1": [0.1, 0.1], "bbob_f02_2": [0.0, -0.1]})
    s = episode_summary(load_episodes([str(path)]))
    row = s[s["function"] == "all"].iloc[0]
    assert row["episodes"] == 4 and row["problems"] == 2
    assert row["win_rate_vs_prior"] == pytest.approx((2 + 0.5) / 4)
    assert row["tie_rate_vs_prior"] == pytest.approx(0.25)
    per_problem = np.array([0.1, -0.05])
    assert row["ci95"] == pytest.approx(1.96 * per_problem.std(ddof=1) / np.sqrt(2))


def test_bbob_and_mixtures_are_never_pooled(tmp_path):
    path = tmp_path / "e.csv"
    _episodes(path, {"bbob_f02_1": [0.1], "bbob_f03_1": [0.3]})
    df = pd.read_csv(path)
    mix = df.assign(function="mix", problem_id=["mix_1", "mix_2"], aocc_translated=0.4)
    pd.concat([df, mix]).to_csv(path, index=False)
    s = episode_summary(load_episodes([str(path)]))
    assert list(s["function"]) == ["f02", "f03", "all", "all"]
    overall = s[s["function"] == "all"].set_index("set")["reward_relative"]
    assert overall["BBOB"] == pytest.approx(0.2) and overall["MA-BBOB"] == pytest.approx(-0.1)


def test_older_files_use_the_current_hand_off_name(tmp_path):
    """``population`` used to be called ``lossy``."""
    path = tmp_path / "e.csv"
    _episodes(path, {"bbob_f02_1": [0.1]})
    old = pd.read_csv(path).rename(columns=lambda c: c.replace("population", "lossy"))
    old.to_csv(path, index=False)
    assert {"aocc_population", "best_population"} <= set(load_episodes([str(path)]))


def _ert_rows(function, dim, translated, prior):
    """One row per run, with a single target; budget 100 FEs/dim, switch at 10."""
    return [
        {"label": "m", "direction": "A_to_B", "function": function, "dim": dim,
         "max_fe": 100 * dim, "switch_fe": 10 * dim, "fe_translated_1e-03": t * dim,
         "fe_prior_1e-03": p * dim}
        for t, p in zip(translated, prior, strict=True)
    ]


def test_ert_charges_failed_runs_and_averages_speedup_over_cells():
    inf = np.inf
    df = pd.DataFrame(
        _ert_rows("f01", 2, [20, 20], [40, 40])  # 2x faster
        + _ert_rows("f01", 5, [40, inf], [70, 70])  # one failure: ERT 140, 2x slower
        + _ert_rows("f02", 2, [50, 50], [inf, inf])  # only translated
        + _ert_rows("f03", 2, [inf, inf], [5, 5])  # only the prior
        + _ert_rows("f04", 2, [inf, inf], [inf, inf])  # neither
    )
    t = ert_table(df).set_index(["function", "dim"])
    assert t.loc[("f01", 5), "ert_translated"] == 140.0  # (40 + 100) / 1
    assert t.loc[("f01", 5), "success_translated"] == 0.5
    speed = t["speedup_vs_prior"]
    assert speed[("f01", 2)] == 2.0 and speed[("f01", 5)] == 0.5
    assert speed[("f02", 2)] == inf and speed[("f03", 2)] == 0.0 and np.isnan(speed[("f04", 2)])
    s = ert_summary(df).iloc[0]
    assert s["speedup_vs_prior"] == pytest.approx(1.0) and s["cells"] == 2
    assert (s["only_translated"], s["only_prior"]) == (1, 1)
    assert s["ert_translated"] == pytest.approx((20 * 2 + 40 + 50 * 2 + 100 * 5) / 5)


def test_ert_covers_each_optimizer_alone_where_it_was_run():
    rows = _ert_rows("f01", 2, [20], [40])
    df = pd.DataFrame([{**rows[0], "fe_source_only_1e-03": 160.0}, {**rows[0], "label": "old"}])
    t = ert_table(df).set_index("label")
    assert t.loc["m", "ert_source_only"] == 80.0
    # Evaluated without references: the hand-offs still count.
    assert np.isnan(t.loc["old", "ert_source_only"]) and t.loc["old", "ert_translated"] == 20.0


def test_cli_writes_ert_and_accepts_older_csvs_beside_it(tmp_path):
    new, old = tmp_path / "new.csv", tmp_path / "old.csv"
    for path in (new, old):
        _episodes(path, {"bbob_f02_1": [0.1, 0.05]})
    df = pd.read_csv(new).assign(dim=2, max_fe=200, switch_fe=20)
    for k, fe in (("translated", 40.0), ("prior", np.inf), ("population", 80.0), ("cold", 100.0)):
        df[f"fe_{k}_1e-03"] = fe
    df.to_csv(new, index=False)
    out = tmp_path / "out"
    analyze.main(["--eval", str(new), "--eval", str(old), "--out-dir", str(out)])
    assert {"ert.csv", "episodes_ert.png", "episodes_ert_by_function.png"} <= {
        p.name for p in out.iterdir()
    }
    t = pd.read_csv(out / "ert.csv")
    assert t["label"].tolist() == ["new"] and t.loc[0, "ert_translated"] == 20.0
    assert "Expected Running Time" in (out / "summary.md").read_text()


def test_cli_writes_figures_and_summary(tmp_path):
    recs = [{"_config": {}}] + [_train_rec(u, 0.01 * u) for u in range(6)]
    recs += [_eval_rec(u, 0.01 * u) for u in (1, 3, 5)]
    (tmp_path / "m.metrics.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    ev = tmp_path / "e.csv"
    _episodes(ev, {"bbob_f02_1": [0.1, 0.05], "bbob_f15_1": [-0.1, 0.0]})
    out = tmp_path / "out"
    analyze.main([str(tmp_path / "m.pt"), "--eval", str(ev), "--eval", str(ev),
                  "--out-dir", str(out), "--smooth", "2"])
    names = {p.name for p in out.iterdir()}
    assert {"training.png", "eval_curves.png", "by_function_m_held-out.png",
            "episodes_gain.png", "episodes_outcomes.png", "episodes_precision.png",
            "summary.md", "runs.csv", "episodes.csv"} <= names
    labels = set(pd.read_csv(out / "episodes.csv")["label"])
    assert labels == {"e", "e#2"}  # the same file twice is not merged


def test_warp_values_keeps_unevaluated_points_and_order():
    """A switch inside the source's first population leaves values at inf; they
    must not turn the warped values into NaN (which broke the decoded covariance)."""
    import torch

    from algorithm_translation.analysis.latent import warp_values
    from algorithm_translation.state.canonical import CanonicalState

    y = torch.tensor([3.0, float("inf"), 1.0, 2.0, float("inf")])
    state = CanonicalState("UMDA", torch.zeros(5, 2), y, torch.zeros(2), torch.tensor(1.0), {}, {})
    out = warp_values(state, 0)
    assert torch.equal(torch.isinf(out.values), torch.isinf(y))
    assert not torch.isnan(out.values).any()
    assert torch.isfinite(out.best_y)
    assert out.values[2] < out.values[3] < out.values[0]


def test_behaviour_episode_matches_the_evaluation():
    """The behaviour analysis re-runs the evaluation's episodes: every score must be
    the same, also when the source hands over fewer points than the target takes."""
    import torch

    from algorithm_translation.analysis.episode import run_episode
    from algorithm_translation.evaluation.heldout import play_episode
    from algorithm_translation.models import Translator
    from algorithm_translation.suite import IOHSuite

    torch.manual_seed(0)
    translator = Translator("SPSO", "CMAES").eval()
    from algorithm_translation.rl.episode import EpisodeConfig

    options = {"seed": 0, "problem_idx": 0, "source_only": True}
    problem = "bbob_f010_i01_d03", IOHSuite(), EpisodeConfig(200, 6, 12)
    expected = play_episode(translator, *problem, **options).row
    row, _, traj = run_episode(translator, *problem, **options)
    assert row == expected
    assert set(traj["curves"]) >= {"translated", "source_only", "target_only"}
