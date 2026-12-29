"""The evaluation path: ``play_episode`` compares the hand-offs on a real BBOB problem,
and the metrics and tables built from its rows.
"""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from algorithm_translation.cli import evaluate
from algorithm_translation.evaluation.ert import ERT_TARGETS
from algorithm_translation.evaluation.heldout import (
    HANDOFFS,
    REFERENCES,
    heldout_metrics,
    play_episode,
    translate_with_action,
)
from algorithm_translation.models.norm import NormContext
from algorithm_translation.rl.policy import TranslationPolicy
from algorithm_translation.state.canonical import collate, to_canonical
from algorithm_translation.suite import IOHSuite, build_problem_ids
from algorithm_translation.train_loop import make_checkpoint


def _policy(**kw):
    return TranslationPolicy("PSO", "CMAES", hidden=32, n_layers=1, **kw).eval()


def _play(translator, function, dim, problem_idx=0, **kw):
    pid = build_problem_ids({function}, dims=[dim], instances=[1])[0]
    options = {"fe_multiplier": 300, "n_source": 12, "n_target": 12, "seed": 0, **kw}
    return play_episode(translator, pid, IOHSuite(), problem_idx=problem_idx, **options)


def test_translate_with_action_matches_translate(pso_native):
    translator = _policy().translator
    state = to_canonical("PSO", pso_native)
    out, action = translate_with_action(translator, state)
    batch = collate([state])
    ctx = NormContext.from_shared(batch.positions, batch.values)
    with torch.no_grad():
        ref = translator.translate(batch, ctx).index(0)
    assert out.algo == "CMAES" and out.specific.keys() == ref.specific.keys()
    for k in ref.specific:
        assert torch.allclose(out.specific[k], ref.specific[k]), k
    assert action.shape == (translator.decoder.action_dim(state.d, state.n),)


def _row(problem_id="bbob_f001_i01_d10", translated=0.5, prior=0.5, action=0.0):
    row = {"problem_id": problem_id, "optimum": 0.0}
    for k in (*HANDOFFS, "target_only"):
        row |= {f"best_{k}": 1.0, f"aocc_{k}": 0.2}
    row |= {"aocc_translated": translated, "aocc_prior": prior}
    return row | {"action_rms": action / 3, "action_max_abs": action}


def test_heldout_metrics_flags_zero_action():
    m = heldout_metrics([_row(), _row()])
    assert m["action/nonzero_frac"] == 0.0 and m["action/rms"] == 0.0
    m = heldout_metrics([_row(), _row(action=0.9)])
    assert m["action/nonzero_frac"] == 0.5
    assert math.isclose(m["action/rms"], 0.15) and m["action/max_abs"] == 0.9


def test_zero_action_scores_exactly_the_training_baseline():
    """With a zero action the translated hand-off is the prior, so the eval's
    ``reward/relative`` (the training reward under --reward-mode relative) is
    exactly 0 and every AOCC comparison against the prior is a tie."""
    translator = _policy().translator
    translator.decoder.zero_action()
    rows = []
    for idx, f in enumerate((1, 10)):
        row = _play(translator, f, 3, problem_idx=idx).row
        for k in HANDOFFS:
            assert math.isfinite(row[f"best_{k}"]) and 0.0 <= row[f"aocc_{k}"] <= 1.0
        assert math.isclose(row["aocc_translated"], row["aocc_prior"], abs_tol=1e-9)
        for t in ERT_TARGETS:
            assert row[f"fe_translated_{t:.0e}"] == row[f"fe_prior_{t:.0e}"]
            for k in HANDOFFS:
                # Reached within the budget exactly when the final precision says so.
                fe = row[f"fe_{k}_{t:.0e}"]
                best = min(row[f"best_{k}"], row["best_after_warmup"])
                assert math.isfinite(fe) == (best - row["optimum"] <= t)
                if row["best_after_warmup"] - row["optimum"] > t:
                    assert fe > row["switch_fe"]
        rows.append(row)
    m = heldout_metrics(rows)
    assert abs(m["reward/relative"]) < 1e-9
    assert m["win_rate/aocc_vs_prior"] == 0.5 and m["tie_rate/aocc_vs_prior"] == 1.0
    assert {k for k in m if k.startswith("by_fn/")} == {
        "by_fn/f01/reward/relative",
        "by_fn/f01/win_rate/aocc_vs_prior",
        "by_fn/f10/reward/relative",
        "by_fn/f10/win_rate/aocc_vs_prior",
    }


def _constant_action(translator, mean=0.0, factor=0.0, scale=0.0):
    """Make the decoder emit the same numbers in each block, for every state."""
    decoder = translator.decoder
    decoder.zero_action()
    with torch.no_grad():
        decoder.pd_head.bias.fill_(mean)
        decoder.scalar_head.bias[0] = scale
        if decoder.cov_rank:
            decoder.factor_head.bias.fill_(factor)


def test_correction_size_is_logged_apart_from_the_action():
    D, R = 3, 2
    translator = _policy(cov_rank=R).translator
    _constant_action(translator, mean=1.0, factor=0.5)
    row = _play(translator, 1, D).row
    assert row["factor_rms"] == pytest.approx(0.5)
    n = (3 + R) * D + 2
    assert row["action_rms"] == pytest.approx(math.sqrt((3 * D + R * D * 0.25) / n))
    assert row["cov_change"] > 0
    assert heldout_metrics([row])["action/factor_rms"] == pytest.approx(0.5)

    # The mean and the paths do not touch the covariance.
    _constant_action(translator, mean=1.0)
    row = _play(translator, 1, D).row
    assert row["factor_rms"] == 0.0 and row["cov_change"] == pytest.approx(0.0, abs=1e-6)


def test_correction_size_without_a_factor():
    """At rank 0 the scale still changes the covariance: g = 0.5 * 2 * scale."""
    translator = _policy(cov_rank=0).translator
    _constant_action(translator, scale=-0.7)
    row = _play(translator, 1, 3).row
    assert row["factor_rms"] == 0.0
    assert row["cov_change"] == pytest.approx(1 - math.exp(-0.7), rel=1e-3)


def test_correction_columns_only_where_the_target_has_them():
    def columns(target):
        translator = TranslationPolicy("PSO", target, hidden=16, n_layers=1).eval().translator
        row = _play(translator, 1, 3).row
        assert "action/rms" in heldout_metrics([row])
        return {k for k in ("factor_rms", "cov_change") if k in row}

    assert columns("AMALGAM") == {"factor_rms", "cov_change"}
    assert columns("BOBYQA") == {"factor_rms"}  # a Hessian, no search covariance
    assert columns("UMDA") == set()


def test_aocc_win_rate_counts_ties_half_and_groups_by_function():
    rows = [
        _row("bbob_f001_i01_d10", 0.6, 0.5),  # win
        _row("bbob_f001_i02_d10", 0.4, 0.5),  # loss
        _row("bbob_f002_i01_d10", 0.5, 0.5),  # tie
        _row("mabbob_f04-10_s00000_d10", 0.9, 0.5),  # win
    ]
    m = heldout_metrics(rows)
    assert m["win_rate/aocc_vs_prior"] == (1 + 0 + 0.5 + 1) / 4
    assert m["tie_rate/aocc_vs_prior"] == 0.25
    assert math.isclose(m["reward/relative"], (0.1 - 0.1 + 0 + 0.4) / 4)
    assert m["by_fn/f01/win_rate/aocc_vs_prior"] == 0.5
    assert m["by_fn/f02/win_rate/aocc_vs_prior"] == 0.5
    assert math.isclose(m["by_fn/mix/reward/relative"], 0.4)
    # Final values tie exactly: the old strict win rate scores that as a loss.
    assert m["win_rate/translated_vs_prior"] == 0.0 and m["tie_rate/final_vs_prior"] == 1.0


def test_eval_analyze_runs_every_analysis_on_the_same_episodes(tmp_path):
    pytest.importorskip("plotly")
    model = tmp_path / "m.pt"
    split = {"scenario": "lopo", "train_ids": [], "test_ids": ["bbob_f001_i01_d02"] * 2}
    torch.save(make_checkpoint(_policy(), split), model)
    out = tmp_path / "out"
    evaluate.main([
        "PSO", "CMAES", "--model", str(model), "-d", "2",
        "--fe-multiplier", "100", "--n-individuals", "12", "--max-problems", "2",
        "--analyze", str(out),
    ])  # fmt: skip
    for name in ("eval.csv", "episodes.csv", "episodes_gain.png", "summary.md"):
        assert (out / name).exists()
    for name in ("dynamics.html", "geometry.html", "latent.html", "summary.md"):
        assert (out / "behaviour" / name).exists()
    ev, beh = pd.read_csv(out / "eval.csv"), pd.read_csv(out / "behaviour" / "rows.csv")
    assert list(ev.problem_id) == list(beh.problem_id)
    assert (out / "ert.csv").exists()
    for col in ("aocc_translated", "aocc_prior", "switch_fe", "fe_translated_1e+01"):
        assert ev[col].tolist() == pytest.approx(beh[col].tolist())


def test_eval_refuses_a_model_of_another_pair(tmp_path):
    model = tmp_path / "m.pt"
    torch.save(make_checkpoint(_policy(), {}), model)
    with pytest.raises(SystemExit):
        evaluate.main(["CMAES", "PSO", "--model", str(model)])


def test_references_are_the_optimizers_alone():
    """source_only is the warmup run continued: at the switch it stands where the
    hand-offs start. target_only is the training env's coldtarget run."""
    translator = _policy().translator
    plain = _play(translator, 10, 3)
    assert "aocc_source_only" not in plain.row and "aocc_target_only" in plain.row
    ep = _play(translator, 10, 3, source_only=True)
    assert {k: ep.row[k] for k in plain.row} == plain.row
    sw = ep.start.switch
    values = {k: ep.results[k]["y_history"] for k in REFERENCES}
    for k in REFERENCES:
        assert len(values[k]) == sw.max_fe
        assert 0.0 <= ep.row[f"aocc_{k}"] <= 1.0
        # FE-to-target counts from FE 0: the same first hit as in y_history.
        for t in ERT_TARGETS:
            hit = np.flatnonzero(values[k] - sw.optimum <= t)
            assert ep.row[f"fe_{k}_{t:.0e}"] == (hit[0] + 1 if hit.size else math.inf)
    assert values["source_only"][: sw.n_fe].min() == sw.best_y
    m = heldout_metrics([ep.row])
    assert "win_rate/aocc_vs_source_only" in m
    gain = ep.row["aocc_translated"] - ep.row["aocc_target_only"]
    assert math.isclose(m["reward/coldtarget"], gain)
