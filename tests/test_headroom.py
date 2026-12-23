"""The headroom probe's statistics: the best candidate is chosen on seed set A
and scored on B, so pure seed noise shows no headroom."""

import numpy as np

from algorithm_translation.cli.headroom import main, summarize


def test_real_headroom_and_ranking_are_detected():
    # Candidate 3 is truly better by 0.1; both seed sets agree on the order.
    true = np.array([0.0, 0.01, -0.02, 0.1, 0.03])
    rows = [{"problem_id": "bbob_f010_i01_d10", "r_a": true + 0.001, "r_b": true - 0.001}]
    s = summarize(rows)
    assert np.isclose(s["headroom_rescored"], 0.1)
    assert s["rank_corr"] > 0.99


def test_pure_noise_shows_optimistic_but_not_rescored_headroom():
    rng = np.random.default_rng(0)
    rows = [
        {"problem_id": "bbob_f010_i01_d10", "r_a": rng.normal(0, 0.05, 17),
         "r_b": rng.normal(0, 0.05, 17)}
        for _ in range(400)
    ]
    s = summarize(rows)
    assert s["headroom_optimistic"] > 0.05  # winner's curse
    assert abs(s["headroom_rescored"]) < 3 * s["headroom_rescored_se"] + 1e-3
    assert abs(s["rank_corr"]) < 0.05


def test_probe_runs_end_to_end(capsys):
    argv = ["MADDE", "CMAES", "--dims", "2", "--fe-multiplier", "100", "--states", "2"]
    main([*argv, "--k", "3", "--seeds", "1", "--workers", "1"])
    assert "headroom_rescored" in capsys.readouterr().out
