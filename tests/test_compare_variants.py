"""The gain split of analysis/compare_variants.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[1] / "analysis" / "compare_variants.py"
_SPEC = importlib.util.spec_from_file_location("compare_variants", _PATH)
cv = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cv)


def _csv(path, warm, learned, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(1, 5):
        for i in range(3):
            cold = rng.uniform(0.2, 0.4)
            lossy = cold + 0.1
            prior = lossy + warm
            rows.append(
                {
                    "source": "MADDE",
                    "target": "CMAES",
                    "problem_id": f"f{f}_i{i}_d02",
                    "function": f"f{f}",
                    "dim": 2,
                    "best_after_warmup": 1.0 * i,
                    "aocc_cold": cold,
                    "aocc_lossy": lossy,
                    "aocc_prior": prior,
                    "aocc_translated": prior + learned * f,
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
