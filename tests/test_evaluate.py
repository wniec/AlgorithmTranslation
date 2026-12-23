"""The evaluation path: an RL-shaped checkpoint round-trips through
``load_translator``, and ``evaluate_problem`` produces the headline
translated/lossy/cold comparison on a real BBOB problem.
"""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from algorithm_translation.cli import evaluate
from algorithm_translation.evaluation.anytime import HANDOFF_ERT_TARGETS
from algorithm_translation.evaluation.heldout import (
    evaluate_problem,
    heldout_metrics,
    translate_with_action,
)
from algorithm_translation.models.norm import NormContext
from algorithm_translation.rl.policy import ActorCritic
from algorithm_translation.state.canonical import collate, to_canonical
from algorithm_translation.suite import IOHSuite, build_problem_ids
from algorithm_translation.train_loop import load_translator, translator_meta


def _pair():
    # The actor's TranslatorPair is exactly what train_ppo.py checkpoints.
    return ActorCritic("PSO", "CMAES", hidden=32, n_layers=1).translator


def test_rl_checkpoint_roundtrips_through_load_translator(tmp_path, pso_native):
    pair = _pair()
    # Mirror the checkpoint train_ppo.py writes: translator weights + arch meta.
    ckpt = {"state_dict": pair.state_dict(), **translator_meta(pair)}
    path = tmp_path / "PSO_CMAES_ppo.pt"
    torch.save(ckpt, path)

    loaded = load_translator(str(path))
    assert (loaded.algo_a, loaded.algo_b) == ("PSO", "CMAES")

    # Weights survive the round trip bit-for-bit (the meta rebuilt the arch).
    ref, got = pair.state_dict(), loaded.state_dict()
    assert ref.keys() == got.keys()
    for k in ref:
        assert torch.equal(ref[k].cpu(), got[k].cpu()), k

    # The reloaded translator produces a usable target state.
    out, _ = translate_with_action(loaded, to_canonical("PSO", pso_native), "CMAES")
    assert out.algo == "CMAES"
    assert torch.isfinite(out.positions).all()


def test_evaluate_problem_reports_three_handoffs():
    pair = _pair()
    pid = build_problem_ids({1}, dims=[2], instances=[1])[0]
    row = evaluate_problem(
        pair,
        "PSO",
        "CMAES",
        pid,
        IOHSuite(),
        fe_multiplier=500,
        n_individuals=12,
        seed=0,
        problem_idx=0,
    )
    assert row is not None  # PSO builds a full state over this budget
    keys = ("best_translated", "best_lossy", "best_cold", "best_after_warmup")
    for k in (*keys, "reward_coldtarget", "action_rms", "action_max_abs"):
        assert k in row and math.isfinite(float(row[k])), k


def test_translate_with_action_matches_translate(pso_native):
    pair = _pair()
    state = to_canonical("PSO", pso_native)
    out, action = translate_with_action(pair, state, "CMAES")
    batch = collate([state])
    ctx = NormContext.from_shared(batch.positions, batch.values)
    with torch.no_grad():
        ref = pair.translate(batch, "CMAES", ctx).index(0)
    assert out.specific.keys() == ref.specific.keys()
    for k in ref.specific:
        assert torch.allclose(out.specific[k], ref.specific[k]), k
    D = state.positions.shape[-1]
    assert action.shape == (pair.decoders["CMAES"].action_dim(D, state.n),)


def test_heldout_metrics_flags_zero_action():
    row = {"best_translated": 1.0, "best_lossy": 2.0, "best_cold": 3.0, "optimum": 0.0}
    zero = [{**row, "action_rms": 0.0, "action_max_abs": 0.0}] * 2
    m = heldout_metrics(zero)
    assert m["action/nonzero_frac"] == 0.0 and m["action/rms"] == 0.0
    mixed = [zero[0], {**row, "action_rms": 0.3, "action_max_abs": 0.9}]
    m = heldout_metrics(mixed)
    assert m["action/nonzero_frac"] == 0.5
    assert math.isclose(m["action/rms"], 0.15) and m["action/max_abs"] == 0.9


def test_zero_action_scores_exactly_the_training_baseline():
    """With a zero action the translated hand-off is the prior, so the eval's
    ``reward/relative`` (the training reward under --reward-mode relative) is
    exactly 0 and every AOCC comparison against the prior is a tie."""
    pair = ActorCritic("PSO", "CMAES", hidden=32, n_layers=1, zero_mean_init=True).translator
    rows = []
    for idx, f in enumerate((1, 10)):
        pid = build_problem_ids({f}, dims=[3], instances=[1])[0]
        row = evaluate_problem(
            pair,
            "PSO",
            "CMAES",
            pid,
            IOHSuite(),
            fe_multiplier=300,
            n_individuals=12,
            seed=0,
            problem_idx=idx,
        )
        assert row is not None
        for k in ("translated", "prior", "lossy", "cold"):
            assert math.isfinite(row[f"best_{k}"]) and 0.0 <= row[f"aocc_{k}"] <= 1.0
        assert math.isclose(row["aocc_translated"], row["aocc_prior"], abs_tol=1e-9)
        for t in HANDOFF_ERT_TARGETS:
            assert row[f"fe_translated_{t:.0e}"] == row[f"fe_prior_{t:.0e}"]
            for k in ("translated", "prior", "lossy", "cold"):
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


def test_aocc_win_rate_counts_ties_half_and_groups_by_function():
    def row(pid, t, p):
        return {
            "problem_id": pid,
            "aocc_translated": t,
            "aocc_prior": p,
            "best_translated": 1.0,
            "best_prior": 1.0,
        }

    rows = [
        row("bbob_f001_i01_d10", 0.6, 0.5),  # win
        row("bbob_f001_i02_d10", 0.4, 0.5),  # loss
        row("bbob_f002_i01_d10", 0.5, 0.5),  # tie
        row("mabbob_f04-10_s00000_d10", 0.9, 0.5),  # win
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
    pair = _pair()
    model = tmp_path / "m.pt"
    torch.save({"state_dict": pair.state_dict(), **translator_meta(pair)}, model)
    out = tmp_path / "out"
    evaluate.main([
        pair.algo_a, pair.algo_b, "--model", str(model), "-d", "2",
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


def test_references_are_the_optimizers_alone():
    """source_only is the warmup run continued: at the switch it stands where the
    hand-offs start. target_only is the training env's coldtarget run."""
    from algorithm_translation.evaluation import heldout

    seen = {}
    original = heldout.run_references

    def spy(sw, *args):
        seen["sw"], seen["out"] = sw, original(sw, *args)
        return seen["out"]

    pid = build_problem_ids({10}, dims=[3], instances=[1])[0]
    kw = {"fe_multiplier": 300, "n_individuals": 12, "seed": 0, "problem_idx": 0}
    plain = evaluate_problem(_pair(), "PSO", "CMAES", pid, IOHSuite(), **kw)
    assert "aocc_source_only" not in plain
    heldout.run_references = spy
    try:
        row = evaluate_problem(_pair(), "PSO", "CMAES", pid, IOHSuite(), references=True, **kw)
    finally:
        heldout.run_references = original
    sw, out = seen["sw"], seen["out"]
    for k in heldout.REFERENCES:
        assert len(out[k]["y_history"]) == sw.max_fe
        assert 0.0 <= row[f"aocc_{k}"] <= 1.0
    before = out["source_only"]["y_history"][: sw.n_fe].min()
    assert math.isclose(before, sw.best_y, rel_tol=1e-5)
    assert math.isclose(
        row["aocc_translated"] - row["aocc_target_only"], row["reward_coldtarget"], abs_tol=1e-6
    )
    # FE-to-target counts from FE 0 for both: the same first hit as in y_history.
    gap = {k: out[k]["y_history"] - sw.optimum for k in heldout.REFERENCES}
    for k in heldout.REFERENCES:
        for t in (t for t in HANDOFF_ERT_TARGETS if t >= 1e-2):  # y_history is float32
            hit = np.flatnonzero(gap[k] <= t)
            assert row[f"fe_{k}_{t:.0e}"] == (hit[0] + 1 if hit.size else math.inf)
    assert "win_rate/aocc_vs_source_only" in heldout_metrics([row])
