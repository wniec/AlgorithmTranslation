"""Held-out episodes over several processes, limited and resumed: always the same episodes."""

import pandas as pd
import pytest
import torch

from algorithm_translation.evaluation.heldout import heldout_tasks, play_row
from algorithm_translation.evaluation.runner import EpisodeStore, run_tasks
from algorithm_translation.rl.episode import EpisodeConfig
from algorithm_translation.rl.policy import TranslationPolicy
from algorithm_translation.suite import build_problem_ids
from algorithm_translation.suite.mixtures import is_mixture, mixture_id

IDS = build_problem_ids({1, 8}, dims=[2, 3], instances=[1])
IDS += [mixture_id([1, 8], i, 2) for i in range(10)]
CONFIG = EpisodeConfig(fe_multiplier=100, n_source=10, n_target=10)


def test_limits_keep_the_episodes_of_the_problems_they_keep():
    full = heldout_tasks(IDS, seed=1, seed_reps=2)
    assert len(full) == 2 * len(IDS)
    few = heldout_tasks(IDS, seed=1, seed_reps=2, max_mixtures=3)
    assert set(few) <= set(full)  # same position, so the same seeds
    kept = {t.problem_id for t in few}
    assert sum(map(is_mixture, kept)) == 3 and len(kept) == 4 + 3  # every BBOB problem
    assert not any(is_mixture(t.problem_id) for t in heldout_tasks(IDS, 1, max_mixtures=0))
    assert heldout_tasks(IDS, 1, max_problems=5) == heldout_tasks(IDS, 1)[:5]


def _run(tasks, **kw):
    torch.manual_seed(0)
    translator = TranslationPolicy("SPSO", "CMAES", hidden=16, n_layers=1).translator
    return run_tasks(play_row, translator, tasks, CONFIG, seed=1, source_only=True, **kw)


def test_processes_and_an_interruption_do_not_change_the_rows(tmp_path):
    tasks = heldout_tasks(IDS, seed=1, max_mixtures=2)
    want = pd.DataFrame(_run(tasks))
    pd.testing.assert_frame_equal(pd.DataFrame(_run(tasks, n_workers=2)), want)

    path, header = str(tmp_path / "x.partial"), {"model": "a"}
    store = EpisodeStore(path, header)
    _run(tasks[:3], store=store)
    store.close()
    with open(path, "ab") as fh:
        fh.write(b"\x80\x05\x95cut off")  # killed while writing a record
    store = EpisodeStore(path, header)
    assert set(store.done) == set(tasks[:3])
    pd.testing.assert_frame_equal(pd.DataFrame(_run(tasks, store=store)), want)
    store.close()
    store = EpisodeStore(path, header)
    assert set(store.done) == set(tasks)
    store.close()
    assert not EpisodeStore(path, {"model": "b"}).done  # another model: started over


def test_a_failing_episode_is_reported():
    with pytest.raises(ValueError):
        _run([t._replace(problem_id="bbob_f99_i01_d02") for t in heldout_tasks(IDS, 1)[:1]])


def test_training_evaluates_on_its_rollout_workers(tmp_path):
    """Episodes of several dimensions and checkpoint evaluations, over one process or
    two: the same weights and the same metrics."""
    import json

    from algorithm_translation.cli import train

    def run(workers):
        out = tmp_path / f"w{workers}.pt"
        train.main(
            f"SPSO CMAES -d 2 5 3 --fe-multiplier 100 --updates 2 --groups-per-update 5 "
            f"--group-size 2 --epochs 1 --hidden 16 --n-layers 1 --save-every 1 "
            f"--eval-max-problems 3 --mixture-fraction 0.5 --device cpu "
            f"--n-workers {workers} --out {out}".split()
        )
        lines = (tmp_path / f"w{workers}.metrics.jsonl").read_text().splitlines()[1:]
        metrics = [json.loads(line) for line in lines]
        assert any("eval/SPSO_to_CMAES/reward/relative" in m for m in metrics)
        for m in metrics:
            m.pop("eval/seconds", None)
        return torch.load(out, weights_only=False)["policy_state_dict"], metrics

    (weights, metrics), (weights2, metrics2) = run(1), run(2)
    assert metrics == metrics2
    assert all(torch.equal(v, weights2[k]) for k, v in weights.items())
