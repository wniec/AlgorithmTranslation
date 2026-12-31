"""Generalization scenarios (lopo / loio) keep train and test disjoint, and the
trainer autosaves + evaluates checkpoints on the held-out split only."""

import argparse

import pytest
import torch

from algorithm_translation.cli.scenario import add_scenario_args, resolve_test_ids
from algorithm_translation.suite.bbob_splits import (
    ALL_FUNCTIONS,
    DEFAULT_TRAIN_INSTANCES,
    EASY_TRAIN_FUNCTIONS,
    INSTANCE_IDS,
    scenario_split,
)
from algorithm_translation.train_loop import load_policy, load_translator


def _parts(pid):
    f, i, d = pid.split("_")[1:]
    return int(f[1:]), int(i[1:]), int(d[1:])


def test_lopo_holds_out_functions():
    train, test = scenario_split("lopo", [2, 3], split="easy")
    train_f = {_parts(p)[0] for p in train}
    test_f = {_parts(p)[0] for p in test}
    assert train_f == EASY_TRAIN_FUNCTIONS
    assert test_f == ALL_FUNCTIONS - EASY_TRAIN_FUNCTIONS
    assert not train_f & test_f


def test_lopo_random_is_seeded_and_disjoint():
    a = scenario_split("lopo", [2], split="random", seed=3)
    b = scenario_split("lopo", [2], split="random", seed=3)
    assert a == b
    assert not {_parts(p)[0] for p in a[0]} & {_parts(p)[0] for p in a[1]}


def test_loio_holds_out_instances():
    train, test = scenario_split("loio", [2], train_instances=[1, 2], test_instances=[3])
    assert {_parts(p)[0] for p in train} == {_parts(p)[0] for p in test} == ALL_FUNCTIONS
    assert {_parts(p)[1] for p in train} == {1, 2}
    assert {_parts(p)[1] for p in test} == {3}


def test_lopo_default_uses_every_instance_on_both_sides():
    train, test = scenario_split("lopo", [2], split="easy")
    assert {_parts(p)[1] for p in train} == set(INSTANCE_IDS)
    assert {_parts(p)[1] for p in test} == set(INSTANCE_IDS)


def test_loio_default_instances():
    train, test = scenario_split("loio", [2])
    train_i = {_parts(p)[1] for p in train}
    test_i = {_parts(p)[1] for p in test}
    assert train_i == set(DEFAULT_TRAIN_INSTANCES) and len(train_i) == 10
    assert test_i == set(INSTANCE_IDS) - train_i == {76, 77, 78, 79, 80}


def test_loio_overlapping_instances_rejected():
    with pytest.raises(ValueError):
        scenario_split("loio", [2], train_instances=[1, 2], test_instances=[2, 3])


def test_cli_only_offers_translatable_optimizers():
    from algorithm_translation.cli import ALGO_CHOICES
    from algorithm_translation.state.schema import has_spec

    assert {"PSO", "CMAES", "MADDE", "BOBYQA"} <= set(ALGO_CHOICES)
    assert all(has_spec(a) for a in ALGO_CHOICES)


def test_eval_drops_training_problems():
    p = argparse.ArgumentParser()
    add_scenario_args(p, for_eval=True)
    # Ask for a loio set whose test instances overlap the checkpoint's train set.
    args = p.parse_args(
        [
            "--scenario",
            "loio",
            "-d",
            "2",
            "--instances",
            "9",
            "--test-instances",
            "1",
            "2",
            "--functions",
            "1",
        ]
    )
    ckpt_split = {
        "scenario": "loio",
        "train_ids": ["bbob_f001_i01_d02"],
        "test_ids": ["bbob_f001_i02_d02"],
    }
    assert resolve_test_ids(args, ckpt_split) == ["bbob_f001_i02_d02"]


def test_train_autosaves_and_evaluates_heldout(tmp_path):
    from algorithm_translation.cli import train

    out = tmp_path / "m.pt"
    argv = [
        "PSO",
        "CMAES",
        "-d",
        "2",
        "--scenario",
        "lopo",
        "--functions",
        "1",
        "2",
        "4",
        "6",
        "--instances",
        "1",
        "--fe-multiplier",
        "200",
        "--n-individuals",
        "12",
        "--updates",
        "2",
        "--groups-per-update",
        "2",
        "--group-size",
        "2",
        "--epochs",
        "1",
        "--hidden",
        "16",
        "--n-layers",
        "1",
        "--save-every",
        "1",
        "--eval-max-problems",
        "1",
        "--device",
        "cpu",
        "--out",
        str(out),
    ]
    train.main(argv)

    for name in ("m_upd00001.pt", "m_upd00002.pt", "m.pt"):
        assert (tmp_path / name).exists(), name
    ck = torch.load(tmp_path / "m_upd00002.pt", weights_only=False)
    split = ck["split"]
    assert split["scenario"] == "lopo"
    assert {_parts(p)[0] for p in split["train_ids"]} == {4, 6}
    assert {_parts(p)[0] for p in split["test_ids"]} == {1, 2}
    ev = ck["eval"]
    assert ev["update"] == 2
    assert ev["eval/PSO_to_CMAES/n_problems"] == 1
    assert "eval/PSO_to_CMAES/win_rate/translated_vs_population" in ev
    assert "eval/PSO_to_CMAES/reward/coldtarget" in ev
    assert "eval/PSO_to_CMAES/action/nonzero_frac" in ev

    # Both loaders rebuild the trained weights, also from a checkpoint in the format
    # that kept one encoder/decoder per algorithm (and a critic).
    old = {k: v for k, v in ck.items() if k != "policy_state_dict"}

    def renamed(state_dict):
        names = {
            "encoder": ("encoders", "PSO", "CMAES"),
            "decoder": ("decoders", "CMAES", "PSO"),
            "log_std": ("log_std", "CMAES", "PSO"),
            "std_token_head": ("std_token_head", "CMAES", "PSO"),
            "std_global_head": ("std_global_head", "CMAES", "PSO"),
        }
        result = {}
        for key, value in state_dict.items():
            base = "translator." if key.startswith("translator.") else ""
            head, *rest = key.removeprefix(base).split(".")
            if head == "log_std_max":  # newer than that format, which never had it
                continue
            group, used, unused = names[head]
            for algo, v in ((used, value), (unused, torch.zeros(1))):
                result[base + ".".join([group, algo, *rest])] = v
        return result

    old["state_dict"] = renamed(ck["state_dict"])
    old["actor_critic_state_dict"] = {
        **renamed(ck["policy_state_dict"]),
        "critic.0.weight": torch.zeros(3),
        "critic_encoders.PSO.x": torch.zeros(3),
    }
    torch.save(old, tmp_path / "old.pt")
    for name in ("m_upd00002.pt", "old.pt"):
        path = str(tmp_path / name)
        for loaded, key in (
            (load_translator(path), "state_dict"),
            (load_policy(path), "policy_state_dict"),
        ):
            state = loaded.state_dict()
            assert state.keys() == ck[key].keys()
            assert all(torch.equal(v, ck[key][k]) for k, v in state.items())


def test_cv_folds_partition_every_function_once_stratified():
    from algorithm_translation.suite.bbob_splits import BBOB_GROUPS, cv_folds

    folds = cv_folds(3, seed=0)
    assert sorted(f for fold in folds for f in fold) == sorted(ALL_FUNCTIONS)
    assert [len(f) for f in folds] == [8, 8, 8]
    for group in BBOB_GROUPS:  # each fold holds 1-2 functions of every group
        assert all(1 <= len(fold & set(group)) <= 2 for fold in folds)
    assert cv_folds(3, seed=0) == folds and cv_folds(3, seed=1) != folds


def test_lopo_cv_holds_out_one_fold():
    tests = []
    for k in range(3):
        train, test = scenario_split("lopo", [2], split="cv", fold=k, n_folds=3)
        train_f, test_f = {_parts(p)[0] for p in train}, {_parts(p)[0] for p in test}
        assert not train_f & test_f and train_f | test_f == ALL_FUNCTIONS
        tests.append(test_f)
    assert set().union(*tests) == ALL_FUNCTIONS and sum(map(len, tests)) == 24
    with pytest.raises(ValueError):
        scenario_split("lopo", [2], split="cv", fold=3, n_folds=3)


def test_cv_split_is_recorded():
    from algorithm_translation.cli.scenario import split_from_args, split_record

    p = argparse.ArgumentParser()
    add_scenario_args(p)
    p.add_argument("--switch-cdb", type=float, default=1.0)
    args = p.parse_args(["--split", "cv", "--fold", "2", "--dims", "2"])
    rec = split_record(args, *split_from_args(args))
    assert (rec["split"], rec["fold"], rec["n_folds"], rec["split_seed"]) == ("cv", 2, 3, 0)
