"""The train/test split (cross-validation over BBOB functions) keeps train and test
disjoint, and the trainer autosaves + evaluates checkpoints on the held-out split only."""

import argparse

import pytest
import torch

from algorithm_translation.checkpoint import load_policy, load_translator
from algorithm_translation.cli.scenario import add_scenario_args, resolve_test_ids
from algorithm_translation.suite.bbob_splits import (
    ALL_FUNCTIONS,
    INSTANCE_IDS,
    cv_folds,
    cv_split,
)


def _parts(pid):
    f, i, d = pid.split("_")[1:]
    return int(f[1:]), int(i[1:]), int(d[1:])


def test_cv_holds_out_functions_with_every_instance_and_dim_on_both_sides():
    train, test = cv_split([2, 3], fold=1)
    train_f = {_parts(p)[0] for p in train}
    test_f = {_parts(p)[0] for p in test}
    assert test_f == cv_folds()[1] and train_f == ALL_FUNCTIONS - test_f
    for ids in (train, test):
        assert {_parts(p)[1] for p in ids} == set(INSTANCE_IDS)
        assert {_parts(p)[2] for p in ids} == {2, 3}
    assert cv_split([2, 3], fold=1) == (train, test)  # deterministic


def test_cli_only_offers_translatable_optimizers():
    from algorithm_translation.cli import ALGO_CHOICES
    from algorithm_translation.state.schema import has_spec

    assert set(ALGO_CHOICES) == {"SPSO", "CMAES", "MADDE", "UMDA", "AMALGAM"}
    assert all(has_spec(a) for a in ALGO_CHOICES)


def test_eval_drops_training_problems():
    p = argparse.ArgumentParser()
    add_scenario_args(p, for_eval=True)
    # A stored test set that (wrongly) overlaps the train set loses the shared problem.
    ckpt_split = {
        "train_ids": ["bbob_f001_i01_d02"],
        "test_ids": ["bbob_f001_i01_d02", "bbob_f001_i02_d02"],
    }
    assert resolve_test_ids(p.parse_args([]), ckpt_split) == ["bbob_f001_i02_d02"]


def test_train_autosaves_and_evaluates_heldout(tmp_path):
    from algorithm_translation.cli import train

    out = tmp_path / "m.pt"
    argv = [
        "SPSO",
        "CMAES",
        "-d",
        "2",
        "--fold",
        "2",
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
    assert (split["fold"], split["n_folds"]) == (2, 3)
    assert ck["episode"]["fe_multiplier"] == 200 and ck["episode"]["n_source"] == 12
    assert {_parts(p)[0] for p in split["test_ids"]} == cv_folds()[2]
    assert {_parts(p)[0] for p in split["train_ids"]} == ALL_FUNCTIONS - cv_folds()[2]
    ev = ck["eval"]
    assert ev["update"] == 2
    assert ev["eval/SPSO_to_CMAES/n_problems"] == 1
    assert "eval/SPSO_to_CMAES/win_rate/translated_vs_population" in ev
    assert "eval/SPSO_to_CMAES/reward/coldtarget" in ev
    assert "eval/SPSO_to_CMAES/action/nonzero_frac" in ev

    # Both loaders rebuild the trained weights.
    path = str(tmp_path / "m_upd00002.pt")
    policy = load_policy(path)
    assert policy.state_dict().keys() == ck["policy_state_dict"].keys()
    assert all(torch.equal(v, ck["policy_state_dict"][k]) for k, v in policy.state_dict().items())
    translator = load_translator(path)
    assert all(
        torch.equal(v, ck["policy_state_dict"][f"translator.{k}"])
        for k, v in translator.state_dict().items()
    )


def test_cv_folds_partition_every_function_once_stratified():
    from algorithm_translation.suite.bbob_splits import BBOB_GROUPS

    folds = cv_folds(3, seed=0)
    assert sorted(f for fold in folds for f in fold) == sorted(ALL_FUNCTIONS)
    assert [len(f) for f in folds] == [8, 8, 8]
    for group in BBOB_GROUPS:  # each fold holds 1-2 functions of every group
        assert all(1 <= len(fold & set(group)) <= 2 for fold in folds)
    assert cv_folds(3, seed=0) == folds and cv_folds(3, seed=1) != folds


def test_cv_holds_out_every_function_once_over_the_folds():
    tests = []
    for k in range(3):
        train, test = cv_split([2], fold=k, n_folds=3)
        train_f, test_f = {_parts(p)[0] for p in train}, {_parts(p)[0] for p in test}
        assert not train_f & test_f and train_f | test_f == ALL_FUNCTIONS
        tests.append(test_f)
    assert set().union(*tests) == ALL_FUNCTIONS and sum(map(len, tests)) == 24
    with pytest.raises(ValueError):
        cv_split([2], fold=3, n_folds=3)


def test_cv_split_is_recorded():
    from algorithm_translation.cli.scenario import split_from_args, split_record

    p = argparse.ArgumentParser()
    add_scenario_args(p)
    p.add_argument("--switch-cdb", type=float, default=1.0)
    args = p.parse_args(["--fold", "2", "--dims", "2"])
    rec = split_record(args, *split_from_args(args))
    assert (rec["fold"], rec["n_folds"], rec["split_seed"]) == (2, 3, 0)
