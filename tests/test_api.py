"""Public-surface contract: the console-script entry points import and expose a
callable ``main``, and the package ``__init__`` re-exports stay intact. These
catch rename/move breakage (missing modules, dropped re-exports) cheaply.
"""

import dataclasses
import importlib


def test_cli_modules_expose_main():
    for name in ("train", "evaluate", "analyze"):
        mod = importlib.import_module(f"algorithm_translation.cli.{name}")
        assert callable(mod.main), f"algorithm_translation.cli.{name}.main missing/not callable"


def test_package_reexports_intact():
    surface = {
        "rl.grpo": (
            "GRPOConfig",
            "Group",
            "GroupCollector",
            "group_advantages",
            "train_grpo",
            "update",
        ),
        "state": (
            "CanonicalState",
            "augment_native",
            "has_full_state",
            "collate",
            "to_canonical",
            "from_canonical",
            "warm_start_optimizer",
        ),
        "models": ("Translator", "NormContext"),
        "suite": ("IOHSuite", "build_problem_ids", "problem_dim"),
    }
    for module, names in surface.items():
        mod = importlib.import_module(f"algorithm_translation.{module}")
        for n in names:
            assert hasattr(mod, n), f"algorithm_translation.{module}.{n} missing"


def test_cli_accepts_negative_scientific_values():
    """argparse alone reads "-1e-3" as an option ("expected one argument")."""
    from algorithm_translation.cli import make_parser

    p = make_parser()
    p.add_argument("-d", type=int)
    p.add_argument("--ent-coef", type=float)
    for raw, value in (("-1e-3", -1e-3), ("-2.5E+4", -2.5e4), ("-0.01", -0.01), ("-3", -3.0)):
        assert p.parse_args(["--ent-coef", raw]).ent_coef == value
    assert p.parse_args(["-d", "5"]).d == 5  # real options still parse


def test_evaluators_run_episodes_as_trained():
    """Unset episode flags of the evaluators fall back to the checkpoint's configuration;
    a given flag overrides only its own field."""
    from algorithm_translation.analysis import behaviour_analysis
    from algorithm_translation.cli import evaluate, train
    from algorithm_translation.cli.common import episode_config

    trained = train.parse_args(
        ["SPSO", "CMAES", "--fe-multiplier", "300", "--n-individuals", "12",
         "--switch-cdb", "4", "--aocc-decades", "6", "--endpoint-reward"]
    ).episode  # fmt: skip
    for mod in (evaluate, behaviour_analysis):
        assert episode_config(mod.parse_args(["SPSO", "CMAES"]), trained) == trained
        args = mod.parse_args(["SPSO", "CMAES", "--fe-multiplier", "100"])
        assert episode_config(args, trained) == dataclasses.replace(trained, fe_multiplier=100)
