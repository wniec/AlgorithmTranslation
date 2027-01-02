"""The autosave evaluation scores the held-out split and, with
--eval-train-problems, training problems as ``eval_train/*``."""

import torch

from algorithm_translation.cli.common import Checkpointer, build_split
from algorithm_translation.cli.train import parse_args
from algorithm_translation.rl.policy import TranslationPolicy
from algorithm_translation.suite.mixtures import is_mixture


class _Log:
    def __init__(self):
        self.logged = {}  # what W&B would get
        self.file_only = {}  # local metrics file only

    def log(self, metrics, step=None, file_only=None):
        self.logged.update(metrics)
        self.file_only.update(file_only or {})


def test_checkpoint_scores_held_out_and_held_in(tmp_path):
    args = parse_args(
        [
            "SPSO",
            "CMAES",
            "--dims",
            "2",
            "--fe-multiplier",
            "200",
            "--save-every",
            "1",
            "--eval-max-problems",
            "2",
            "--eval-train-problems",
            "2",
            "--eval-reps",
            "1",
            "--mixture-fraction",
            "0.5",
        ]
    )
    train_ids, test_ids = build_split(args)
    policy = TranslationPolicy("SPSO", "CMAES", hidden=16, n_layers=1)
    log = _Log()
    out = str(tmp_path / "m.pt")
    ckpt = Checkpointer(
        args, out, lambda: {"w": 1}, policy.translator, train_ids, test_ids, log, args.episode
    )
    # Both sides are augmented alike, and scored as they are.
    assert all(any(map(is_mixture, ids)) for ids in (train_ids, test_ids))
    assert ckpt.train_ids == train_ids and ckpt.test_ids == test_ids
    ckpt(0)
    for scope in ("eval", "eval_train"):
        key = f"{scope}/SPSO_to_CMAES/reward/relative"
        assert key in log.logged, sorted(log.logged)
        assert f"{scope}/SPSO_to_CMAES/win_rate/aocc_vs_prior" in log.logged
    saved = torch.load(str(tmp_path / "m_upd00001.pt"), weights_only=False)
    assert "eval_train/SPSO_to_CMAES/reward/relative" in saved["eval"]
    # Per-function breakdowns: kept locally and in the checkpoint, not in W&B.
    assert not any("/by_fn/" in k for k in log.logged)
    by_fn = [k for k in log.file_only if "/by_fn/" in k]
    assert by_fn and all(k in saved["eval"] for k in by_fn)


def test_file_only_metrics_skip_wandb_but_reach_the_file(tmp_path):
    import json

    from algorithm_translation.tracking import MetricsLogger

    path = tmp_path / "m.metrics.jsonl"
    logger = MetricsLogger(str(path), x_axis="update")
    logger.log({"eval/a": 1.0}, step=3, file_only={"eval/X/by_fn/f01/b": 2.0})
    logger.finish()
    rec = json.loads(path.read_text().splitlines()[1])
    assert rec == {"eval/a": 1.0, "eval/X/by_fn/f01/b": 2.0, "update": 3}
