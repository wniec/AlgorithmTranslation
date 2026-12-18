"""The autosave evaluation scores the held-out split and, with
--eval-train-problems, the pure BBOB training problems as ``eval_train/*``."""

import torch

from algorithm_translation.cli.common import Checkpointer, build_split
from algorithm_translation.cli.train_grpo import parse_args
from algorithm_translation.rl.policy import ActorCritic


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
            "PSO",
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
        ],
        "train",
    )
    train_ids, test_ids = build_split(args)
    ac = ActorCritic("PSO", "CMAES", hidden=16, n_layers=1)
    log = _Log()
    out = str(tmp_path / "m.pt")
    ckpt = Checkpointer(
        args, out, lambda _l=None: {"w": 1}, ac.translator, test_ids, log, train_ids=train_ids
    )
    assert ckpt.train_ids and not any(i.startswith("mabbob") for i in ckpt.train_ids)
    ckpt(0, None)
    for scope in ("eval", "eval_train"):
        key = f"{scope}/PSO_to_CMAES/reward/relative"
        assert key in log.logged, sorted(log.logged)
        assert f"{scope}/PSO_to_CMAES/win_rate/aocc_vs_prior" in log.logged
    saved = torch.load(str(tmp_path / "m_upd00001.pt"), weights_only=False)
    assert "eval_train/PSO_to_CMAES/reward/relative" in saved["eval"]
    # Per-function breakdowns: kept locally and in the checkpoint, not in W&B.
    assert not any("/by_fn/" in k for k in log.logged)
    by_fn = [k for k in log.file_only if "/by_fn/" in k]
    assert by_fn and all(k in saved["eval"] for k in by_fn)


def test_file_only_metrics_skip_wandb_but_reach_the_file(tmp_path):
    import json

    from algorithm_translation.tracking import WandbLogger

    path = tmp_path / "m.metrics.jsonl"
    logger = WandbLogger(enabled=False, x_axis="update", metrics_path=str(path))
    logger.log({"eval/a": 1.0}, step=3, file_only={"eval/X/by_fn/f01/b": 2.0})
    logger.finish()
    rec = json.loads(path.read_text().splitlines()[1])
    assert rec == {"eval/a": 1.0, "eval/X/by_fn/f01/b": 2.0, "update": 3}
