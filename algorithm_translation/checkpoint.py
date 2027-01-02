"""Device resolution and checkpoint round-tripping, shared by the trainer and the
evaluators.

A checkpoint holds the policy (the translator and its exploration std), the options
that rebuild it, the train/test ``split`` and the ``episode`` configuration it was
trained with (``rl.episode.EpisodeConfig``), so an evaluation replays the training
episodes. Checkpoints older than the layout of commit 2522be5 are not read: evaluate
them with an older commit, or retrain.
"""

from __future__ import annotations

import os

import torch

from algorithm_translation.models.translator import Translator
from algorithm_translation.rl.episode import EpisodeConfig
from algorithm_translation.rl.policy import TranslationPolicy

# The checkpoint layout written here. 1: commit 2522be5 (no "episode" record).
FORMAT = 2


def resolve_device(name: str = "auto") -> str:
    """Resolve a device string. ``"auto"`` picks CUDA when available, else CPU.

    An explicit ``"cuda"`` that isn't available falls back to CPU with a warning
    (so a CUDA command line still runs on a CPU-only box). Apple MPS has no float64,
    which the optimizer states need, so it is refused.
    """
    if name and name.startswith("mps"):
        raise SystemExit("[device] mps has no float64; use cpu or cuda")
    if name and name != "auto":
        if name.startswith("cuda") and not torch.cuda.is_available():
            print(f"[device] {name!r} requested but CUDA is unavailable; using cpu")
            return "cpu"
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_model_path(algo_a: str, algo_b: str) -> str:
    """Where the trainer saves this pair's checkpoint unless told otherwise."""
    return os.path.join("models", f"{algo_a}_{algo_b}_grpo.pt")


def resolve_model_path(model: str | None, algo_a: str, algo_b: str) -> str:
    """``model`` if given; otherwise the pair's default checkpoint."""
    path = model or default_model_path(algo_a, algo_b)
    if not os.path.exists(path):
        raise SystemExit(f"no such model: {path}" + ("" if model else "; pass --model"))
    return path


def make_checkpoint(
    policy: TranslationPolicy, split: dict, episode: EpisodeConfig | None = None
) -> dict:
    """Everything an evaluation needs to rebuild ``policy`` and replay its episodes."""
    pair = policy.translator
    episode = episode or EpisodeConfig()
    return {
        "format": FORMAT,
        "policy_state_dict": policy.state_dict(),
        "algo_a": pair.algo_a,
        "algo_b": pair.algo_b,
        "hidden": pair.encoder.hidden,
        "n_layers": len(pair.encoder.attn),
        "cov_rank": pair.decoder.cov_rank,
        "cov_residual": pair.decoder.cov_residual,
        "cov_only": pair.decoder.cov_only,
        "split": split,
        "episode": episode.to_dict(),
    }


def read_checkpoint(path: str) -> dict:
    """The checkpoint dict at ``path``, refusing layouts this code cannot rebuild."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "policy_state_dict" not in ckpt or "split" not in ckpt:
        raise SystemExit(
            f"{path} predates the checkpoint layout of commit 2522be5; evaluate it with "
            "an older commit or retrain it"
        )
    return ckpt


def load_policy(path: str | dict) -> TranslationPolicy:
    """The whole policy of a checkpoint (a path or an already read dict)."""
    ckpt = read_checkpoint(path) if isinstance(path, str) else path
    policy = TranslationPolicy(
        ckpt["algo_a"],
        ckpt["algo_b"],
        hidden=ckpt["hidden"],
        n_layers=ckpt["n_layers"],
        cov_rank=ckpt["cov_rank"],
        cov_residual=ckpt["cov_residual"],
        cov_only=ckpt["cov_only"],
    )
    try:
        policy.load_state_dict(ckpt["policy_state_dict"])
    except RuntimeError as exc:
        raise SystemExit(
            f"the checkpoint's weights do not fit this code ({exc}); evaluate it with the "
            "commit it was trained with, or retrain it"
        ) from exc
    return policy.eval()


def load_translator(path: str | dict, device="cpu") -> Translator:
    """The trained translator of a checkpoint."""
    return load_policy(path).translator.to(device).eval()


def checkpoint_episode(ckpt: dict) -> EpisodeConfig:
    """The episode configuration a checkpoint was trained with. A format-1 checkpoint
    did not store it: its ``switch_cdb`` comes from the split record and the rest
    from the defaults, which is reported."""
    if "episode" in ckpt:
        return EpisodeConfig(**ckpt["episode"])
    print(
        "[checkpoint] no episode configuration stored (format 1): using the trainer's "
        "defaults and the split's switch_cdb; pass the training flags to override them"
    )
    return EpisodeConfig(switch_cdb=float(ckpt["split"].get("switch_cdb") or 1.0))
