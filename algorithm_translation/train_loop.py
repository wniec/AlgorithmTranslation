"""Device resolution and checkpoint round-tripping, shared by the trainer and the
evaluators."""

from __future__ import annotations

import os
import re

import torch

from algorithm_translation.models.translator import Translator
from algorithm_translation.rl.policy import TranslationPolicy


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


def make_checkpoint(policy: TranslationPolicy, split: dict) -> dict:
    """The translator (all an evaluation needs), the whole policy, the options that
    rebuild them and the train/test ``split``."""
    pair = policy.translator
    return {
        "state_dict": pair.state_dict(),
        "policy_state_dict": policy.state_dict(),
        "algo_a": pair.algo_a,
        "algo_b": pair.algo_b,
        "hidden": pair.encoder.hidden,
        "n_layers": len(pair.encoder.attn),
        "cov_rank": pair.decoder.cov_rank,
        "cov_residual": pair.cov_residual,
        "cov_only": pair.cov_only,
        "split": split,
    }


def _architecture(ckpt: dict) -> dict:
    # MadDE's archive used to be decoded point by point ("set_head").
    if ckpt["algo_b"] == "MADDE" and any("set_head" in k for k in ckpt["state_dict"]):
        raise SystemExit("this model targets MADDE and predates its computed prior; retrain it")
    if ckpt.get("use_history"):
        raise SystemExit(
            "this model was trained with --use-history, which was removed; evaluate it "
            "with commit 4130808 or retrain it"
        )
    return {
        "hidden": ckpt.get("hidden", 64),
        "n_layers": ckpt.get("n_layers", 2),
        "cov_rank": ckpt.get("cov_rank", 4),
        "cov_residual": ckpt.get("cov_residual", "widen"),
        "cov_only": ckpt.get("cov_only", False),
    }


# Modules that checkpoints from before the translator became one-directional keep per
# algorithm -> (their name now, the role whose copy is used).
_PER_ALGO = {
    "encoders": ("encoder", "algo_a"),
    "decoders": ("decoder", "algo_b"),
    "log_std": ("log_std", "algo_b"),
    "std_token_head": ("std_token_head", "algo_b"),
    "std_global_head": ("std_global_head", "algo_b"),
}
_PER_ALGO_KEY = re.compile(rf"^(translator\.)?({'|'.join(_PER_ALGO)})\.([A-Z]+)(?=\.|$)")


def _one_directional(state_dict: dict, ckpt: dict) -> dict:
    """``state_dict`` with an older checkpoint's keys renamed, without its reverse
    direction and critic. A current state dict is returned unchanged."""
    out = {}
    for key, value in state_dict.items():
        if key.startswith("critic"):
            continue
        if m := _PER_ALGO_KEY.match(key):
            name, role = _PER_ALGO[m[2]]
            if m[3] != ckpt[role]:
                continue
            key = f"{m[1] or ''}{name}{key[m.end() :]}"
        out[key] = value
    return out


def load_translator(path: str, device="cpu") -> Translator:
    """The trained translator of a checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    translator = Translator(ckpt["algo_a"], ckpt["algo_b"], **_architecture(ckpt))
    translator.load_state_dict(_one_directional(ckpt["state_dict"], ckpt))
    return translator.to(device).eval()


def load_policy(path: str) -> TranslationPolicy:
    """The whole policy of a checkpoint: the translator and its exploration std."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    policy = TranslationPolicy(ckpt["algo_a"], ckpt["algo_b"], **_architecture(ckpt))
    # "actor_critic_state_dict": its name before the critic was dropped.
    state_dict = ckpt.get("policy_state_dict") or ckpt["actor_critic_state_dict"]
    policy.load_state_dict(_one_directional(state_dict, ckpt))
    return policy.eval()


def load_checkpoint_split(path: str) -> dict | None:
    """The train/test split a checkpoint was trained under (``None`` for
    checkpoints saved before splits were recorded)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt.get("split")
