"""Optional Weights & Biases logging.

Credentials and defaults are read from the environment; ``.env`` (git-ignored,
see ``.env.example``) is loaded automatically. ``wandb`` is imported lazily so
the dependency is only touched when logging is actually enabled.

Usage::

    logger = WandbLogger(enabled=args.wandb, project=..., run_name=..., config=vars(args))
    logger.log({"loss": 0.1}, step=epoch)
    logger.finish()

When ``enabled`` is False every W&B call is a no-op, so call sites stay clean.
With ``metrics_path`` every ``log`` call is also appended to that file as one
JSON line (independent of W&B; its first line holds ``{"_config": ...}``), which
is what ``uv run analyze`` reads. Metrics passed as ``file_only`` go to that
file but not to W&B (e.g. the many per-function breakdowns).
"""

from __future__ import annotations

import json
import math
import os

try:  # loading .env is best-effort; absence of python-dotenv must not break runs
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

DEFAULT_PROJECT = "algorithm-translation"


class WandbLogger:
    def __init__(
        self,
        enabled: bool = False,
        *,
        project: str | None = None,
        run_name: str | None = None,
        group: str | None = None,
        config: dict | None = None,
        x_axis: str = "step",
        metrics_path: str | None = None,
    ):
        self.run = None
        self.x_axis = x_axis
        self._file = None
        if metrics_path:
            os.makedirs(os.path.dirname(metrics_path) or ".", exist_ok=True)
            self._file = open(metrics_path, "w", encoding="utf-8")  # noqa: SIM115
            self._write({"_config": config or {}})
        if not enabled:
            return
        import wandb  # lazy: only required when --wandb is passed

        self.run = wandb.init(
            project=project or os.getenv("WANDB_PROJECT", DEFAULT_PROJECT),
            entity=os.getenv("WANDB_ENTITY") or None,
            name=run_name,
            group=group,
            mode=os.getenv("WANDB_MODE", "online"),
            config=config or {},
        )
        # Make the dashboards default to a meaningful x-axis (e.g. "update" /
        # "epoch") instead of wandb's internal "_step", and avoid charts that
        # read empty on the "_step" axis.
        wandb.define_metric(x_axis)
        wandb.define_metric("*", step_metric=x_axis)

    def _write(self, record: dict) -> None:
        self._file.write(json.dumps(record, default=_jsonable) + "\n")
        self._file.flush()

    def log(self, metrics: dict, step: int | None = None, file_only: dict | None = None) -> None:
        if self._file is not None:
            rec = {k: _finite_or_none(v) for k, v in {**metrics, **(file_only or {})}.items()}
            if step is not None:
                rec.setdefault(self.x_axis, step)
            self._write(rec)
        if self.run is None:
            return
        import wandb

        payload = dict(metrics)
        if step is not None:
            payload.setdefault(self.x_axis, step)
        # No explicit step= : let wandb auto-increment _step while the chosen
        # x_axis field carries the semantic step. Both axes then have data.
        wandb.log(payload)

    def finish(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        if self.run is not None:
            import wandb

            wandb.finish()
            self.run = None


def _jsonable(v):
    """Fallback JSON encoding: numpy/torch scalars as numbers, else str."""
    try:
        return _finite_or_none(float(v))
    except (TypeError, ValueError):
        return str(v)


def _finite_or_none(v):
    """JSON has no NaN/inf: store them as null."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v
