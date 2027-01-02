"""Metrics logging: a local JSON-lines file, optionally mirrored to Weights & Biases.

Every ``log`` call is appended to ``metrics_path`` as one JSON line (its first line
holds ``{"_config": ...}``); that file is what ``uv run analyze`` reads. With
``wandb=True`` the metrics also go to W&B, except those passed as ``file_only``
(e.g. the many per-function breakdowns). W&B credentials and defaults are read from
the environment; ``.env`` (git-ignored, see ``.env.example``) is loaded
automatically. ``wandb`` is imported only when it is used.

Usage::

    logger = MetricsLogger("models/run.metrics.jsonl", wandb=args.wandb, config=vars(args))
    logger.log({"loss": 0.1}, step=epoch)
    logger.finish()
"""

from __future__ import annotations

import json
import math
import os

from dotenv import load_dotenv

load_dotenv()

DEFAULT_PROJECT = "algorithm-translation"


class MetricsLogger:
    def __init__(
        self,
        metrics_path: str | None = None,
        *,
        wandb: bool = False,
        project: str | None = None,
        run_name: str | None = None,
        group: str | None = None,
        config: dict | None = None,
        x_axis: str = "step",
    ):
        self.run = None
        self.x_axis = x_axis
        self._file = None
        if metrics_path:
            os.makedirs(os.path.dirname(metrics_path) or ".", exist_ok=True)
            self._file = open(metrics_path, "w", encoding="utf-8")  # noqa: SIM115
            self._write({"_config": config or {}})
        if not wandb:
            return
        import wandb as wb

        self.run = wb.init(
            project=project or os.getenv("WANDB_PROJECT", DEFAULT_PROJECT),
            entity=os.getenv("WANDB_ENTITY") or None,
            name=run_name,
            group=group,
            mode=os.getenv("WANDB_MODE", "online"),
            config=config or {},
        )
        # Make the dashboards default to a meaningful x-axis (e.g. "update")
        # instead of wandb's internal "_step".
        wb.define_metric(x_axis)
        wb.define_metric("*", step_metric=x_axis)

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
        import wandb as wb

        payload = dict(metrics)
        if step is not None:
            payload.setdefault(self.x_axis, step)
        # No explicit step= : let wandb auto-increment _step while the chosen
        # x_axis field carries the semantic step. Both axes then have data.
        wb.log(payload)

    def finish(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        if self.run is not None:
            import wandb as wb

            wb.finish()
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
