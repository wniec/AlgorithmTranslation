"""Running many held-out episodes: over several processes, and resumable.

Every episode is a pure function of the model, the episode configuration, the seed and its
``Task``, so neither the number of processes nor an interruption changes the results.
"""

from __future__ import annotations

import copy
import hashlib
import multiprocessing as mp
import os
import pickle
import threading
from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor, as_completed
from typing import NamedTuple

import torch

from algorithm_translation.rl.episode import EpisodeConfig
from algorithm_translation.suite import IOHSuite, problem_dim


class Task(NamedTuple):
    """One episode: a problem, its position in the held-out order (which seeds the
    episode) and the repeat."""

    problem_idx: int
    problem_id: str
    seed_rep: int


class EpisodeStore:
    """Finished episodes on disk, appended one by one, so an interrupted evaluation goes
    on where it stopped. ``header`` says what determines an episode besides its task
    (``store_header``); a file with another header is started over."""

    def __init__(self, path: str, header: dict):
        self.path = path
        self.done: dict[Task, object] = {}
        end = self._read(header) if os.path.exists(path) else 0
        self._file = open(path, "r+b" if end else "wb")  # noqa: SIM115
        if end:  # drop a record cut off by the interruption
            self._file.truncate(end)
            self._file.seek(end)
            print(f"[resume] {len(self.done)} finished episodes in {path}", flush=True)
        else:
            self._append(header)

    def _read(self, header: dict) -> int:
        """Load the finished episodes; the offset after the last complete one, or 0."""
        end = 0
        with open(self.path, "rb") as fh:
            try:
                if pickle.load(fh) != header:
                    print(f"[resume] {self.path} is of another model or setting: starting over")
                    return 0
                end = fh.tell()
                while True:
                    task, result = pickle.load(fh)
                    self.done[Task(*task)] = result
                    end = fh.tell()
            except (EOFError, pickle.UnpicklingError):
                return end

    def _append(self, record) -> None:
        self._file.write(pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))
        self._file.flush()

    def add(self, task: Task, result) -> None:
        self.done[task] = result
        self._append((tuple(task), result))

    def close(self) -> None:
        self._file.close()

    def remove(self) -> None:
        self.close()
        os.remove(self.path)


def store_header(model: str, config: EpisodeConfig, seed: int, **options) -> dict:
    """What a stored episode depends on besides its task."""
    with open(model, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    return {"model": digest, "episode": config.to_dict(), "seed": seed, **options}


# Per-process state of a worker: "play" and its fixed arguments.
_WORKER: dict = {}


def _init_worker(play: Callable, translator: bytes, config: EpisodeConfig, options: dict) -> None:
    torch.set_num_threads(1)  # one process per core already
    if (parent := mp.parent_process()) is not None:
        # A killed parent cannot stop its workers: they stop themselves.
        threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()
    _WORKER.update(
        play=play,
        translator=pickle.loads(translator),
        suite=IOHSuite(),
        config=config,
        options=options,
    )


def _work(task: Task) -> bytes:
    w = _WORKER
    result = w["play"](
        w["translator"],
        task.problem_id,
        w["suite"],
        w["config"],
        problem_idx=task.problem_idx,
        seed_rep=task.seed_rep,
        **w["options"],
    )
    return pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)


def _work_with(setup: bytes, key: str, task: Task) -> bytes:
    """``_work`` in a process of someone else's pool, set up when ``setup`` is new to it."""
    if _WORKER.get("key") != key:
        play, translator, config, options = pickle.loads(setup)
        _WORKER.update(
            play=play,
            translator=pickle.loads(translator),
            suite=IOHSuite(),
            config=config,
            options=options,
            key=key,
        )
    return _work(task)


def run_tasks(
    play: Callable,
    translator,
    tasks: list[Task],
    config: EpisodeConfig,
    *,
    n_workers: int = 1,
    executor: Executor | None = None,
    store: EpisodeStore | None = None,
    progress: bool = False,
    **options,
) -> list:
    """``play(translator, problem_id, suite, config, problem_idx=, seed_rep=, **options)``
    for every task, in the order of ``tasks``. ``play`` must be a module-level function.
    Episodes already in ``store`` are not run again. Runs on a CPU copy of
    ``translator``, in ``executor`` when given (its processes must use one torch thread,
    as the rollout workers do), else in ``n_workers`` processes of its own."""
    done = dict(store.done) if store is not None else {}
    todo = [t for t in tasks if t not in done]
    # The longest first, so no process is left alone with one at the end.
    todo.sort(key=lambda t: -problem_dim(t.problem_id))
    translator = copy.deepcopy(translator).cpu().eval()
    init = (play, pickle.dumps(translator), config, options)

    bar = None
    if progress:
        from tqdm import tqdm

        bar = tqdm(total=len(tasks), initial=len(tasks) - len(todo), desc="evaluating",
                   unit="ep", mininterval=10)  # fmt: skip

    def finish(task: Task, result: bytes) -> None:
        done[task] = pickle.loads(result)
        if store is not None:
            store.add(task, done[task])
        if bar is not None:
            bar.update()

    def finish_all(futures: dict) -> None:
        try:
            for future in as_completed(futures):
                finish(futures[future], future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    try:
        if executor is not None:
            setup = pickle.dumps(init)
            key = hashlib.sha256(setup).hexdigest()
            finish_all({executor.submit(_work_with, setup, key, t): t for t in todo})
        elif n_workers > 1 and len(todo) > 1:
            with ProcessPoolExecutor(
                max_workers=min(n_workers, len(todo)),
                mp_context=mp.get_context("spawn"),  # live ioh problems are not fork-safe
                initializer=_init_worker,
                initargs=init,
            ) as pool:
                finish_all({pool.submit(_work, t): t for t in todo})
        elif todo:
            # One torch thread, as in the workers: the last digits depend on it.
            threads = torch.get_num_threads()
            try:
                _init_worker(*init)
                for task in todo:
                    finish(task, _work(task))
            finally:
                torch.set_num_threads(threads)
                _WORKER.clear()
    finally:
        if bar is not None:
            bar.close()
    return [done[t] for t in tasks]
