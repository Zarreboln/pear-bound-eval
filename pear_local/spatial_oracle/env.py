"""LIBERO episodes for development: LIBERO's tasks from freshly sampled initial states.

LIBERO's 50 official initial states per task (trial ids 0-49) are PEAR's evaluation set and its RL training set, so no
method may be chosen or tuned on them. ``LiberoDevEnv`` plays the same tasks, with everything else of ``LiberoEnv``
unchanged, from the states of spatial_oracle/init_states/ (make_init_states.py): trial id DEV_TRIAL_BASE + k is row k of
<suite>/task<id>.npy. PEAR's own env is not modified: the subclass only swaps where the initial states come from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pear.envs.libero.env import LiberoEnv


class _DevBenchmark:
    """A LIBERO benchmark whose initial states of a task are the development ones."""

    def __init__(self, benchmark: Any, suite: str) -> None:
        self._benchmark, self._suite = benchmark, suite

    def __getattr__(self, name: str) -> Any:
        return getattr(self._benchmark, name)

    def get_task_init_states(self, task_id: int) -> np.ndarray:
        return LiberoDevEnv.init_states(self._suite, task_id)


class LiberoDevEnv(LiberoEnv):
    DEV_TRIAL_BASE = 1000  # trial ids from here: far from the official 0-49, so records cannot be mistaken for them
    INIT_STATES_DIR = Path(__file__).with_name("init_states")
    _benchmark_by_suite: dict[str, Any] = {}  # this class's own (the wrapped benchmarks), not LiberoEnv's

    def __init__(self, suite: str, task_id: int, trial_id: int) -> None:
        if int(trial_id) < self.DEV_TRIAL_BASE:
            raise ValueError(
                f"trial {trial_id} is not a development trial ({self.DEV_TRIAL_BASE}+): the official trials "
                f"0..{self.TRIALS_PER_TASK - 1} are the evaluation set and play in LiberoEnv"
            )
        index = int(trial_id) - self.DEV_TRIAL_BASE
        state_n = len(self.init_states(suite, int(task_id)))
        if index >= state_n:
            raise ValueError(f"trial {trial_id}: {suite} task {task_id} has {state_n} development states")

        super().__init__(suite, task_id, 0)
        # LiberoEnv._open_scene takes row self.trial_id of the benchmark's states: the development states' row
        self.trial_id = index

    @classmethod
    def init_states(cls, suite: str, task_id: int) -> np.ndarray:
        return np.load(cls.INIT_STATES_DIR / suite / f"task{task_id}.npy")

    def _benchmark(self):
        benchmark = self._benchmark_by_suite.get(self.suite)
        if benchmark is None:
            from libero.libero.benchmark import get_benchmark_dict

            benchmark = self._benchmark_by_suite[self.suite] = _DevBenchmark(
                get_benchmark_dict()[self.suite](), self.suite
            )

        return benchmark


def env_for(suite: str, task_id: int, trial_id: int) -> LiberoEnv:
    """The env that plays this episode: the development one for development trials, PEAR's otherwise."""
    env_class = LiberoDevEnv if int(trial_id) >= LiberoDevEnv.DEV_TRIAL_BASE else LiberoEnv
    return env_class(suite, task_id, trial_id)
