"""The spatial oracle: LIBERO environments whose observations carry more of the scene than PEAR's, to test whether
PEAR's long reasoning stands in for missing spatial information. Selected by env_class in the tool config and the
episode file (configs/spatial_oracle/); PEAR's own environment is subclassed, not edited.

    LiberoDevEnv               LIBERO's tasks from development initial states (configs/spatial_oracle/init_states/,
                               trial ids 1000+), so nothing is chosen on PEAR's evaluation states (0-49)
    LiberoDevContactEnv        + after each action, what the robot touched (part, point, push-back direction)
    LiberoDevSpatialOracleEnv  + the objects' and fixtures' collision boxes in the arm's frame: privileged, an upper
                               bound
The new quantities are extra keys of the observation's state, described in the environment prompt.
Page: experiments/spatial_oracle.md.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from pear.envs.libero.controller import MotionController
from pear.envs.libero.env import LiberoEnv

# the repository's configs/, found through the link PEAR's checkout has to pear_bound/
INIT_STATES = Path(__file__).resolve().parent.parent / "configs" / "spatial_oracle" / "init_states"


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
    INIT_STATES_DIR = INIT_STATES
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


CONTACT_PROMPT = (
    "- contact (in each observation after an action): the robot's parts that touched something in the last half second"
    " of the action: the part (finger, hand or arm), the contact point (x, y, z in cm, in the frame of the arm's x, y,"
    " z) and the direction the part was pushed back (a unit vector in that frame); empty when nothing touched."
)
SCENE_PROMPT = (
    "- scene: the collision geometry of the objects and fixtures, as boxes [x_min, y_min, z_min, x_max, y_max, z_max]"
    " in cm in the frame of the arm's x, y, z (an object as one box, a fixture as its parts): all of them in the first"
    " observation, and after an action only the boxes that moved."
)


def _robot_part(body: str) -> str | None:
    """The robot part a body belongs to (finger, hand, arm), or None for a body of the scene."""
    if body.startswith("gripper0_"):
        return "finger" if "finger" in body else "hand"
    if body.startswith(("robot0_", "mount0_")):
        return "arm"
    return None


class LiberoDevContactEnv(LiberoDevEnv):
    ENVIRONMENT_PROMPT = LiberoDevEnv.ENVIRONMENT_PROMPT + "\n" + CONTACT_PROMPT
    CONTACT_WINDOW_STEPS = 10  # native steps at the action's end whose contacts count (20 Hz: half a second)
    MAX_CONTACTS = 3  # parts reported per action, the deepest contacts first

    def rollout(self, history: list[list[float]], action: dict[str, Any] | None) -> Any:
        self._history_n, self._step_i = len(history), 0
        self._contacts: deque = deque(maxlen=self.CONTACT_WINDOW_STEPS)
        self._extra: dict[str, Any] = {}
        result = super().rollout(history, action)
        if action is not None:
            result["state"] = {**result["state"], **self._extra}
        elif "scene" in self._extra:
            result["state"] = {**result["state"], "scene": self._extra["scene"]}
        return result

    def _open_scene(self) -> dict[str, np.ndarray]:
        observation = super()._open_scene()
        scene, step = self.scene, self.scene.step

        def counted_step(native_action):
            if self._step_i == self._history_n:
                self._before_action()
            out = step(native_action)
            if self._step_i >= self._history_n:
                self._contacts.append(self._touching())
            self._step_i += 1
            return out

        scene.step = counted_step
        if self._history_n == 0:  # the initial observation, or an action from the start: what it starts from
            self._before_action()
        return observation

    def _close_scene(self) -> None:
        if self.scene is not None and self._step_i > self._history_n:  # an action ran: what it ended in
            self._after_action()
        super()._close_scene()

    def _before_action(self) -> None:
        pass

    def _after_action(self) -> None:
        deepest: dict[str, tuple] = {}
        for step in self._contacts:
            for part, point, push, depth in step:
                if part not in deepest or depth < deepest[part][2] or step is self._contacts[-1]:
                    deepest[part] = (point, push, depth)
        rows = sorted(deepest.items(), key=lambda kv: kv[1][2])[: self.MAX_CONTACTS]
        self._extra["contact"] = [
            {"part": part, "at": [round(float(v), 1) for v in point], "push": [round(float(v), 1) for v in push]}
            for part, (point, push, _) in rows
        ]

    def _frame(self) -> tuple[np.ndarray, np.ndarray]:
        return MotionController._base(self.scene)

    def _touching(self) -> list[tuple]:
        """The contacts of this step between a robot part and the scene: (part, point cm, push-back unit vector,
        depth), in the arm's frame."""
        model, data = self.scene.sim.model._model, self.scene.sim.data._data
        base_pos, base_rot = self._frame()
        out = []
        for i in range(data.ncon):
            c = data.contact[i]
            b1, b2 = model.body(model.geom_bodyid[c.geom1]).name, model.body(model.geom_bodyid[c.geom2]).name
            p1, p2 = _robot_part(b1), _robot_part(b2)
            if (p1 is None) == (p2 is None):  # robot-robot or scene-scene
                continue
            normal = np.array(c.frame[:3])  # from geom1 to geom2
            part, push = (p2, normal) if p2 else (p1, -normal)
            out.append((part, base_rot.T @ (c.pos - base_pos) * 100.0, base_rot.T @ push, float(c.dist)))
        return out


class LiberoDevSpatialOracleEnv(LiberoDevContactEnv):
    ENVIRONMENT_PROMPT = LiberoDevContactEnv.ENVIRONMENT_PROMPT + "\n" + SCENE_PROMPT
    MOVED_CM = 0.5  # a box that moved less than this in every coordinate is not reported again

    def _before_action(self) -> None:
        self._boxes_before = self._boxes()
        if self._history_n == 0 and self._step_i == 0:
            self._extra["scene"] = self._boxes_before  # the initial observation: everything

    def _after_action(self) -> None:
        super()._after_action()
        after = self._boxes()
        before = getattr(self, "_boxes_before", {})
        self._extra["scene"] = {
            name: box for name, box in after.items()
            if name not in before or max(abs(a - b) for a, b in zip(box, before[name])) >= self.MOVED_CM
        }

    def _boxes(self) -> dict[str, list[float]]:
        """Axis-aligned boxes (cm, the arm's frame) of the scene's collision geoms: an object's geoms as one box, a
        fixture's each (named after the fixture, its part and a number)."""
        model, data = self.scene.sim.model._model, self.scene.sim.data._data
        base_pos, base_rot = self._frame()
        objects = list(self.scene.env.objects_dict)
        fixtures = list(self.scene.env.fixtures_dict)
        boxes: dict[str, np.ndarray] = {}
        counts: dict[str, int] = {}
        for g in range(model.ngeom):
            if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
                continue
            body = model.body(model.geom_bodyid[g]).name
            if _robot_part(body) or body == "world":
                continue
            owner = next((o for o in objects if body.startswith(o)), None)
            if owner is None:
                fixture = next((f for f in fixtures if body.startswith(f)), None)
                part = body[len(fixture) + 1 :] if fixture else body
                base = f"{fixture}.{part}" if fixture and part and part != "main" else (fixture or body)
                counts[base] = counts.get(base, 0) + 1
                name = f"{base}.{counts[base]}"
            else:
                name = owner
            center, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
            rot = data.geom_xmat[g].reshape(3, 3)
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half + center
            world = corners @ rot.T + data.geom_xpos[g]
            local = (world - base_pos) @ base_rot * 100.0
            box = np.concatenate([local.min(0), local.max(0)])
            if name in boxes:
                box = np.concatenate([np.minimum(boxes[name][:3], box[:3]), np.maximum(boxes[name][3:], box[3:])])
            boxes[name] = box
        # objects to 0.1 cm; the fixtures' static parts to whole cm, which keeps the first observation of the Goal
        # scene (67 fixture boxes) under data.max_prompt_length (4096 tokens: 4.4k at 0.1 cm, 3.6k so)
        return {name: [round(float(v), 1) if name in objects else int(round(float(v))) for v in box]
                for name, box in boxes.items()}
