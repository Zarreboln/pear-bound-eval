"""Samples new LIBERO initial states for development: none of LIBERO's 50 official states per task, which PEAR's
evaluation uses and its RL training trained on (pear/envs/libero/configs/libero_all.json, trials 0-49).

Each state is what LIBERO's own reset samples from the task's BDDL placement regions, under a new seed, kept only if
it is valid as an initial state: the task is not already done, and during the evaluation's stabilization steps (in
which every LIBERO start, the official ones too, drops its objects a few cm onto the table) no free object moves
sideways by more than --max-settle-m or comes to rest at another height than in an official start (nothing tips,
collides or falls off), and it is not one of the official states. LiberoDevEnv (env.py) reads them as trial ids DEV_TRIAL_BASE + k (init_states/).

Run in the LIBERO environment's Python with the simulator's rendering variables, on a compute node:
    source pear_local/spatial_oracle/sim_env.sh && $WORK_DIR/envs/libero/bin/python pear_local/spatial_oracle/make_init_states.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from pear.envs.libero.env import LiberoEnv

from spatial_oracle.env import LiberoDevEnv


def free_object_qpos_slices(sim) -> list[slice]:
    """The xyz of every free joint that is not the robot's: the loose objects of the scene."""
    model = sim.model
    slices = []
    for joint_id in range(model.njnt):
        name = model.joint_id2name(joint_id) or ""
        if model.jnt_type[joint_id] == 0 and not name.startswith(("robot", "gripper", "mount")):
            address = model.jnt_qposadr[joint_id]
            slices.append(slice(address, address + 3))
    return slices


def sample_task(suite: str, task_id: int, per_task: int, max_tries: int, max_settle_m: float, seed_base: int):
    env = LiberoEnv(suite, task_id, 0)
    benchmark = env._benchmark()
    with env._permissive_torch_load():
        official = np.asarray(benchmark.get_task_init_states(task_id), dtype=np.float64)

    scene = env._scene_cls(
        bddl_file_name=benchmark.get_task_bddl_file_path(task_id),
        camera_heights=64,  # nothing is looked at here; small frames keep it cheap
        camera_widths=64,
        hard_reset=False,
    )
    env.scene = scene
    # the height each loose object rests at after an official start's stabilization
    scene.reset()
    scene.set_init_state(official[0])
    rest_slices = free_object_qpos_slices(scene.sim)
    for _ in range(LiberoEnv.STABILIZATION_STEP_N):
        env._step(LiberoEnv.STABILIZATION_ACTION)
    rest_z = np.array([scene.sim.data.qpos[s][2] for s in rest_slices])
    states, kept, rejected = [], [], {"done": 0, "settle": 0, "official": 0}
    official_objects = None  # the loose objects' xyz in each official state, for the distance to the nearest
    try:
        for attempt in range(max_tries):
            if len(states) == per_task:
                break
            seed = seed_base + 1000 * task_id + attempt
            np.random.seed(seed)
            scene.seed(seed)
            scene.reset()
            state = np.asarray(scene.get_sim_state(), dtype=np.float64)

            if state.shape == official.shape[1:] and np.min(np.abs(official - state).max(axis=1)) < 1e-6:
                rejected["official"] += 1
                continue

            # the evaluation's start: set the state, then the stabilization steps (LiberoEnv._open_scene)
            scene.set_init_state(state)
            objects = free_object_qpos_slices(scene.sim)
            before = np.concatenate([scene.sim.data.qpos[s] for s in objects]) if objects else np.zeros(0)
            for _ in range(LiberoEnv.STABILIZATION_STEP_N):
                env._step(LiberoEnv.STABILIZATION_ACTION)
            after = np.concatenate([scene.sim.data.qpos[s] for s in objects]) if objects else np.zeros(0)
            moved_xyz = (after - before).reshape(-1, 3)
            settle = float(np.max(np.linalg.norm(moved_xyz[:, :2], axis=1))) if objects else 0.0
            if objects and float(np.max(np.abs(after.reshape(-1, 3)[:, 2] - rest_z))) > max_settle_m:
                settle = float("inf")  # an object rests at another height than in an official start

            if scene.check_success():
                rejected["done"] += 1
                continue
            if settle > max_settle_m:
                rejected["settle"] += 1
                continue
            # how far the layout is from the nearest official one: the largest displacement of a loose object, in m
            if official_objects is None:
                official_objects = []
                for official_state in official:
                    scene.set_init_state(official_state)
                    official_objects.append(np.concatenate([scene.sim.data.qpos[s] for s in objects]))
                official_objects = np.stack(official_objects) if objects else np.zeros((len(official), 0))
            moved = np.linalg.norm((official_objects - before).reshape(len(official), -1, 3)[:, :, :2], axis=2).max(axis=1)
            nearest = float(moved.min()) if objects else 0.0
            states.append(state)
            kept.append({"seed": seed, "settle_m": round(settle, 5), "nearest_official_m": round(nearest, 4)})
    finally:
        scene.close()
        env.scene = None

    if len(states) < per_task:
        raise RuntimeError(f"{suite} task {task_id}: {len(states)}/{per_task} valid states in {max_tries} tries")
    return np.stack(states), {"kept": kept, "rejected": rejected, "dim": int(states[0].shape[0])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suites", nargs="+", default=["libero_10", "libero_goal"])
    parser.add_argument("--tasks", default="0-9", help="task ids, as 0-9 or 3,8")
    parser.add_argument("--per-task", type=int, default=10)
    parser.add_argument("--max-tries", type=int, default=200)
    parser.add_argument("--max-settle-m", type=float, default=0.01)
    parser.add_argument("--seed-base", type=int, default=1_000_000)  # far from LIBERO's evaluation seed (7)
    parser.add_argument("--out", type=Path, default=LiberoDevEnv.INIT_STATES_DIR)
    args = parser.parse_args()

    tasks = []
    for part in args.tasks.split(","):
        first, _, last = part.partition("-")
        tasks += range(int(first), int(last or first) + 1)

    for suite in args.suites:
        (args.out / suite).mkdir(parents=True, exist_ok=True)
        manifest_path = args.out / suite / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        for task_id in tasks:
            states, info = sample_task(suite, task_id, args.per_task, args.max_tries, args.max_settle_m, args.seed_base)
            np.save(args.out / suite / f"task{task_id}.npy", states)
            manifest[str(task_id)] = info
            print(f"{suite} task {task_id}: {len(states)} states, rejected {info['rejected']}", flush=True)
        manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
