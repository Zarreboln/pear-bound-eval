"""Checks LiberoDevEnv in the simulator (CPU): source pear_local/spatial_oracle/sim_env.sh && $WORK_DIR/envs/libero/bin/python
pear_local/spatial_oracle/check_env.py. A development trial starts from its stored state, differs from every official start, and
the official trials still play in LiberoEnv exactly as before; saves the first frames of a few development trials."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from spatial_oracle.env import LiberoDevEnv, env_for
from pear.envs.libero.env import LiberoEnv

out = Path(sys.argv[1]) if len(sys.argv) > 1 else None

# 1. development trials: refused below the base and past the stored states
for bad in (40, 1010):
    try:
        LiberoDevEnv("libero_goal", 1, bad)
        raise SystemExit(f"trial {bad} was accepted")
    except ValueError:
        pass
assert type(env_for("libero_goal", 1, 40)) is LiberoEnv and type(env_for("libero_goal", 1, 1000)) is LiberoDevEnv

# 2. a development trial opens from its stored state; the official trial of the same row from the official one
for suite, task in (("libero_goal", 1), ("libero_10", 3), ("libero_10", 8)):
    dev, official = LiberoDevEnv(suite, task, 1002), LiberoEnv(suite, task, 2)
    stored = LiberoDevEnv.init_states(suite, task)[2]
    with official._permissive_torch_load():
        official_states = np.asarray(official._benchmark().get_task_init_states(task))
    assert not any(np.allclose(stored, s) for s in official_states), "a development state equals an official one"
    assert type(official._benchmark()).__name__ != "_DevBenchmark", "LiberoEnv got the development benchmark"

    result_dev, result_official = dev.rollout([], None), official.rollout([], None)
    assert not result_dev["done"] and result_dev["images"] and result_dev["instruction"] == result_official["instruction"]
    frames_differ = np.abs(np.asarray(result_dev["images"][0], dtype=int) - np.asarray(result_official["images"][0], dtype=int)).mean()
    assert frames_differ > 0.05, f"{suite} task {task}: the development start renders like official trial 2"
    # replay is deterministic: the same start twice
    again = dev.rollout([], None)
    assert np.array_equal(np.asarray(again["images"][0]), np.asarray(result_dev["images"][0]))
    if out:
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate([np.asarray(result_official["images"][0]), np.asarray(result_dev["images"][0])], axis=1)).save(out / f"{suite}_t{task}_official2_vs_dev1002.png")
    print(f"{suite} task {task}: ok (mean pixel difference to official trial 2: {frames_differ:.2f})", flush=True)
print("LiberoDevEnv checks passed")
