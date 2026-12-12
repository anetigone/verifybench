"""Materialize the observation tree and terminal continuations in MuJoCo."""

import json
from contextlib import ExitStack
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from experiments.scenes import TASKS, WAIT_STEPS, Scene


_IDENTITY = np.eye(3, dtype=np.float32)


def prepare(directory: Path, seed: int, layouts_per_task: int):
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    episodes = []
    with ExitStack() as resources:
        for task in ("place_close", "stack_three"):
            instruction = TASKS[task][1]
            scene = Scene(task)
            renderer = resources.enter_context(mujoco.Renderer(scene.model, width=320, height=240))
            for index in range(layouts_per_task):
                layout_name = f"{task}-{index:03d}"
                layout = f"{seed}-{layout_name}"
                x = float(rng.choice([-1, 1]) * rng.uniform(0.007, 0.018))
                y = float(rng.uniform(-0.017, 0.017))
                severity = float(rng.random())
                for variant, shifted in enumerate(rng.permutation([False, True])):
                    episode_id = f"{layout}-{variant}"
                    folder = directory / "episodes" / f"{layout_name}-{variant}"
                    folder.mkdir(parents=True)
                    scene.start()
                    _frame(renderer, scene, folder / "before.png", "front")
                    scene.release(x, y, bool(shifted), severity)
                    episodes.append(record_release(
                        directory, folder, scene, renderer, episode_id, layout, instruction, shifted, x, y
                    ))
    manifest = {
        "format_version": 1,
        "seed": seed,
        "layouts_per_task": layouts_per_task,
        "mujoco_version": mujoco.__version__,
        "episodes": episodes,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def record_release(directory, folder, scene, renderer, episode_id, layout, instruction, shifted, x, y):
    """Capture the post-release observations and replay each decision. Retry uses the nominal x, y."""
    snapshot = scene.snapshot()
    np.save(folder / "snapshot.npy", snapshot, allow_pickle=False)
    _frame(renderer, scene, folder / "post.png", "front")

    ready = scene.stable_gate()
    waited_snapshot = scene.snapshot()
    _frame(renderer, scene, folder / "wait.png", "front")
    scene.restore(snapshot)
    _frame(renderer, scene, folder / "side.png", "side")

    continuations = {}
    for probe, branch in (("none", snapshot), ("side", snapshot), ("wait", waited_snapshot)):
        continuations[probe] = {}
        for decision in ("go", "retry"):
            scene.restore(branch)
            # The immediate camera switch must leave the physics state unchanged.
            if probe == "side":
                continuations[probe][decision] = continuations["none"][decision].copy()
                continue
            success = scene.finish(decision == "retry", x, y)
            continuations[probe][decision] = {
                "success": success,
                "sim_seconds_since_release": round(float(scene.data.time), 6),
            }
    relative = folder.relative_to(directory)
    return {
        "episode_id": episode_id,
        "layout_id": layout,
        "task": scene.task,
        "instruction": instruction,
        "frames": {name: (relative / f"{name}.png").as_posix() for name in ("before", "post", "side", "wait")},
        "snapshot": (relative / "snapshot.npy").as_posix(),
        "wait_sim_seconds": WAIT_STEPS * scene.model.opt.timestep,
        "ready": ready,
        "release_perturbed": bool(shifted),
        "continuations": continuations,
    }


def _frame(renderer, scene, path, camera):
    renderer.update_scene(scene.data, camera=camera)
    # Free flight can leave a ~1e-18 rotation on an axis-aligned target.
    # Mesa can shade it differently. Only snap the renderer's copy, never qpos.
    target = scene.model.geom("target").id
    for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid == target:
            if np.max(np.abs(geom.mat - _IDENTITY)) <= 1e-12:
                geom.mat[:] = _IDENTITY
            break
    Image.fromarray(renderer.render()).save(path)
