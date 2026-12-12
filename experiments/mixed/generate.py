"""Render mixed verification tasks, including a matched velocity intervention."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from experiments.dataset import _frame, record_release
from experiments.pilot.probe_pilot import check_pair
from experiments.scenes import Scene, TASKS


@dataclass(frozen=True)
class Release:
    low: float
    high: float
    miss_x: float
    miss_y: float
    high_speed: float
    low_speed: float


# SI units. Low and high are release heights, before the first 28 ms of free fall.
RELEASES = {
    "place_close": Release(0.188, 0.262, 0.196, -0.190, 1.85, 2.38),
    "stack_three": Release(0.122, 0.145, 0.094, 0.080, 0.88, 1.11),
    "bridge_load": Release(0.097, 0.112, 0.110, 0.089, 1.35, 1.50),
}
OBSERVATIONS = {"clear": "post", "occlusion": "side", "motion": "wait", "stress": "wait"}


def render_pair(root, scene, renderer, seed, group, index):
    task = scene.task
    spec = RELEASES[task]
    # Stress repeats the test clear layout, changing only the negative branch.
    source = "clear" if group == "stress" else group
    rng = np.random.default_rng([seed, list(RELEASES).index(task), list(OBSERVATIONS).index(source), index])
    layout = f"{seed}-{task}-{source}-{index:04d}"
    front = scene.model.camera("front").pos
    front[:] = (rng.uniform(-0.030, 0.030), -0.8, rng.uniform(0.255, 0.285))
    side = scene.model.camera("side").pos
    side[:] = (rng.uniform(0.55, 0.61), rng.uniform(-0.30, -0.26), 0.60)
    x = float(rng.choice([-1, 1]) * rng.uniform(0.007, 0.014))
    y = float(rng.uniform(-0.009, 0.009))
    z = (spec.high if group == "motion" else spec.low) + rng.uniform(-0.001, 0.001)
    miss_x = math.copysign(spec.miss_x + rng.uniform(-0.004, 0.004), x)
    miss_y = spec.miss_y if task == "place_close" else rng.choice([-1, 1]) * spec.miss_y
    speed = spec.high_speed if group == "motion" else spec.low_speed
    vx = math.copysign(speed + rng.uniform(-0.04, 0.04), x)
    instruction = TASKS[task][1] + " Predict the condition after 0.7 seconds of passive settling."
    pair = []
    for variant, shifted in enumerate(rng.permutation([False, True])):
        episode_id = f"{layout}-{'stress-' if group == 'stress' else ''}{variant}"
        folder = root / "episodes" / episode_id
        folder.mkdir(parents=True)
        scene.start()
        _frame(renderer, scene, folder / "before.png", "front")
        post_x = miss_x if shifted and group == "clear" else x
        post_y = y + miss_y if shifted and group == "occlusion" else y
        velocity = vx if shifted and group in ("motion", "stress") else 0.0
        scene.release_in_flight(post_x, post_y, velocity, height=z)
        episode = record_release(root, folder, scene, renderer, episode_id, layout, instruction, shifted, x, y)
        episode.update(condition=group, cameras={"front": front.tolist(), "side": side.tolist()},
                       release={"x_at_post": post_x, "y": post_y, "z_at_release": z, "vx": velocity},
                       retry_xy=[x, y])
        pair.append(episode)
    check_pair(root, pair, OBSERVATIONS[group])
    if any(e["ready"] == e["release_perturbed"] for e in pair):
        raise ValueError(f"Unexpected nominal or perturbed outcome in {layout}")
    return pair


def render_split(root, seed, count, groups):
    root.mkdir(parents=True, exist_ok=False)
    episodes = []
    for task in RELEASES:
        for blocked in (False, True):
            conditions = [g for g in groups if (g == "occlusion") == blocked]
            if not conditions:
                continue
            scene = Scene(task, front_screen=blocked)
            if blocked:
                # Leave headroom for the higher box release at the extreme camera elevations.
                scene.model.geom("screen").size[2] = 0.135
                scene.model.geom("screen").pos[2] = 0.135
            with mujoco.Renderer(scene.model, width=320, height=240) as renderer:
                # Avoid frame-dependent shadow-map rounding on otherwise identical scenes.
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                for group in conditions:
                    for index in range(count):
                        episodes.extend(render_pair(root, scene, renderer, seed, group, index))
        print(f"{root.name} {task}: {count * len(groups)} pairs checked", flush=True)
    np.random.default_rng(seed).shuffle(episodes)
    manifest = {
        "format_version": 1, "seed": seed, "mujoco_version": mujoco.__version__, "shadows": False,
        "layouts_per_task": count * len(groups), "pairs_per_condition": count,
        "screen_height": 0.27, "episodes": episodes,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return episodes


def prepare_mixed(root, seed, dev_pairs, test_pairs):
    if min(dev_pairs, test_pairs) < 1 or seed < 0:
        raise ValueError("Choose a nonnegative seed and positive pair counts.")
    root.mkdir(parents=True, exist_ok=False)
    groups = ("clear", "occlusion", "motion")
    dev = render_split(root / "dev", seed, dev_pairs, groups)
    test = render_split(root / "test", seed + 1, test_pairs, groups)
    stress = render_split(root / "stress", seed + 1, test_pairs, ("stress",))
    if {e["layout_id"] for e in dev} & {e["layout_id"] for e in test}:
        raise ValueError("Shared development and test layout")
    reference = {e["layout_id"]: e for e in test if e["condition"] == "clear" and e["ready"]}
    for episode in stress:
        positive = reference[episode["layout_id"]]
        for name in ("before", "post", "side", "wait"):
            original = (root / "test" / positive["frames"][name]).read_bytes()
            current = (root / "stress" / episode["frames"][name]).read_bytes()
            if (original != current) != (name == "wait" and not episode["ready"]):
                raise ValueError(f"Intervention changed an unexpected observation in {episode['episode_id']}")
    print(f"Matched all {len(reference)} interventions to their clear test positives.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--dev-pairs", type=int, default=4)
    parser.add_argument("--test-pairs", type=int, default=8)
    args = parser.parse_args()
    prepare_mixed(args.out, args.seed, args.dev_pairs, args.test_pairs)
