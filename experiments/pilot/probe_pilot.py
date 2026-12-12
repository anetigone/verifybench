"""Small controlled stack experiment. Keep its output separate from the original data."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from experiments.dataset import _frame, record_release
from experiments.scenes import TASKS, Scene


def check_pair(root, pair, informative):
    """Check the actual observations and outcomes, not the perturbation flags."""
    a, b = pair
    if a["ready"] == b["ready"] or a["instruction"] != b["instruction"]:
        raise ValueError(f"Expected opposite labels and identical instructions in {a['layout_id']}")
    for name in ("before", "post", "side", "wait"):
        with Image.open(root / a["frames"][name]) as left, Image.open(root / b["frames"][name]) as right:
            same = np.array_equal(np.asarray(left.convert("RGB")), np.asarray(right.convert("RGB")))
        if informative == "post" and name in ("side", "wait"):
            continue
        if same == (name == informative):
            raise ValueError(f"Unexpected pixel equality for {name} in {a['layout_id']}: {same}")
    for episode in pair:
        for branch in episode["continuations"].values():
            if branch["go"]["success"] != episode["ready"] or not branch["retry"]["success"]:
                raise ValueError(f"Continuation mismatch in {episode['episode_id']}")


def prepare_pilot(directory, seed, pairs_per_condition):
    if pairs_per_condition < 1:
        raise ValueError("Each condition needs at least one pair.")
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=False)
    episodes = []
    task = "stack_three"
    instruction = TASKS[task][1] + " Predict stable support after 0.7 seconds of passive settling."
    for condition in ("occlusion", "motion"):
        blocked = condition == "occlusion"
        scene = Scene(task, front_screen=blocked)
        with mujoco.Renderer(scene.model, width=320, height=240) as renderer:
            for index in range(pairs_per_condition):
                layout = f"{seed}-pilot-{condition}-{index:03d}"
                x = float(rng.choice([-1, 1]) * rng.uniform(0.007, 0.015))
                y = float(rng.uniform(-0.010, 0.010))
                off_base_y = float(rng.choice([-1, 1]) * rng.uniform(0.071, 0.081))
                speed = float(np.copysign(rng.uniform(1.04, 1.18), x))
                pair = []
                for variant, shifted in enumerate(rng.permutation([False, True])):
                    episode_id = f"{layout}-{variant}"
                    folder = directory / "episodes" / episode_id
                    folder.mkdir(parents=True)
                    scene.start()
                    _frame(renderer, scene, folder / "before.png", "front")
                    release_y = off_base_y if blocked and shifted else y
                    vx = speed if not blocked and shifted else 0.0
                    scene.release_in_flight(x, release_y, vx)
                    episode = record_release(
                        directory, folder, scene, renderer, episode_id, layout, instruction, shifted, x, y
                    )
                    episode["condition"] = condition
                    pair.append(episode)
                check_pair(directory, pair, "side" if blocked else "wait")
                episodes.extend(pair)
    rng.shuffle(episodes)
    manifest = {
        "format_version": 1, "seed": seed, "layouts_per_task": 2 * pairs_per_condition,
        "mujoco_version": mujoco.__version__, "episodes": episodes,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--pairs-per-condition", type=int, default=10)
    args = parser.parse_args()
    result = prepare_pilot(args.out, args.seed, args.pairs_per_condition)
    print(f"Checked all {len(result['episodes']) // 2} pairs in {args.out}")
