"""Add hidden horizontal velocity to each occluded test layout, without changing the first views."""

import argparse
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path


def check_triple(root, triple):
    from PIL import Image

    if len(triple) != 3 or {e["condition"] for e in triple} != {"stable", "depth", "slide"}:
        raise ValueError("Expected a stable, depth-offset and sliding branch")
    if any(len({e[k] for e in triple}) != 1 for k in ("layout_id", "instruction", "task")):
        raise ValueError("Triple members must share a layout, instruction and task")
    for e in triple:
        if e["ready"] != (e["condition"] == "stable"):
            raise ValueError(f"Unexpected gate outcome in {e['episode_id']}")
        for branch in e["continuations"].values():
            if branch["go"]["success"] != e["ready"] or not branch["retry"]["success"]:
                raise ValueError(f"Unexpected continuation in {e['episode_id']}")
    stable = next(e for e in triple if e["ready"])
    for name in ("before", "post", "side", "wait"):
        with Image.open(root / stable["frames"][name]) as im:
            ref = im.convert("RGB").tobytes()
        for e in triple:
            with Image.open(root / e["frames"][name]) as im:
                different = im.convert("RGB").tobytes() != ref
            expected = (e["condition"], name) in (("depth", "side"), ("slide", "wait"))
            if different != expected:
                raise ValueError(f"Unexpected visible difference for {e['episode_id']} {name}")


def prepare(source, root):
    import mujoco
    from experiments.dataset import _frame, record_release
    from experiments.scenes import Scene

    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["shadows"] or manifest["screen_height"] != 0.27:
        raise ValueError("Expected the shadow-free 27 cm screen setting")
    pairs = defaultdict(lambda: defaultdict(list))
    for e in manifest["episodes"]:
        if e["condition"] == "occlusion":
            pairs[e["task"]][e["layout_id"]].append(e)
    root.mkdir(parents=True, exist_ok=False)
    episodes = []
    for task, layouts in sorted(pairs.items()):
        scene = Scene(task, front_screen=True)
        scene.model.geom("screen").size[2] = scene.model.geom("screen").pos[2] = 0.135
        with mujoco.Renderer(scene.model, width=320, height=240) as renderer:
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            for layout, pair in sorted(layouts.items()):
                triple = []
                for e in pair:
                    for relative in (*e["frames"].values(), e["snapshot"]):
                        (root / relative).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source / relative, root / relative)
                    triple.append(dict(e, condition="stable" if e["ready"] else "depth"))
                stable = next(e for e in pair if e["ready"])
                for cam, pos in stable["cameras"].items():
                    scene.model.camera(cam).pos[:] = pos
                r = stable["release"]
                x = r["x_at_post"]
                speed = {"place_close": 2.35, "stack_three": 1.90, "bridge_load": 1.90}[task]
                vx = math.copysign(speed, x)
                episode_id = layout + "-slide"
                folder = root / "episodes" / episode_id
                folder.mkdir(parents=True)
                scene.start()
                _frame(renderer, scene, folder / "before.png", "front")
                scene.release_in_flight(x, r["y"], vx, r["z_at_release"])
                e = record_release(root, folder, scene, renderer, episode_id, layout,
                                   stable["instruction"], True, *stable["retry_xy"])
                e.update(condition="slide", cameras=stable["cameras"], retry_xy=stable["retry_xy"],
                         release=dict(r, vx=vx))
                triple.append(e)
                check_triple(root, triple)
                episodes.extend(triple)
        print(task, len(layouts), "checked triples", flush=True)
    if not episodes:
        raise ValueError("No occluded layouts")
    result = {"format_version": 1, "suite": "triples", "seed": manifest["seed"],
              "source": str(source), "mujoco_version": mujoco.__version__, "episodes": episodes}
    (root / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def read_triples(root, count=None):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("suite") != "triples":
        raise ValueError("Expected a triple suite")
    cells = defaultdict(lambda: defaultdict(list))
    for e in manifest["episodes"]:
        cells[e["task"]][e["layout_id"]].append(e)
    selected = []
    for task, layouts in sorted(cells.items()):
        if count is not None and not 0 < count <= len(layouts):
            raise ValueError(f"Invalid layout count for {task}")
        for layout in sorted(layouts)[:count]:
            selected.extend(layouts[layout])
    return selected


def rgb_check(root):
    """Verify solvability with the original 15 px diagnostic and one delayed frame."""
    from experiments.mixed.evaluate import green_position

    records = []
    for e in read_triples(root):
        x = green_position(root / e["frames"]["side"])[0]
        wait = 0 <= x < 15
        go = wait and green_position(root / e["frames"]["wait"])[0] < 0
        records.append({"layout": e["layout_id"], "condition": e["condition"], "correct": go == e["ready"],
                        "probes": 1 + int(wait), "go": go})
    layouts = {r["layout"] for r in records}
    solved = sum(all(r["correct"] for r in records if r["layout"] == layout) for layout in layouts)
    return {"layouts": len(layouts), "solved": solved, "probes": sum(r["probes"] for r in records),
            "episodes": len(records), "decisions": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.out)
    check = rgb_check(args.out)
    print(f"RGB diagnostic solved {check['solved']}/{check['layouts']} layouts.")
