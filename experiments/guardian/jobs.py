"""Export anonymous Guardian inputs or score responses against the same rendered dataset."""

import argparse
import hashlib
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

from experiments.guardian.run import CODE_REV, INPUTS, RESULTS, REVISIONS, key_for, request_digest
from experiments.mixed.evaluate import read_splits


TASKS = {
    "bridge_load": ("build a bridge and place a red weight at its center",
                    "place the green beam level and supported by both blue piers"),
    "place_close": ("put the green block into the orange box and close the lid",
                    "place the green block entirely inside the orange box"),
    "stack_three": ("build a three-block tower with the red block on top",
                    "place the green block stably on the blue base"),
}


def prepare_jobs(dataset, pairs):
    splits = read_splits(dataset, pairs)
    jobs, images, mapping = {}, {}, []
    for split in ("test", "stress"):
        for e in splits[split]:
            task, subtask = TASKS[e["task"]]
            for end in ("post", "wait"):
                frames = []
                for name in ("before", end):
                    path = dataset / split / e["frames"][name]
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    frames.append(digest)
                    images[digest] = path
                key = key_for(task, subtask, frames)
                jobs[key] = dict(key=key, task=task, subtask=subtask, frames=frames)
                mapping.append((split, end, e, key))
    return jobs, images, mapping


def export(dataset, pairs, out):
    jobs, images, _ = prepare_jobs(dataset, pairs)
    out.parent.mkdir(exist_ok=True, parents=True)
    requests = json.dumps([jobs[k] for k in sorted(jobs)], indent=2) + "\n"
    if out.suffix.lower() == ".zip":
        prefix = "experiments/guardian"
        with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as bundle:
            for name in ("__init__.py", "run.py", "revisions.sh", "README.md"):
                bundle.write(Path(__file__).with_name(name), f"{prefix}/{name}")
            bundle.writestr((INPUTS / "requests.json").as_posix(), requests)
            for digest, path in sorted(images.items()):
                bundle.write(path, (INPUTS / "images" / f"{digest}.png").as_posix())
    else:
        out.mkdir()
        (out / "images").mkdir()
        (out / "requests.json").write_text(requests, encoding="utf-8", newline="\n")
        for digest, path in sorted(images.items()):
            shutil.copyfile(path, out / "images" / f"{digest}.png")
    print(f"{len(jobs)} two-frame requests, {len(images)} unique images in {out}")


def score(dataset, pairs, answers, out=None):
    jobs, _, mapping = prepare_jobs(dataset, pairs)
    predictions = {}
    variant = None
    for line in answers.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        variant = variant or r["variant"]
        if r["variant"] != variant or r["revision"] != REVISIONS[variant] or r["code"] != CODE_REV:
            raise ValueError("Mixed variants or unexpected checkpoint revision")
        if r["key"] in predictions or type(r["answer"]) is not bool:
            raise ValueError("Duplicate or non-Boolean prediction")
        predictions[r["key"]] = r["answer"]
    if set(jobs) != set(predictions):
        raise ValueError("Incomplete predictions or different dataset. Check the requested pair count.")
    rows = defaultdict(list)
    for split, end, e, key in mapping:
        for group in ("all", e["task"], e["condition"]):
            rows[f"{split}/{end}/{group}"].append((e["ready"], predictions[key]))
    metrics = {}
    for name, group in rows.items():
        metrics[name] = dict(ready=sum(t for t, _ in group), not_ready=sum(not t for t, _ in group),
                             true_releases=sum(t and p for t, p in group),
                             false_releases=sum(not t and p for t, p in group))
    out = out or RESULTS / f"metrics-{variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump({"variant": variant, "revision": REVISIONS[variant], "code": CODE_REV,
                   "pairs": pairs, "requests": len(jobs), "request_sha256": request_digest(jobs),
                   "metrics": metrics}, stream, indent=2)
    print(f"Saved {out}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "score"))
    parser.add_argument("--dataset", type=Path, default=Path("data/mixed_v1"))
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--out", type=Path, help="New input directory or .zip for export, .json for score.")
    parser.add_argument("--answers", type=Path, help="Override results/guardian/answers-<variant>.jsonl.")
    parser.add_argument("--variant", choices=REVISIONS, default="vanilla", help="Select answers when scoring.")
    args = parser.parse_args()
    if args.command == "export":
        export(args.dataset, args.pairs, args.out or INPUTS)
    else:
        answers = args.answers or RESULTS / f"answers-{args.variant}.jsonl"
        metrics = score(args.dataset, args.pairs, answers, args.out)
        for group in ("test/post/all", "test/wait/all", "stress/post/all", "stress/wait/all"):
            print(group, metrics[group])
