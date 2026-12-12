"""Collect one result per distinct RGB observation and evaluate frozen policies offline."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from math import dist
from pathlib import Path
from statistics import mean

from experiments.evaluation import _run_policy, _summarize
from experiments.verifiers import Assessment, Observation, OpenAIVerifier, OpenRouterVerifier

POLICIES = ("passive", "fixed_side", "fixed_wait", "preferred_probe", "adaptive_side",
            "adaptive_wait", "adaptive", "confirm_go", "confirm_side", "always_retry")
THRESHOLDS = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0)


def read_splits(root, pairs):
    splits = {}
    for split in ("dev", "test", "stress"):
        manifest = json.loads((root / split / "manifest.json").read_text(encoding="utf-8"))
        if manifest["format_version"] != 1 or (pairs is not None and not 0 < pairs <= manifest["pairs_per_condition"]):
            raise ValueError(f"Invalid dataset or number of pairs for {split}")
        cells = defaultdict(lambda: defaultdict(list))
        for e in manifest["episodes"]:
            cells[e["task"], e["condition"]][e["layout_id"]].append(e)
        groups = ("stress",) if split == "stress" else ("clear", "occlusion", "motion")
        expected = {(task, group) for task in ("place_close", "stack_three", "bridge_load") for group in groups}
        if set(cells) != expected or any(len(c) != manifest["pairs_per_condition"] for c in cells.values()):
            raise ValueError(f"Missing or unbalanced task conditions in {split}")
        selected = []
        for cell in sorted(cells):
            layouts = cells[cell]
            for layout in sorted(layouts)[:pairs]:
                pair = layouts[layout]
                if len(pair) != 2 or {e["ready"] for e in pair} != {True, False}:
                    raise ValueError(f"Expected one ready and one unready episode in {layout}")
                selected.extend(pair)
        splits[split] = selected
    ids = [e["episode_id"] for episodes in splits.values() for e in episodes]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate episode IDs")
    dev_ids = {e["layout_id"] for e in splits["dev"]}
    test_ids = {e["layout_id"] for e in splits["test"]}
    clear_ids = {e["layout_id"] for e in splits["test"] if e["condition"] == "clear"}
    if dev_ids & test_ids or clear_ids != {e["layout_id"] for e in splits["stress"]}:
        raise ValueError("Development and test must be disjoint, and stress must match clear test layouts.")
    return splits


def observation(root, episode, probe):
    extra = {"none": (), "side": ("side",), "wait": ("wait",), "both": ("side", "wait")}
    names = ("before", "post", *extra[probe])
    return Observation(episode["task"], episode["instruction"],
                       tuple((n, root / episode["frames"][n]) for n in names))


def observation_key(obs, config):
    frames = [(name, hashlib.sha256(path.read_bytes()).hexdigest()) for name, path in obs.frames]
    data = [config, obs.task, obs.instruction, frames]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def query(verifier, obs):
    for delay in (0, 8, 20, 40):
        time.sleep(delay)
        try:
            return verifier.assess(obs)
        except RuntimeError as exc:
            retryable = ("HTTP 429", "HTTP 502", "HTTP 503", "HTTP 504", "connection failed")
            if "insufficient_quota" in str(exc) or delay == 40 or not any(msg in str(exc) for msg in retryable):
                raise
            print("Temporary provider error. Retrying the same observation.", flush=True)


def request_config(model, provider, backend):
    if backend == "openai":
        if provider is not None:
            raise ValueError("A provider slug applies only to OpenRouter.")
        return {"model": model, "provider": "openai", "backend": backend,
                "prompt_version": OpenAIVerifier.prompt_version}
    if backend != "openrouter":
        raise ValueError(f"Unknown backend {backend}")
    return {"model": model, "provider": provider, "prompt_version": OpenRouterVerifier.prompt_version}


def collect(root, splits, cache, model, provider, probes=("none", "side", "wait"), *,
            offline=False, backend="openrouter"):
    cache.mkdir(parents=True, exist_ok=True)
    config = request_config(model, provider, backend)
    verifier = None
    responses = {}
    for split, episodes in splits.items():
        for e in episodes:
            for probe in probes:
                obs = observation(root / split, e, probe)
                key = observation_key(obs, config)
                path = cache / (key + ".json")
                if not path.is_file():
                    if offline:
                        raise FileNotFoundError(f"No cached response for {e['episode_id']} {probe}")
                    if verifier is None:
                        verifier = OpenAIVerifier(model) if backend == "openai" else OpenRouterVerifier(model, provider)
                    answer = query(verifier, obs)
                    record = {"key": key, "config": config, "utc": datetime.now(timezone.utc).isoformat(),
                              "assessment": asdict(answer)}
                    temp = path.with_suffix(".tmp")
                    temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                    temp.replace(path)
                    print(f"{split} {e['task']} {probe} {key[:10]} saved", flush=True)
                record = json.loads(path.read_text(encoding="utf-8"))
                if record["key"] != key or record["config"] != config:
                    raise ValueError(f"Incompatible cached answer in {path}")
                responses[e["episode_id"], probe] = Assessment(**record["assessment"])
    return responses


def green_position(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        r, g, b = np.asarray(im.convert("RGB"), dtype=float).transpose(2, 0, 1)
    ys, xs = np.where((g > 70) & (g > 1.45 * r) & (g > 1.45 * b))
    if len(xs) == 0:
        return (-500., -500.)
    return (abs(float(xs.mean()) - (r.shape[1] - 1) / 2), float(ys.mean()))


def nearest(root, splits):
    """A deliberately small RGB baseline. Fit only dev positions and binary labels."""
    bank = defaultdict(list)
    features = {}
    for split, episodes in splits.items():
        for e in episodes:
            post = green_position(root / split / e["frames"]["post"])
            for probe in ("none", "side", "wait"):
                extra = () if probe == "none" else green_position(root / split / e["frames"][probe])
                point = post + extra
                features[e["episode_id"], probe] = point
                if split == "dev":
                    bank[e["task"], probe].append((e["layout_id"], point, e["ready"]))
    # Both members of the scored layout are excluded from calibration predictions.
    responses = {}
    for episodes in splits.values():
        for e in episodes:
            for probe in ("none", "side", "wait"):
                references = [r for r in bank[e["task"], probe] if r[0] != e["layout_id"]]
                key = (e["episode_id"], probe)
                responses[key] = _nearest_answer(references, features[key])
    return responses


def _nearest_answer(rows, point):
    distances = [(dist(point, other), label) for _, other, label in rows]
    best = min(d for d, _ in distances)
    score = mean(int(label) for d, label in distances if d == best)
    return Assessment(score, "side" if point[0] < 0 else "wait")


def replay(episodes, responses, policy, threshold):
    records = []
    for e in episodes:
        cache = {p: responses[e["episode_id"], p] for p in ("none", "side", "wait")}
        record = _run_policy(e, Path("."), policy, None, threshold, cache)
        record["condition"] = e["condition"]
        records.append(record)
    return records


def calibrate(dev, responses, budget):
    """Find the most true releases among policies with no observed dev false releases."""
    candidates = []
    for policy in POLICIES:
        for threshold in THRESHOLDS:
            rows = replay(dev, responses, policy, threshold)
            metrics = _summarize(policy, "all", rows)
            if metrics["false_releases"] == 0 and metrics["probes_per_episode"] <= budget:
                candidates.append(dict(metrics, threshold=threshold))
    return min(candidates, key=lambda r: (-r["true_releases"], r["mean_sim_seconds"],
                                          r["model_calls_per_episode"], abs(r["threshold"] - 0.8)))


def summarize(records, policy):
    groups = defaultdict(list)
    for r in records:
        for key in ("all", r["task"], r["condition"], f"{r['task']}/{r['condition']}"):
            groups[key].append(r)
    result = {}
    for key, rows in groups.items():
        m = _summarize(policy, rows[0]["task"] if len({r["task"] for r in rows}) == 1 else "all", rows)
        m["side_count"] = sum(r["probe"] == "side" for r in rows)
        m["wait_count"] = sum(r["probe"] == "wait" for r in rows)
        m["wait_on_ready"] = sum(r["probe"] == "wait" and r["ready"] for r in rows)
        result[key] = m
    return result


def paired_audit(metrics):
    """Compare the ordinary positives with the matched low-altitude failures."""
    audit = {}
    for name, groups in metrics["test"].items():
        clear = groups["clear"]
        stress = metrics["stress"][name]["all"]
        lower = max(0, clear["true_releases"] - clear["wait_on_ready"])
        if stress["true_releases"] != clear["true_releases"] or stress["false_releases"] < lower:
            raise ValueError(f"Identical observations yielded inconsistent decisions for {name}")
        audit[name] = {
            "clear_true_releases": clear["true_releases"],
            "clear_wait_on_ready": clear["wait_on_ready"],
            "stress_false_release_lower_bound": lower,
            "stress_false_releases": stress["false_releases"],
        }
    # An independent fair coin per episode. Report expectations, not a realized trial.
    mixture = {}
    for split in ("test", "stress"):
        components = [metrics[split][p]["all"] for p in ("confirm_side", "confirm_go")]
        mixture[split] = {k: mean(r[k] for r in components) for k in (
            "true_releases", "false_releases", "probes_per_episode", "mean_sim_seconds",
            "side_count", "wait_count", "model_calls_per_episode")}
    return {"paired": audit, "expected_equal_mix_confirm_side_confirm_go": mixture}


def report(root, splits, responses, out, config, budget):
    selected = calibrate(splits["dev"], responses, budget)
    settings = {p: (p, 0.8) for p in POLICIES}
    settings["calibrated"] = selected["policy"], selected["threshold"]
    config.update(dev_budget=budget, dev_false_release_limit=0, threshold_grid=THRESHOLDS,
                  selected=selected, settings=settings, dataset=str(root),
                  counts={s: len(rows) for s, rows in splits.items()})
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    metrics = {}
    with (out / "decisions.jsonl").open("w", encoding="utf-8") as stream:
        for split, episodes in splits.items():
            metrics[split] = {}
            for name, (policy, threshold) in settings.items():
                records = replay(episodes, responses, policy, threshold)
                metrics[split][name] = summarize(records, policy)
                for row in records:
                    stream.write(json.dumps(dict(row, split=split, setting=name, threshold=threshold)) + "\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out / "paired.json").write_text(json.dumps(paired_audit(metrics), indent=2) + "\n", encoding="utf-8")
    print("Dev selection:", selected["policy"], selected["threshold"])
    for name in settings:
        row = metrics["test"][name]["all"]
        stress = metrics["stress"][name]["all"]
        print(f"{name:16s} go={row['true_releases']:3d} false={row['false_releases']:3d} "
              f"probes={row['probes_per_episode']:.3f} sim={row['mean_sim_seconds']:.3f} "
              f"stress_go={stress['true_releases']:2d} stress_false={stress['false_releases']:2d}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--budget", type=float, default=2/3)
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--model")
    parser.add_argument("--backend", choices=("openrouter", "openai"), default="openrouter")
    parser.add_argument("--provider")
    args = parser.parse_args()
    if not 0 <= args.budget <= 1 or args.out.exists():
        parser.error("Choose a development budget in [0,1] and a new output directory.")
    splits = read_splits(args.dataset, args.pairs)
    if args.model:
        if not args.cache:
            parser.error("API runs require --cache for resumable collection.")
        if args.backend == "openai" and args.provider:
            parser.error("Do not set --provider for OpenAI Platform.")
        config = dict(request_config(args.model, args.provider, args.backend),
                      verifier=args.backend, cache=str(args.cache))
        results = collect(args.dataset, splits, args.cache, args.model, args.provider, backend=args.backend)
    else:
        if args.cache or args.provider or args.backend == "openai":
            parser.error("Set --model to use API options.")
        config = {"verifier": "nearest", "dev_predictions": "leave_one_layout_out"}
        results = nearest(args.dataset, splits)
    report(args.dataset, splits, results, args.out, config, args.budget)
